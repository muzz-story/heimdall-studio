"""GRPO 답을 vLLM 서버로 빨리 써요 (torch 없이).

transformers 의 generate 는 답을 한 토큰씩 묶음 하나로 써서 GRPO 시간 대부분을 먹어요. vLLM 은
같은 GPU 에 베이스를 한 벌 더 올리고(vllm_memory 만큼), 한 스텝의 문제 × group 개 답을 한 번에
써요. 학습 중인 어댑터는 스텝마다 저장해서 서버에 바꿔 끼워요 (런타임 LoRA 바꾸기).

vLLM 은 베이스를 16bit 로 올려서, QLoRA(4bit 베이스)로 배우는 어댑터와 확률이 조금 달라요.
학습 확률 비율은 늘 학습 모델로 재서 고치는 방향은 그대로예요. vLLM 은 데이터 폴더 tools/vllm
venv 에 따로 설치해요 (docs/lm-studio.md 17장).
"""

import atexit
import ctypes
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Final

from heimdall.core.config import data_path

RANKS: Final = (8, 16, 32, 64, 128, 256, 320, 512)
"""vLLM 이 받는 LoRA 최대 rank 값들."""

TOP_LOGPROBS: Final = 20
"""다음 토큰 로그 확률을 몇 개까지 받을지 (vLLM 기본 상한 20)."""

START_SECONDS: Final = 900
"""서버가 뜰 때까지 기다리는 시간 (처음에는 베이스를 받고 컴파일해요)."""


def vllm_binary() -> str:
	"""vllm 실행 파일이에요. HEIMDALL_VLLM → 데이터 폴더 tools/vllm venv → PATH 순서로 찾아요.

	Raises:
		FileNotFoundError: 없을 때.
	"""
	venv = data_path('tools/vllm/bin/vllm')
	found = os.environ.get('HEIMDALL_VLLM') or (
		str(venv) if venv.exists() else shutil.which('vllm')
	)
	if not found:
		raise FileNotFoundError('vLLM 이 없어요. 데이터 폴더 tools/vllm 에 따로 설치해요')
	return found


def _die_with_parent() -> None:
	"""학습 프로세스가 죽으면(작업 취소) 서버도 같이 끝나게 해요 (Linux prctl)."""
	if sys.platform == 'linux':
		ctypes.CDLL('libc.so.6').prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def _free_port() -> int:
	"""비어 있는 로컬 포트예요."""
	with socket.socket() as probe:
		probe.bind(('127.0.0.1', 0))
		return int(probe.getsockname()[1])


class Writer:
	"""vLLM 서버 하나: 띄우기 · 어댑터 바꿔 끼우기 · 답 쓰기 · 끄기.

	Args:
		base: 베이스 모델 이름.
		folder: run 폴더 (서버 로그 vllm.log 를 남겨요).
		rank: 어댑터 rank.
		context: 질문 + 답 최대 토큰 수.
		memory: 서버가 쓸 GPU 메모리 비율.

	Raises:
		RuntimeError: 서버가 뜨지 못했을 때 (로그 마지막 줄을 같이 알려줘요).
	"""

	def __init__(self, base: str, folder: Path, rank: int, context: int, memory: float) -> None:
		"""서버를 띄우고 받을 준비가 될 때까지 기다려요."""
		self.port = _free_port()
		self.log = folder / 'vllm.log'
		self.adapter = folder / 'rollout-adapter'
		self.name: str | None = None
		self.loads = 0
		folder.mkdir(parents=True, exist_ok=True)
		args = [
			vllm_binary(), 'serve', base, '--host', '127.0.0.1', '--port', str(self.port),
			'--enable-lora', '--max-loras', '1',
			'--max-lora-rank', str(next(size for size in RANKS if size >= rank)),
			'--max-model-len', str(context), '--gpu-memory-utilization', str(memory),
			# 모델의 추천 샘플링 값(temperature 0.6 등)을 덮지 않게, 그래프 캡처 없이 빨리 떠요
			'--generation-config', 'vllm', '--enforce-eager',
		]  # fmt: skip
		env = {**os.environ, 'VLLM_ALLOW_RUNTIME_LORA_UPDATING': 'True'}
		with self.log.open('ab') as log:
			self.proc = subprocess.Popen(
				args, stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=_die_with_parent
			)
		atexit.register(self.close)
		self._wait()

	def _post(self, path: str, body: dict) -> dict:
		"""서버에 JSON 을 보내고 답을 받아요."""
		request = urllib.request.Request(
			f'http://127.0.0.1:{self.port}{path}',
			data=json.dumps(body).encode(),
			headers={'Content-Type': 'application/json'},
		)
		with urllib.request.urlopen(request, timeout=3600) as response:
			text = response.read().decode()
		return json.loads(text) if text.startswith('{') else {}

	def _wait(self) -> None:
		"""/health 가 답할 때까지 기다려요."""
		deadline = time.monotonic() + START_SECONDS
		while time.monotonic() < deadline:
			if self.proc.poll() is not None:
				raise RuntimeError(f'vLLM 이 멈췄어요: {self._last_line()}')
			try:
				with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=5):
					return
			except (urllib.error.URLError, ConnectionError, TimeoutError):
				time.sleep(2)
		self.close()
		raise RuntimeError(f'vLLM 이 {START_SECONDS}초 안에 뜨지 않았어요: {self._last_line()}')

	def _last_line(self) -> str:
		"""서버 로그의 마지막 줄이에요."""
		lines = self.log.read_text('utf-8', errors='replace').splitlines()
		return next((line for line in reversed(lines) if line.strip()), '')

	def load(self) -> None:
		"""rollout-adapter 폴더에 저장해 둔 어댑터를 새 이름으로 바꿔 끼워요 (전 것은 내려요).

		같은 이름이면 서버가 전에 읽은 가중치를 다시 써서, 끼울 때마다 이름을 바꿔요.
		"""
		if self.name:
			self._post('/v1/unload_lora_adapter', {'lora_name': self.name})
		self.loads += 1
		name = f'policy-{self.loads}'
		self._post('/v1/load_lora_adapter', {'lora_name': name, 'lora_path': str(self.adapter)})
		self.name = name

	def write(
		self, prompts: list[list[int]], count: int, tokens: int, sample: bool, seed: int
	) -> list[list[list[int]]]:
		"""질문마다 답을 count 개 써요 (끼운 어댑터로).

		Args:
			prompts: 대화 틀을 입힌 질문 토큰들.
			count: 질문마다 답 수.
			tokens: 답의 최대 토큰 수.
			sample: 있는 그대로의 확률(temperature 1)로 고를지. 아니면 greedy.
			seed: 답 고르기 시드.

		Returns:
			질문마다 답 토큰들 (끝 토큰으로 멈췄으면 끝 토큰까지).
		"""
		body = {
			'model': self.name,
			'prompt': prompts,
			'n': count,
			'max_tokens': tokens,
			'temperature': 1.0 if sample else 0.0,
			'top_p': 1.0,
			'top_k': -1,
			'seed': seed,
			'return_token_ids': True,
		}
		answers: list[list[list[int]]] = [[] for _ in prompts]
		for choice in sorted(
			self._post('/v1/completions', body)['choices'], key=lambda c: c['index']
		):
			answers[choice['index'] // count].append(list(choice['token_ids']))
		return answers

	def next_logprobs(self, prompts: list[list[int]]) -> list[dict[int, float]]:
		"""질문마다 바로 다음 토큰의 로그 확률 상위 TOP_LOGPROBS 개예요 (끼운 어댑터로).

		Args:
			prompts: 질문 토큰들.

		Returns:
			질문마다 {토큰 번호: 로그 확률}.
		"""
		body = {
			'model': self.name,
			'prompt': prompts,
			'max_tokens': 1,
			'temperature': 0.0,
			'logprobs': TOP_LOGPROBS,
			'return_tokens_as_token_ids': True,
		}
		found: list[dict[int, float]] = [{} for _ in prompts]
		for choice in self._post('/v1/completions', body)['choices']:
			top = choice['logprobs']['top_logprobs'][0]
			# return_tokens_as_token_ids 면 키가 "token_id:123" 이에요
			found[choice['index']] = {int(key.split(':')[-1]): value for key, value in top.items()}
		return found

	def close(self) -> None:
		"""서버를 꺼요."""
		if self.proc.poll() is None:
			self.proc.terminate()
			try:
				self.proc.wait(30)
			except subprocess.TimeoutExpired:
				self.proc.kill()
		atexit.unregister(self.close)
