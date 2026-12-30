"""/api/lm: 8단계 내보내기 (heimdall-lm export 작업) · API 로 띄우기 (CPU llama.cpp · GPU vLLM).

내보낸 것은 데이터 폴더 lm/exports/<이름> 에 있어요. API 는 OpenAI 호환 주소(/v1) 하나에
모델 하나를 띄워요. CPU 는 GGUF 를 llama-server 로 띄워서 GPU 학습과 같이 돌아요. GPU 는 병합
모델이나 어댑터(베이스 + LoRA)를 vLLM 으로 띄우는데, GPU 작업(lm_serve_gpu)으로 줄 서서 서빙이
GPU 를 잡는 동안 GPU 학습은 줄에서 기다려요 (docs/lm-studio.md 17장).
"""

import atexit
import hmac
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Final, Literal, NoReturn

import httpx
import psycopg
from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from huggingface_hub import HfApi, constants, try_to_load_from_cache
from psycopg.rows import DictRow
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from heimdall.core.config import data_path
from heimdall.core.i18n import t
from heimdall.studio.assistant import get_assistant
from heimdall.studio.auth import require_admin
from heimdall.studio.db import connect
from heimdall.studio.jobs import (
	LM_EXPORTS,
	ExportName,
	LmExportInput,
	LmUploadInput,
	enqueue,
	lm_export_source,
)
from heimdall.studio.lm_store import lm_cache
from heimdall.studio.settings import key_env
from heimdall.studio.worker import log_path

PORT: Final = 8501
"""LM 서빙 포트 (스튜디오 API 8400 · STT 서빙 8500). CPU · GPU 가 같이 써서 하나만 떠요.

모델 여럿은 한 주소에 같이 띄워요: CPU 는 llama-server 라우터(요청의 model 로 골라요),
GPU 는 vLLM 한 벌에 같은 베이스의 어댑터 여럿이에요.
"""

MAX_ALSO: Final = 3
"""첫 모델과 같이 띄울 수 있는 모델 수."""

URL: Final = f'http://127.0.0.1:{PORT}'
"""LM 서빙 주소. 이 PC 에서만 열어요."""

KEY_ENV: Final = 'HEIMDALL_LM_SERVE_KEY'
"""LM 서빙 API 키 환경변수 (환경변수나 키 파일). 있으면 키 없이 부르는 요청을 거절해요."""

BUILD: Final = (
	'cmake -B build -DLLAMA_CURL=OFF && cmake --build build --target llama-server llama-quantize -j'
)
"""llama.cpp 폴더에서 llama-server 를 빌드하는 명령 (cmake · C++ 컴파일러 필요)."""

VLLM_INSTALL: Final = 'python3 -m venv tools/vllm && tools/vllm/bin/pip install vllm'
"""vLLM 설치 명령. torch 버전을 따로 고정해서 스튜디오 venv 와 다른 venv 에 둬요.
Triton 이 처음 뜰 때 C 를 컴파일해서 Python 헤더(sudo apt-get install python3-dev)도 있어야 해요."""

GPU_MEMORY: Final = 0.6
"""vLLM 이 미리 잡는 GPU 메모리 비율 (모델 + KV 캐시) 기본값. 0.6B 면 8GB 의 60% 로 넉넉해요."""

LORA_RANKS: Final = (8, 16, 32, 64, 128, 256, 320, 512)
"""vLLM 이 받는 LoRA 최대 rank 값들이에요. 어댑터 rank 이상인 가장 작은 값을 써요."""

REQUEST: Final = re.compile(r'\b(GET|POST) /v1/|total time = .* tokens')
"""서빙 로그에서 요청 한 줄을 알아보는 모양 (vLLM 접속 기록 · llama-server 답 하나의 시간 · 토큰).

llama-server 는 접속 기록을 끄고 빌드돼서, 답이 끝날 때 남는 print_timing 의 total time 줄을 봐요.
"""

PROCESSOR: Final = 'preprocessor_config.json'
"""병합한 VLM 폴더에만 있는 이미지 처리 설정 파일."""

TEST_TIMEOUT: Final = 120.0
"""바로 써 보기 한 번을 기다리는 시간(초). CPU 라 긴 답은 느려요."""

Engine = Literal['cpu', 'gpu']
"""서빙 엔진: cpu(llama.cpp) · gpu(vLLM)."""


@dataclass
class _Server:
	"""스튜디오가 띄운 llama-server 와 띄운 모델. seen 은 CPU 로 띄울 때 마지막 GPU 작업이에요."""

	proc: subprocess.Popen[bytes] | None = None
	name: str | None = None
	started: float = 0.0
	seen: int = 0
	also: tuple[str, ...] = ()


_server = _Server()
_lock = threading.Lock()


def _cpu_log() -> Path:
	"""llama-server 로그예요. GPU 서빙 로그는 작업 로그(logs/jobs/<작업>.log)예요."""
	return data_path('logs/lm-serve.log')


def _key() -> str | None:
	"""LM 서빙 API 키예요. 없으면 None 이에요."""
	return key_env().get(KEY_ENV) or None


def _llama_server() -> str:
	"""llama-server 실행 파일이에요. llama.cpp 폴더에서 빌드한 것 → PATH 순서로 찾아요.

	Raises:
		FileNotFoundError: 없을 때 (빌드 명령을 알려줘요).
	"""
	folder = Path(os.environ.get('HEIMDALL_LLAMA_CPP') or data_path('tools/llama.cpp'))
	built = folder / 'build' / 'bin' / 'llama-server'
	found = str(built) if built.exists() else shutil.which('llama-server')
	if not found:
		raise FileNotFoundError(
			t(
				f'llama-server 가 없어요. {folder} 에서 `{BUILD}` 로 빌드해요',
				f'llama-server is missing. Build it in {folder} with `{BUILD}`',
			)
		)
	return found


def _format(files: list[Path]) -> str | None:
	"""폴더 안 파일로 내보낸 형식을 알아봐요 (CLI 로 직접 내보낸 것도 보이게)."""
	names = {path.name for path in files}
	if any(path.suffix == '.gguf' for path in files):
		return 'gguf'
	if 'adapter_config.json' in names:
		return 'adapter'
	return 'merged' if 'config.json' in names else None


def _model_gguf(files: list[Path]) -> Path | None:
	"""언어 모델 GGUF 예요. VLM 의 비전 쪽(mmproj-*.gguf)은 빼요."""
	return next(
		(path for path in files if path.suffix == '.gguf' and not path.name.startswith('mmproj')),
		None,
	)


def _export_row(name: str, folder: Path, job: dict | None) -> dict:
	"""내보낸 것 하나예요. 작업 기록이 있으면 어디서 왔는지 · 상태도 같이 줘요."""
	files = sorted(path for path in folder.rglob('*') if path.is_file()) if folder.exists() else []
	gguf = _model_gguf(files)
	source = job['input'] if job else {}
	return {
		'name': name,
		'state': job['status'] if job else 'done',
		'error': job['error'] if job else None,
		'format': source.get('format') or _format(files),
		'quant': source.get('quant') if gguf else None,
		'experiment': source.get('experiment'),
		'seed': source.get('seed'),
		'size': sum(path.stat().st_size for path in files),
		'path': str(folder),
		'gguf': str(gguf) if gguf else None,
		# VLM: GGUF 는 비전 쪽 mmproj, 병합 모델은 이미지 처리 설정이 같이 있어요
		'vision': any(path.name.startswith('mmproj') or path.name == PROCESSOR for path in files),
		'licenses': [path.name for path in files if path.name.startswith('LICENSE')],
	}


def _last_jobs(kind: str) -> dict[str, DictRow]:
	"""이름마다 그 종류의 마지막 작업이에요 (입력 · 상태 · 결과 · 오류)."""
	with connect() as conn:
		jobs = conn.execute(
			"SELECT DISTINCT ON (input->>'name') input, status, result, error FROM job"
			" WHERE kind = %s ORDER BY input->>'name', id DESC",
			(kind,),
		).fetchall()
	return {job['input']['name']: job for job in jobs}


def list_exports() -> list[dict]:
	"""내보낸 것들이에요 (이름 순). 줄 서 있거나 실패한 내보내기, 마지막 올리기도 같이 보여요."""
	by_name, uploads = _last_jobs('lm_export'), _last_jobs('lm_upload')
	root = data_path(LM_EXPORTS)
	folders = {path.name for path in root.iterdir() if path.is_dir()} if root.exists() else set()
	names = sorted({*by_name, *folders})
	rows = [_export_row(name, root / name, by_name.get(name)) for name in names]
	return [{**row, 'upload': _upload_row(uploads.get(row['name']))} for row in rows]


def _upload_row(job: DictRow | None) -> dict | None:
	"""마지막 Hugging Face 올리기예요 (저장소 · 상태 · 주소 · 오류)."""
	if job is None:
		return None
	url = (job['result'] or {}).get('done')
	return {'repo': job['input']['repo'], 'state': job['status'], 'url': url, 'error': job['error']}


CARD: Final = """---
{meta}tags:
- heimdall
---

# {name}

Heimdall LM Studio 로 학습해 내보낸 모델이에요 ({form}). 베이스 모델의 라이선스를 따라요
(폴더의 LICENSE 파일).
"""
"""올릴 폴더에 모델 카드(README.md)가 없을 때 같이 올리는 짧은 카드예요."""


def _card(name: str, folder: Path) -> str:
	"""내보낸 것의 짧은 모델 카드예요 (어댑터면 베이스 · peft 를 머리에 적어요)."""
	files = list(folder.iterdir())
	form = _format(files) or 'files'
	meta = {'gguf': 'library_name: gguf\n', 'merged': 'library_name: transformers\n'}.get(form, '')
	config = folder / 'adapter_config.json'
	if config.is_file():
		base = json.loads(config.read_text(encoding='utf-8')).get('base_model_name_or_path')
		meta = f'library_name: peft\nbase_model: {base}\n' if base else 'library_name: peft\n'
	return CARD.format(meta=meta, name=name, form=form)


def upload_export(name: str, repo: str, private: bool) -> dict:
	"""내보낸 것 하나를 Hugging Face 모델 저장소에 올려요 (없으면 만들어요).

	토큰은 설정의 HF_TOKEN 이에요 (쓰기 권한). 모델 카드가 없으면 짧은 카드를 같이 올려요.

	Returns:
		{'done': 저장소 주소}.

	Raises:
		LookupError: 그 이름으로 내보낸 것이 없을 때.
		PermissionError: HF_TOKEN 이 없을 때.
	"""
	folder = data_path(LM_EXPORTS) / name
	if '/' in name or not folder.is_dir():
		raise LookupError(t(f'내보낸 {name} 이 없어요', f'No export named {name}'))
	token = key_env().get('HF_TOKEN')
	if not token:
		raise PermissionError(
			t(
				'설정에 쓰기 권한이 있는 Hugging Face 토큰(HF_TOKEN)을 넣어요',
				'Set a Hugging Face token with write access (HF_TOKEN) in Settings',
			)
		)
	hub = HfApi(token=token)
	url = str(hub.create_repo(repo, private=private, exist_ok=True))
	if not (folder / 'README.md').exists():
		card = _card(name, folder).encode()
		hub.upload_file(path_or_fileobj=card, path_in_repo='README.md', repo_id=repo)
	hub.upload_folder(folder_path=str(folder), repo_id=repo, commit_message=f'Heimdall: {name}')
	return {'done': url}


def _health() -> int | None:
	"""서빙 /health 응답 코드예요 (200 준비 · 503 불러오는 중). 안 뜨면 None 이에요."""
	try:
		return httpx.get(f'{URL}/health', timeout=1).status_code
	except httpx.HTTPError:
		return None


def _last_line(path: Path) -> str:
	"""로그의 마지막 줄이에요 (멈춘 이유)."""
	lines = path.read_text('utf-8', errors='replace').splitlines() if path.exists() else []
	fallback = t('서빙이 멈췄어요', 'The server stopped')
	return next((line for line in reversed(lines) if line.strip()), fallback)


def _vllm() -> str:
	"""vllm 실행 파일이에요. HEIMDALL_VLLM → 데이터 폴더 tools/vllm venv → PATH 순서로 찾아요.

	Raises:
		FileNotFoundError: 없을 때 (설치 명령을 알려줘요).
	"""
	venv = data_path('tools/vllm/bin/vllm')
	local = str(venv) if venv.exists() else shutil.which('vllm')
	found = os.environ.get('HEIMDALL_VLLM') or local
	if not found:
		raise FileNotFoundError(
			t(
				f'vLLM 이 없어요. 데이터 폴더에서 `{VLLM_INSTALL}` 로 따로 설치해요',
				f'vLLM is missing. Install it separately in the data folder with `{VLLM_INSTALL}`',
			)
		)
	return found


def _model_args(name: str, folder: Path, form: str | None) -> list[str]:
	"""vLLM 에 줄 모델 인자예요. 어댑터는 베이스를 띄우고 LoRA 를 이 이름으로 붙여요."""
	if form == 'merged':
		return [str(folder), '--served-model-name', name]
	return _adapters_args([name])


def _adapters_args(names: list[str]) -> list[str]:
	"""어댑터 여럿을 vLLM 한 벌에 붙이는 인자예요 (베이스 하나에 LoRA 마다 이름).

	Raises:
		LookupError: 어댑터로 내보낸 것이 아닌 이름이 있을 때.
		ValueError: 베이스가 서로 다를 때.
	"""
	root = data_path(LM_EXPORTS)
	configs = {}
	for name in names:
		file = root / name / 'adapter_config.json'
		if '/' in name or not file.is_file():
			raise LookupError(
				t(f'어댑터로 내보낸 {name} 이 없어요', f'No adapter export named {name}')
			)
		configs[name] = json.loads(file.read_text(encoding='utf-8'))
	bases = {config['base_model_name_or_path'] for config in configs.values()}
	if len(bases) > 1:
		raise ValueError(
			t(
				'GPU 로 같이 띄우는 어댑터는 베이스가 같아야 해요',
				'Adapters served together on the GPU need the same base',
			)
		)
	biggest = max(config.get('r', 16) for config in configs.values())
	rank = next((size for size in LORA_RANKS if size >= biggest), LORA_RANKS[-1])
	return [
		*(bases.pop(), '--enable-lora', '--lora-modules'),
		*(f'{name}={root / name}' for name in names),
		*('--max-loras', str(len(names)), '--max-lora-rank', str(rank)),
	]


VISION_ARGS: Final = (
	*('--max-model-len', '2048', '--max-num-seqs', '2', '--enforce-eager'),
	*(
		'--limit-mm-per-prompt',
		'{"image": {"count": 4, "width": 1024, "height": 1024}, "video": 0}',
	),
)
"""이미지를 보는 모델(VLM, 병합 모델 · 어댑터)에 더하는 vLLM 인자예요.

vLLM 은 뜰 때 가장 큰 이미지 · 영상 · 배치를 가정해 메모리를 미리 재요. 8GB 에서 Qwen3-VL-2B 병합
모델은 이 제한 없이는 GPU 비율 0.6 · 0.85 모두 캐시 자리가 모자라서 못 떴고, 이 묶음으로 0.85 에서
떴어요 (12-28, 6.45GB).
shortcut: 넷을 한꺼번에 재서 어느 것이 꼭 필요한지는 몰라요, GPU 가 크면 컨텍스트부터 늘려 봐요.
"""


def _model_config(folder: Path, form: str) -> Path | None:
	"""모델 구조 파일(config.json)이에요. 어댑터는 베이스 폴더나 HF 캐시의 것을 봐요 (안 받아요)."""
	if form == 'merged':
		return folder / 'config.json'
	adapter = json.loads((folder / 'adapter_config.json').read_text(encoding='utf-8'))
	local = Path(adapter['base_model_name_or_path']) / 'config.json'
	if local.is_file():
		return local
	cached = try_to_load_from_cache(adapter['base_model_name_or_path'], 'config.json')
	return Path(cached) if isinstance(cached, str) else None


def _is_vision(folder: Path, form: str) -> bool:
	"""이미지를 보는 모델인지예요 (config.json 에 vision_config)."""
	config = _model_config(folder, form)
	if config is None or not config.is_file():
		return False
	return 'vision_config' in json.loads(config.read_text(encoding='utf-8'))


def vllm_argv(
	name: str, gpu_memory: float = GPU_MEMORY, also: tuple[str, ...] | list[str] = ()
) -> list[str]:
	"""병합 모델 · 어댑터로 내보낸 것을 vLLM 으로 띄우는 명령이에요 (also 는 같이 붙일 어댑터).

	Raises:
		LookupError: 그 이름의 병합 모델 · 어댑터가 없을 때.
		ValueError: also 가 있는데 첫 모델이 어댑터가 아니거나 베이스가 다를 때.
		FileNotFoundError: vLLM 이 없을 때.
	"""
	folder = data_path(LM_EXPORTS) / name
	files = list(folder.iterdir()) if folder.is_dir() and '/' not in name else []
	form = _format(files)
	if form not in ('merged', 'adapter'):
		raise LookupError(
			t(
				f'병합 모델 · 어댑터로 내보낸 {name} 이 없어요',
				f'No merged or adapter export named {name}',
			)
		)
	vision = _is_vision(folder, form)
	if also and form != 'adapter':
		raise ValueError(
			t(
				'GPU 로 같이 띄우기는 같은 베이스의 어댑터끼리만 돼요',
				'Serving several on the GPU works only for adapters on the same base',
			)
		)
	models = _adapters_args([name, *also]) if also else _model_args(name, folder, form)
	return [
		*(_vllm(), 'serve', *models, '--host', '127.0.0.1'),
		*('--port', str(PORT)),
		*(VISION_ARGS if vision else ('--max-model-len', '4096')),
		*('--gpu-memory-utilization', str(gpu_memory)),
		# llama.cpp 의 --reasoning off 와 같은 이유 (SFT 가 생각 없는 대화 틀로 배워요)
		*('--default-chat-template-kwargs', '{"enable_thinking": false}'),
	]


def serve_gpu(name: str, gpu_memory: float = GPU_MEMORY, also: list[str] | None = None) -> NoReturn:
	"""이 프로세스를 vLLM 으로 바꿔요. 워커가 작업을 멈추면 vLLM 이 바로 신호를 받아요.

	Raises:
		LookupError: 그 이름의 병합 모델 · 어댑터가 없을 때.
		FileNotFoundError: vLLM 이 없을 때.
	"""
	argv = vllm_argv(name, gpu_memory, also or [])
	key = _key()
	# 키를 명령줄에 쓰면 프로세스 목록에 보여서 환경변수로만 넘겨요
	os.execve(argv[0], argv, {**os.environ, **({'VLLM_API_KEY': key} if key else {})})


def _gpu_job() -> DictRow | None:
	"""마지막 GPU 서빙 작업이에요. CPU 로 띄운 뒤의 것만 봐요 (지난 실패를 다시 보이지 않게)."""
	with connect() as conn:
		return conn.execute(
			"SELECT id, status, input->>'name' AS name, input->'also' AS also,"
			' EXTRACT(EPOCH FROM now() - started)::int AS seconds'
			" FROM job WHERE kind = 'lm_serve_gpu' AND id > %s ORDER BY id DESC LIMIT 1",
			(_server.seen,),
		).fetchone()


def _requests(log: Path) -> list[str]:
	"""로그에 남은 최근 요청 10줄이에요 (새것부터). 본문은 로그에 없어요."""
	lines = log.read_text('utf-8', errors='replace').splitlines() if log.exists() else []
	return [line.strip() for line in reversed(lines) if REQUEST.search(line)][:10]


def _status(
	engine: str | None,
	state: str,
	name: str | None,
	seconds: int | None,
	also: list[str] | tuple[str, ...] | None = None,
) -> dict:
	"""서빙 상태 한 덩어리예요. names 는 이 주소에서 부를 수 있는 모델 이름 모두예요."""
	return {
		'engine': engine,
		'state': state,
		'name': name,
		'names': [name, *(also or [])] if name else [],
		'seconds': seconds,
		'url': f'{URL}/v1',
		'key': _key() is not None,
		'error': None,
		'detail': None,
		'requests': [],
	}


def _live(status: dict, log: Path) -> dict:
	"""떠 있는 서빙 상태에 로그를 더해요: 뜨는 중이면 마지막 줄(진행), 뜬 뒤에는 최근 요청."""
	if status['state'] == 'starting':
		return {**status, 'detail': _last_line(log)}
	return {**status, 'requests': _requests(log)}


def _gpu_status(job: DictRow | None) -> dict | None:
	"""GPU 서빙 작업의 상태예요. 꺼졌으면 None 이에요."""
	if job is None or job['status'] in ('done', 'canceled'):
		return None
	if job['status'] == 'failed':
		return {**_status('gpu', 'failed', None, None), 'error': _last_line(log_path(job['id']))}
	if job['status'] == 'queued':
		return _status('gpu', 'queued', job['name'], None, job['also'])
	state = 'running' if _health() == 200 else 'starting'
	status = _status('gpu', state, job['name'], job['seconds'], job['also'])
	return _live(status, log_path(job['id']))


def serve_status() -> dict:
	"""LM 서빙 상태예요. CPU(llama-server) · GPU(vLLM 작업) 중 하나만 떠요.

	Returns:
		engine(cpu · gpu · None), state(stopped · queued · starting · running · failed),
		띄운 모델 이름 · 띄운 지 몇 초, 주소, 키를 쓰는지, 멈춘 이유(error).
	"""
	proc = _server.proc
	code = proc.poll() if proc else None
	if proc is not None and code is None:
		state = 'running' if _health() == 200 else 'starting'
		seconds = round(time.monotonic() - _server.started)
		return _live(_status('cpu', state, _server.name, seconds, _server.also), _cpu_log())
	gpu = _gpu_status(_gpu_job())
	if gpu:
		return gpu
	if code:
		return {**_status('cpu', 'failed', None, None), 'error': _last_line(_cpu_log())}
	return _status(None, 'stopped', None, None)


def _alive() -> bool:
	"""CPU · GPU 어느 쪽이든 떠 있거나 GPU 를 기다리는지예요."""
	if _server.proc and _server.proc.poll() is None:
		return True
	job = _gpu_job()
	return job is not None and job['status'] in ('queued', 'running')


def _gguf_files(name: str) -> tuple[Path, list[Path]]:
	"""GGUF 로 내보낸 것의 언어 모델 파일과 폴더의 GGUF 들(VLM 은 mmproj 도)이에요.

	Raises:
		LookupError: 그 이름의 GGUF 가 없을 때.
	"""
	files = list(data_path(LM_EXPORTS).glob(f'{name}/*.gguf')) if '/' not in name else []
	gguf = _model_gguf(files)
	if gguf is None:
		raise LookupError(t(f'GGUF 로 내보낸 {name} 이 없어요', f'No GGUF export named {name}'))
	return gguf, files


def _router_dir(names: list[str]) -> Path:
	"""llama-server 라우터가 읽을 모델 폴더예요: 이름마다 내보낸 폴더로 가는 링크 하나.

	라우터는 폴더 안 하위 폴더 이름을 모델 이름으로 써서, 요청의 model 로 골라 불러요.
	"""
	room = data_path('lm/serving')
	shutil.rmtree(room, ignore_errors=True)
	room.mkdir(parents=True)
	for name in names:
		(room / name).symlink_to(data_path(LM_EXPORTS) / name, target_is_directory=True)
	return room


def _cpu_argv(name: str, also: tuple[str, ...]) -> list[str]:
	"""llama-server 의 모델 인자예요. also 가 있으면 라우터로 여럿을 한 주소에 띄워요.

	Raises:
		LookupError: 그 이름의 GGUF 가 없을 때.
		FileNotFoundError: llama-server 가 없을 때.
	"""
	gguf, files = _gguf_files(name)
	for other in also:
		_gguf_files(other)  # 띄우기 전에 없는 것을 알려요
	binary = _llama_server()
	if also:
		room = _router_dir([name, *also])
		count = str(len(also) + 1)
		return [binary, '--models-dir', str(room), '--models-max', count, '--host', '127.0.0.1']
	argv = [binary, '-m', str(gguf), '--alias', name, '--host', '127.0.0.1']
	# 이미지를 보는 모델(VLM)은 비전 쪽 GGUF 를 같이 올려요
	for path in (path for path in files if path.name.startswith('mmproj')):
		argv += ['--mmproj', str(path)]
	return argv


def _start_cpu(name: str, threads: int, also: tuple[str, ...] = ()) -> None:
	"""GGUF 를 llama-server 로 띄워요 (CPU · GPU 학습과 같이 돌아요, also 면 여럿을 한 주소에).

	Raises:
		LookupError: 그 이름의 GGUF 가 없을 때.
		FileNotFoundError: llama-server 가 없을 때.
	"""
	argv = _cpu_argv(name, also)
	options = ['--port', str(PORT), '-t', str(threads), '-c', '4096', '--jinja', '--no-webui']
	# SFT 가 생각(think) 없는 대화 틀로 배워서, 띄울 때도 끄지 않으면 답 토큰을 생각에 다 써요.
	options += ['--reasoning', 'off']
	key = _key()
	log = _cpu_log()
	log.parent.mkdir(parents=True, exist_ok=True)
	with log.open('wb') as out:
		_server.proc = subprocess.Popen(
			[*argv, *options],
			stdout=out,
			stderr=subprocess.STDOUT,
			# 키를 명령줄에 쓰면 프로세스 목록에 보여서 환경변수로만 넘겨요
			env={**os.environ, **({'LLAMA_API_KEY': key} if key else {})},
		)
	_server.name = name
	_server.also = also
	_server.started = time.monotonic()
	with connect() as conn:
		row = conn.execute("SELECT max(id) AS id FROM job WHERE kind = 'lm_serve_gpu'").fetchone()
	_server.seen = row['id'] if row and row['id'] else 0


def _start_gpu(name: str, gpu_memory: float, also: tuple[str, ...] = ()) -> None:
	"""병합 모델 · 어댑터를 vLLM 으로 띄우는 GPU 작업을 줄 세워요. GPU 가 비면 워커가 띄워요.

	Raises:
		LookupError: 그 이름의 병합 모델 · 어댑터가 없을 때.
		ValueError: 같이 띄울 어댑터의 베이스가 다를 때.
		FileNotFoundError: vLLM 이 없을 때.
	"""
	vllm_argv(name, gpu_memory, also)  # 줄 세우기 전에 없는 모델 · vLLM 을 알려요
	with connect() as conn:
		body = {'name': name, 'gpu_memory': gpu_memory, 'also': list(also)}
		enqueue(conn, 'lm_serve_gpu', body)
	_server.proc = None


def start_serve(
	name: str,
	threads: int,
	engine: Engine = 'cpu',
	gpu_memory: float = GPU_MEMORY,
	also: tuple[str, ...] = (),
) -> dict:
	"""내보낸 모델을 띄워요. 뜨는 데 시간이 걸려서 기다리지 않아요.

	Args:
		name: lm/exports 아래 이름 (CPU 는 GGUF, GPU 는 병합 모델 · 어댑터로 내보낸 것).
		threads: CPU 스레드 수 (CPU 만).
		engine: cpu(llama.cpp) · gpu(vLLM, GPU 작업으로 줄 서요).
		gpu_memory: vLLM 이 미리 잡는 GPU 메모리 비율 (GPU 만).
		also: 같은 주소에 같이 띄울 모델 (CPU 는 GGUF, GPU 는 같은 베이스의 어댑터).

	Returns:
		띄운 뒤 상태 (보통 starting · GPU 가 바쁘면 queued).

	Raises:
		FileExistsError: 이미 떠 있을 때.
		LookupError: 그 이름의 모델이 없을 때.
		FileNotFoundError: llama-server · vLLM 이 없을 때.
	"""
	with _lock:
		if _alive():
			raise FileExistsError(t(f'{URL} 에 이미 떠 있어요', f'Already serving at {URL}'))
		also = tuple(dict.fromkeys(other for other in also if other != name))
		if engine == 'gpu':
			_start_gpu(name, gpu_memory, also)
		else:
			_start_cpu(name, threads, also)
	return serve_status()


@atexit.register
def _stop_cpu() -> None:
	"""스튜디오가 띄운 llama-server 를 꺼요. API 가 끝날 때도 불러요 (GPU 작업은 워커가 맡아요)."""
	with _lock:
		proc, _server.proc = _server.proc, None
	if proc and proc.poll() is None:
		proc.terminate()
		try:
			proc.wait(10)
		except subprocess.TimeoutExpired:
			proc.kill()


def stop_serve() -> dict:
	"""떠 있는 서빙을 꺼요. GPU 작업은 취소해서 워커가 vLLM 을 멈춰요."""
	with connect() as conn:
		conn.execute(
			"UPDATE job SET status = 'canceled', finished = now()"
			" WHERE kind = 'lm_serve_gpu' AND status IN ('queued', 'running')"
		)
	_stop_cpu()
	return serve_status()


router = APIRouter(prefix='/api/lm')
"""LM 내보내기 · 서빙 엔드포인트 묶음."""

ENV_PACKAGES: Final = (
	'heimdall-lm',
	'torch',
	'transformers',
	'peft',
	'bitsandbytes',
	'accelerate',
	'tokenizers',
)
"""LM 학습에 쓰는 패키지예요. 1단계 환경 점검이 버전을 보여요."""


def _version(package: str) -> str | None:
	"""설치된 패키지 버전이에요. 없으면 None."""
	try:
		return metadata.version(package)
	except metadata.PackageNotFoundError:
		return None


def _cuda(torch: str | None) -> str | None:
	"""torch 가 쓰는 CUDA 버전이에요 (예: 13.2). torch 를 불러오지 않아요.

	버전 꼬리(+cu130)가 있으면 그것을, 없으면 (PyPI 기본 빌드) 같이 깐 CUDA 런타임 패키지를 읽어요.
	CPU 빌드면 None 이에요.
	"""
	suffix = (torch or '').partition('+cu')[2]
	if len(suffix) > 1:
		return f'{suffix[:-1]}.{suffix[-1]}'
	runtime = _version('nvidia-cuda-runtime') or _version('nvidia-cuda-runtime-cu12')
	return '.'.join(runtime.split('.')[:2]) if torch and runtime else None


def _found(finder: Callable[[], str]) -> bool:
	"""실행 파일을 찾는지예요 (못 찾으면 finder 가 FileNotFoundError 를 내요)."""
	try:
		finder()
	except FileNotFoundError:
		return False
	return True


def _queue() -> dict:
	"""공용 작업 큐(job 테이블)의 지금 대기 · 실행 수예요. DB 에 닿지 않으면 ok 가 False 예요."""
	try:
		with connect() as conn:
			row = conn.execute(
				"SELECT count(*) FILTER (WHERE status = 'queued') AS queued,"
				" count(*) FILTER (WHERE status = 'running') AS running FROM job"
			).fetchone()
	except psycopg.Error:
		return {'ok': False, 'queued': 0, 'running': 0}
	return {'ok': True, **(row or {})}


@router.get('/env')
def lm_env() -> dict:
	"""1단계 환경 점검의 LM 쪽이에요.

	패키지 버전 · CUDA 빌드 · 모델 캐시 · llama.cpp · vLLM · 작업 큐 · Hugging Face 토큰 · 도우미
	연결을 봐요. GPU · 디스크 · WSL 은 /api/env 를 같이 써요.
	"""
	versions = {package: _version(package) for package in ENV_PACKAGES}
	cache = Path(constants.HF_HUB_CACHE)
	repos = lm_cache()
	free = shutil.disk_usage(cache if cache.exists() else Path.home()).free
	return {
		'packages': versions,
		'cuda': _cuda(versions['torch']),
		'cache': {
			'path': str(cache),
			'models': len(repos),
			'bytes': sum(repo.size_on_disk for repo in repos),
			'free_gb': round(free / 1024**3, 1),
		},
		'llama_cpp': _found(_llama_server),
		'vllm': _found(_vllm),
		'queue': _queue(),
		'hf_token': bool(key_env().get('HF_TOKEN')),
		'assistant': bool(get_assistant()['ready']),
	}


@router.get('/exports')
def get_exports() -> list[dict]:
	"""내보낸 것들이에요."""
	return list_exports()


@router.post('/exports')
def post_export(body: LmExportInput) -> dict:
	"""내보내기를 줄 세워요 (CPU 작업).

	Raises:
		FileExistsError: 같은 이름이 이미 있을 때.
		ValueError: 끝난 SFT · GPT 모델이 아닐 때.
		LookupError: 고른 체크포인트가 없을 때.
	"""
	if (data_path(LM_EXPORTS) / body.name).exists():
		raise FileExistsError(
			t(f'이미 있는 이름이에요: {body.name}', f'Name already used: {body.name}')
		)
	with connect() as conn:
		row = conn.execute(
			'SELECT e.kind, r.final'
			' FROM lm_run r JOIN lm_experiment e ON e.id = r.experiment'
			' WHERE r.experiment = %s AND r.seed = %s',
			(body.experiment, body.seed),
		).fetchone()
		if row is None or row['kind'] not in ('sft', 'pretrain') or not row['final']:
			raise ValueError(
				t(
					'끝난 모델만 내보내요 (학습 중 · 실패한 run 이에요)',
					'Only finished models export',
				)
			)
		if row['kind'] == 'pretrain' and body.format == 'adapter':
			raise ValueError(
				t(
					'처음부터 학습한 GPT 는 어댑터가 없어요. 병합 모델 · GGUF 로 내보내요',
					'A from-scratch GPT has no adapter. Export it as merged or GGUF',
				)
			)
		lm_export_source(row['final'], body.checkpoint)  # 없는 체크포인트를 줄 세우기 전에 알려요
		job = enqueue(conn, 'lm_export', body.model_dump())
	return {'job': job}


class UploadRequest(BaseModel):
	"""올릴 Hugging Face 저장소예요 (조직/이름 · 비공개 여부)."""

	repo: str = Field(pattern=r'^[\w-][\w.-]{0,95}/[\w-][\w.-]{0,95}$')
	private: bool = True


@router.post('/exports/{name}/upload', dependencies=[Depends(require_admin)])
def post_upload(name: str, body: UploadRequest) -> dict:
	"""내보낸 것을 Hugging Face 에 올리는 CPU 작업을 줄 세워요 (관리자만, 토큰이 관리자 설정이라).

	Raises:
		LookupError: 다 내보낸 그 이름이 없을 때.
		PermissionError: HF_TOKEN 이 없을 때.
	"""
	row = next((row for row in list_exports() if row['name'] == name), None)
	if row is None or row['state'] != 'done':
		raise LookupError(t(f'다 내보낸 {name} 이 없어요', f'No finished export named {name}'))
	if not key_env().get('HF_TOKEN'):
		raise PermissionError(
			t(
				'설정에 쓰기 권한이 있는 Hugging Face 토큰(HF_TOKEN)을 넣어요',
				'Set a Hugging Face token with write access (HF_TOKEN) in Settings',
			)
		)
	job = LmUploadInput(name=name, repo=body.repo, private=body.private)
	with connect() as conn:
		return {'job': enqueue(conn, 'lm_upload', job)}


class ServeRequest(BaseModel):
	"""띄울 모델 · 엔진 · CPU 스레드 수 · GPU 메모리 비율 · 같이 띄울 모델."""

	name: ExportName
	threads: int = Field(default=8, ge=1, le=64)
	engine: Engine = 'cpu'
	gpu_memory: float = Field(default=GPU_MEMORY, ge=0.2, le=0.95)
	also: list[ExportName] = Field(default=[], max_length=MAX_ALSO)


class TestRequest(BaseModel):
	"""띄운 모델에 보낼 질문 하나 (model 이 없으면 첫 모델)."""

	prompt: str = Field(min_length=1, max_length=4000)
	max_tokens: int = Field(default=256, ge=1, le=2048)
	model: ExportName | None = None


@router.get('/serve')
def get_serve() -> dict:
	"""LM 서빙 상태예요."""
	return serve_status()


@router.post('/serve/start')
def post_serve_start(body: ServeRequest) -> dict:
	"""내보낸 모델을 띄워요 (CPU 는 GGUF, GPU 는 병합 모델 · 어댑터)."""
	return start_serve(body.name, body.threads, body.engine, body.gpu_memory, tuple(body.also))


@router.post('/serve/stop')
def post_serve_stop() -> dict:
	"""LM 서빙을 꺼요."""
	return stop_serve()


@router.post('/serve/test')
def post_serve_test(body: TestRequest) -> dict:
	"""띄운 모델을 OpenAI 호환 주소로 한 번 불러 봐요 (밖에서 부르는 것과 같은 길).

	Raises:
		LookupError: 띄운 모델이 없을 때.
	"""
	status = serve_status()
	if status['state'] != 'running':
		raise LookupError(t('먼저 API 를 띄워요', 'Start the API first'))
	model = body.model or status['name']
	if model not in status['names']:
		raise LookupError(t(f'{model} 은 띄우지 않았어요', f'{model} is not being served'))
	key = _key()
	started = time.monotonic()
	reply = httpx.post(
		f'{URL}/v1/chat/completions',
		json={
			'model': model,
			'messages': [{'role': 'user', 'content': body.prompt}],
			'max_tokens': body.max_tokens,
		},
		headers={'Authorization': f'Bearer {key}'} if key else {},
		timeout=TEST_TIMEOUT,
	)
	reply.raise_for_status()
	seconds = time.monotonic() - started
	data = reply.json()
	tokens = (data.get('usage') or {}).get('completion_tokens')
	# llama-server 만 생성 속도(timings)를 따로 줘요. vLLM 은 전체 시간으로 나눠요
	speed = (data.get('timings') or {}).get('predicted_per_second')
	return {
		'text': data['choices'][0]['message']['content'],
		'tokens': tokens,
		'tokens_per_s': speed or (tokens / seconds if tokens else None),
		'seconds': round(seconds, 2),
	}


outside = APIRouter()
"""바깥에서 부르는 OpenAI 호환 주소예요 (/lm/v1/…, Caddy 뒤 스튜디오 주소 그대로).

/api 가 아니어서 로그인 쿠키를 보지 않고, 설정의 LM 서빙 키(Bearer)로만 확인해요. 키가 없으면
누구나 부르게 되니 아예 막아요. 이 PC 안에서는 그대로 127.0.0.1:8501 을 불러도 돼요.
"""

PROXY_PATH: Final = re.compile(r'^[\w-]+(?:/[\w.-]+)*$')
"""넘겨줄 /v1 아래 경로 모양 (.. 없이)."""


def _client() -> httpx.AsyncClient:
	"""서빙으로 넘겨줄 때 쓰는 HTTP 클라이언트예요 (긴 답을 기다리게 읽기 시간 제한은 없어요)."""
	return httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=None))


def _refused(given: str) -> JSONResponse | None:
	"""서빙 키가 맞지 않으면 거절할 답이에요. 맞으면 None 이에요."""
	key = _key()
	if key is None:
		message = t(
			f'설정에 LM 서빙 키({KEY_ENV})를 넣어야 바깥에서 불러요',
			f'Set the LM serving key ({KEY_ENV}) in Settings to call it from outside',
		)
		return JSONResponse({'error': message}, status_code=403)
	if not hmac.compare_digest(given.encode(), f'Bearer {key}'.encode()):
		message = t('LM 서빙 키가 맞지 않아요', 'Wrong LM serving key')
		return JSONResponse({'error': message}, status_code=401)
	return None


@outside.api_route('/lm/v1/{path:path}', methods=['GET', 'POST'])
async def proxy(path: str, request: Request) -> Response:
	"""바깥 요청을 키로 확인하고 띄운 서빙(/v1)으로 넘겨줘요. 흘려 보내는 답(stream)도 그대로."""
	refused = _refused(request.headers.get('authorization', ''))
	if refused is not None:
		return refused
	if not PROXY_PATH.match(path):
		return JSONResponse({'error': t('없는 주소예요', 'No such path')}, status_code=404)
	client = _client()
	upstream = client.build_request(
		request.method,
		f'{URL}/v1/{path}',
		params=request.query_params,
		content=await request.body(),
		headers={
			'content-type': request.headers.get('content-type', 'application/json'),
			'authorization': request.headers['authorization'],
		},
	)
	try:
		answer = await client.send(upstream, stream=True)
	except httpx.TransportError:
		await client.aclose()
		message = t('LM 서빙이 떠 있지 않아요', 'The LM server is not running')
		return JSONResponse({'error': message}, status_code=503)

	async def close() -> None:
		await answer.aclose()
		await client.aclose()

	return StreamingResponse(
		# 압축을 푼 글로 넘겨요 (content-encoding 머리는 넘기지 않아요)
		answer.aiter_bytes(),
		status_code=answer.status_code,
		media_type=answer.headers.get('content-type', 'application/json'),
		background=BackgroundTask(close),
	)
