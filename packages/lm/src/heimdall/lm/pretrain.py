"""작은 GPT 를 처음부터 학습해요: 학습률 · 옵티마이저 → 학습 루프 → 체크포인트마다 글 써 보기.

진행 상황은 학습 코어(heimdall-core)처럼 표준 출력에 JSON 한 줄씩 내보내요.
run 폴더에는 env.json · metrics.jsonl(진행 줄) · samples.jsonl(검증 손실과 쓴 글) ·
checkpoints/step-N/ · final/ 이 생겨요.
"""

import json
import math
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import Tensor, nn
from torch.nn import functional

from heimdall.core.config import data_path
from heimdall.core.device import Device, accelerator, device_name, peak_memory_gb
from heimdall.lm.config import PretrainConfig, SftConfig
from heimdall.lm.corpus import END, load_tokenizer, load_tokens
from heimdall.lm.model import Gpt, generate, load_model, next_probs, save_model

WSD_DECAY: Final = 0.2
"""WSD 스케줄에서 마지막에 학습률을 내리는 구간의 비율."""

VAL_BATCHES: Final = 20
"""검증 손실을 잴 때 보는 배치 수. 매번 같은 조각을 봐서 스텝끼리 비교할 수 있어요."""

TOP: Final = 5
"""다음 토큰 확률을 몇 등까지 남길지."""

AUX_WEIGHT: Final = 0.01
"""aux 방식 부하 분산에서 보조 손실에 곱하는 값 (Switch Transformer 와 같아요)."""

ROUTE_TOKENS: Final = 48
"""체크포인트마다 전문가 고르기를 남길 토큰 수 (첫 프롬프트 + 쓴 글)."""


def learning_rate(config: PretrainConfig | SftConfig, step: int, steps: int) -> float:
	"""이 스텝의 학습률이에요: 천천히 올렸다가, 스케줄대로 내려요.

	Args:
		config: 학습 설정 (최고 학습률 · warmup · 스케줄).
		step: 0 부터 세는 스텝.
		steps: 전체 스텝 수.

	Returns:
		학습률.
	"""
	if step < config.warmup_steps:
		return config.learning_rate * (step + 1) / config.warmup_steps
	if config.schedule == 'wsd':
		left = (steps - step) / max(steps * WSD_DECAY, 1)
		return config.learning_rate * min(1.0, left)
	done = (step - config.warmup_steps) / max(steps - config.warmup_steps, 1)
	# 0 까지 내리면 마지막 스텝들이 아무것도 못 배워서 10% 에서 멈춰요
	return config.learning_rate * (0.1 + 0.45 * (1 + math.cos(math.pi * done)))


def build_optimizers(model: Gpt, config: PretrainConfig) -> list[torch.optim.Optimizer]:
	"""옵티마이저를 만들어요. Muon 은 행렬에만 쓸 수 있어서 나머지는 AdamW 가 맡아요.

	Args:
		model: 학습할 모델.
		config: 사전학습 설정.

	Returns:
		같은 학습률로 함께 부를 옵티마이저들.
	"""
	matrices = [weight for weight in model.blocks.parameters() if weight.ndim == 2]
	embeddings = [layer.weight for layer in (model.tokens, model.positions) if layer]
	# Gated DeltaNet 의 짧은 conv 필터(3차원)는 행렬이 아니라 Muon 대신 AdamW 가 맡아요
	filters = [weight for weight in model.parameters() if weight.ndim > 2]
	scales = [weight for weight in model.parameters() if weight.ndim < 2]
	muon = config.optimizer == 'muon'
	decay = embeddings + filters if muon else matrices + embeddings + filters
	adamw = torch.optim.AdamW(
		# 정규화 층의 배율은 0 으로 끌어당기면 값이 사라져서 weight decay 를 빼요
		[
			{'params': decay, 'weight_decay': config.weight_decay},
			{'params': scales, 'weight_decay': 0.0},
		],
		lr=config.learning_rate,
		betas=(0.9, 0.95),
	)
	if not muon:
		return [adamw]
	return [
		adamw,
		torch.optim.Muon(
			matrices,
			lr=config.learning_rate,
			weight_decay=config.weight_decay,
			# 한 걸음 크기를 AdamW 와 맞춰서, 학습률 하나를 같이 쓸 수 있어요
			adjust_lr_fn='match_rms_adamw',
		),
	]


@dataclass
class Run:
	"""학습 한 번에 필요한 것을 묶어요.

	Attributes:
		config: 사전학습 설정.
		folder: run 폴더.
		seed: 랜덤 시드.
		device: 학습 장치.
		model: 학습할 모델.
		optimizers: 옵티마이저들.
		tokenizer: 데이터셋의 토크나이저.
		train: 학습 토큰.
		val: 검증 토큰.
	"""

	config: PretrainConfig
	folder: Path
	seed: int
	device: Device
	model: Gpt
	optimizers: list[torch.optim.Optimizer]
	tokenizer: Tokenizer
	train: np.ndarray
	val: np.ndarray

	def batch(self, tokens: np.ndarray, dice: np.random.Generator) -> Tensor:
		"""아무 데서나 자른 조각들이에요. 맞힐 다음 토큰까지 context + 1 개씩 잘라요."""
		context = self.config.model.context
		starts = dice.integers(0, len(tokens) - context, self.config.batch_size)
		pieces = np.stack([tokens[start : start + context + 1] for start in starts])
		return torch.from_numpy(pieces.astype(np.int64)).to(self.device)

	def loss(self, pieces: Tensor) -> Tensor:
		"""다음 토큰을 얼마나 못 맞혔는지예요 (교차 엔트로피)."""
		with torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'):
			scores = self.model(pieces[:, :-1])
			return functional.cross_entropy(scores.flatten(0, 1), pieces[:, 1:].flatten())

	def step(self, step: int) -> tuple[Tensor, Tensor]:
		"""한 스텝 학습해요.

		Args:
			step: 0 부터 세는 스텝. 조각 고르기가 스텝으로 정해져서, 이어서 학습해도 똑같아요.

		Returns:
			(손실, 자르기 전 기울기 크기).
		"""
		dice = np.random.default_rng((self.seed, step))
		total = torch.zeros((), device=self.device)
		for _ in range(self.config.grad_accum):
			loss = self.loss(self.batch(self.train, dice)) / self.config.grad_accum
			# 보조 손실은 학습에만 더해요. 기록에 넣지 않아야 부하 분산 방식끼리 손실을 비교해요
			(loss + AUX_WEIGHT * self.model.aux_loss() / self.config.grad_accum).backward()
			total += loss.detach()
		norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
		for optimizer in self.optimizers:
			for group in optimizer.param_groups:
				group['lr'] = learning_rate(self.config, step, self.config.steps)
			optimizer.step()
			optimizer.zero_grad()
		for layer in self.model.experts():
			layer.settle()
		return total, norm

	def look(self, step: int) -> None:
		"""검증 손실을 재고 글을 써 봐서 samples.jsonl 에 남겨요. 모델이 말을 배워 가는 과정이에요.

		Args:
			step: 지금까지 마친 스텝 수.
		"""
		dice = np.random.default_rng(0)
		with torch.no_grad():
			losses = [self.loss(self.batch(self.val, dice)) for _ in range(VAL_BATCHES)]
		val_loss = round(torch.stack(losses).mean().item(), 4)
		samples = [self._sample(prompt) for prompt in self.config.prompts]
		row: dict[str, object] = {'step': step, 'val_loss': val_loss, 'samples': samples}
		if self.model.experts() and samples:
			row['routing'] = self._routing(f'{samples[0]["prompt"]}{samples[0]["text"]}')
		append_row(self.folder / 'samples.jsonl', row)
		first = ' '.join(f'{samples[0]["prompt"]}{samples[0]["text"]}'.split()) if samples else ''
		print(f'step {step:,} · 검증 손실 {val_loss} · {first}', flush=True)

	def _sample(self, prompt: str) -> dict[str, object]:
		"""프롬프트 하나를 이어 쓰고, 바로 다음 토큰의 확률 상위 5개도 남겨요."""
		start = self.tokenizer.encode(prompt).ids
		stop = self.tokenizer.token_to_id(END)
		probs, ids = next_probs(self.model, start).topk(min(TOP, self.model.vocab_size))
		written = generate(self.model, start, self.config.sample_tokens, stop, self.seed)
		return {
			'prompt': prompt,
			'text': self.tokenizer.decode(written),
			'next': [
				[self.tokenizer.decode([token], skip_special_tokens=False), round(prob, 4)]
				for token, prob in zip(ids.tolist(), probs.tolist(), strict=True)
			],
		}

	def _routing(self, text: str) -> dict[str, object]:
		"""글의 토큰마다 레이어별 1순위 전문가를 남겨요. 전문가가 무엇을 맡는지 보려고요."""
		ids = self.tokenizer.encode(text).ids[:ROUTE_TOKENS]
		return {
			'tokens': [self.tokenizer.decode([token], skip_special_tokens=False) for token in ids],
			'experts': self.model.routes(ids),
		}

	def save(self, step: int) -> Path:
		"""체크포인트를 저장하고 오래된 것을 지워요.

		Args:
			step: 지금까지 마친 스텝 수.

		Returns:
			저장한 폴더.
		"""
		folder = self.folder / 'checkpoints' / f'step-{step}'
		# 저장하다 멈추면 깨진 체크포인트로 이어서 학습하게 돼서, 다 쓴 뒤 이름을 바꿔요
		draft = folder.with_name('saving')
		shutil.rmtree(draft, ignore_errors=True)
		draft.mkdir(parents=True)
		save_model(self.model, draft)
		self.tokenizer.save(str(draft / 'tokenizer.json'))
		state = {'step': step, 'optimizers': [each.state_dict() for each in self.optimizers]}
		torch.save(state, draft / 'trainer.pt')
		draft.rename(folder)
		for old in checkpoints(self.folder)[: -self.config.keep]:
			shutil.rmtree(old)
		print(f'체크포인트 저장: step {step}', flush=True)
		return folder


def append_row(file: Path, row: dict[str, object]) -> str:
	"""JSON 한 줄을 파일에 덧붙이고, 그 줄을 돌려줘요."""
	line = json.dumps(row, ensure_ascii=False)
	with file.open('a', encoding='utf-8') as out:
		out.write(line + '\n')
	return line


def checkpoints(folder: Path) -> list[Path]:
	"""run 폴더의 체크포인트를 오래된 것부터 돌려줘요."""
	found = (folder / 'checkpoints').glob('step-*')
	return sorted(found, key=lambda path: int(path.name.removeprefix('step-')))


def forget_after(file: Path, step: int) -> None:
	"""이어서 학습할 때 다시 돌 구간의 줄을 지워요. 같은 스텝이 두 번 남지 않게요."""
	if file.exists():
		lines = file.read_text(encoding='utf-8').splitlines(keepends=True)
		kept = [line for line in lines if json.loads(line)['step'] <= step]
		file.write_text(''.join(kept), encoding='utf-8')


def _resume(run: Run) -> int:
	"""마지막 체크포인트의 모델 · 옵티마이저를 되살려요.

	Args:
		run: 새로 만든 학습 묶음.

	Returns:
		이어서 시작할 스텝.

	Raises:
		ValueError: 체크포인트가 없거나 모델 구조가 설정과 다를 때.
	"""
	found = checkpoints(run.folder)
	if not found:
		raise ValueError(f'{run.folder} 에 이어서 학습할 체크포인트가 없어요')
	saved = load_model(found[-1])
	if (saved.config, saved.vocab_size) != (run.model.config, run.model.vocab_size):
		raise ValueError(
			f'{found[-1].name} 의 모델 구조가 config.yaml 과 달라요. 새 실험으로 학습해요'
		)
	run.model.load_state_dict(saved.state_dict())
	state = torch.load(found[-1] / 'trainer.pt', map_location=run.device, weights_only=True)
	for optimizer, values in zip(run.optimizers, state['optimizers'], strict=True):
		optimizer.load_state_dict(values)
	for name in ('metrics.jsonl', 'samples.jsonl'):
		forget_after(run.folder / name, state['step'])
	return state['step']


def _build(config: PretrainConfig, folder: Path, seed: int) -> Run:
	"""데이터셋 · 모델 · 옵티마이저를 준비해요.

	Args:
		config: 사전학습 설정.
		folder: run 폴더.
		seed: 랜덤 시드. 모델의 처음 값을 정해요.

	Returns:
		학습 묶음.
	"""
	device = accelerator()
	if device == 'cuda':
		# 넘친 VRAM 이 시스템 RAM 으로 새면 오류 대신 수십 배 느려져서, 비어 있는 만큼만 쓰게 막아요
		free, total = torch.cuda.mem_get_info()
		torch.cuda.set_per_process_memory_fraction(free / total)
	torch.manual_seed(seed)
	dataset = data_path(config.dataset)
	tokenizer = load_tokenizer(dataset / 'tokenizer.json')
	model = Gpt(config.model, tokenizer.get_vocab_size()).to(device)
	context = config.model.context
	return Run(
		config=config,
		folder=folder,
		seed=seed,
		device=device,
		model=model,
		optimizers=build_optimizers(model, config),
		tokenizer=tokenizer,
		train=load_tokens(dataset / 'train.bin', context),
		val=load_tokens(dataset / 'val.bin', context),
	)


def _write_env(run: Run) -> None:
	"""재현에 필요한 실행 환경과 설정을 env.json 에 남겨요."""
	env = {
		'seed': run.seed,
		'python': sys.version.split()[0],
		'platform': platform.platform(),
		'torch': torch.__version__,
		'device': run.device,
		'gpu': device_name(run.device),
		'parameters': sum(weight.numel() for weight in run.model.parameters()),
		'config': run.config.model_dump(),
	}
	text = json.dumps(env, indent=2, ensure_ascii=False)
	(run.folder / 'env.json').write_text(text, encoding='utf-8')


def _loop(run: Run, start: int) -> None:
	"""끝까지 학습하면서 진행 줄 · 체크포인트 · 쓴 글을 남겨요.

	Args:
		run: 학습 묶음.
		start: 시작할 스텝.

	Raises:
		FloatingPointError: 손실이 숫자가 아니게 됐을 때 (학습률이 너무 높을 때 생겨요).
	"""
	config = run.config
	tokens = config.batch_size * config.grad_accum * config.model.context
	since, clock = start, time.monotonic()
	losses: list[Tensor] = []
	for step in range(start, config.steps):
		loss, norm = run.step(step)
		losses.append(loss)
		done = step + 1
		if done % config.log_every == 0 or done == config.steps:
			mean = torch.stack(losses).mean().item()
			if not math.isfinite(mean):
				raise FloatingPointError(
					f'step {done} 에서 손실이 {mean} 이 됐어요. 학습률을 낮춰요'
				)
			pace = (time.monotonic() - clock) / (done - since)
			row: dict[str, object] = {
				'step': done,
				'of': config.steps,
				'eta_s': round(pace * (config.steps - done)),
				'vram_gb': peak_memory_gb(run.device),
				'loss': round(mean, 4),
				'learning_rate': round(learning_rate(config, step, config.steps), 8),
				'grad_norm': round(norm.item(), 3),
				'tokens_per_s': round(tokens / pace),
			}
			if run.model.experts():
				row['experts'] = [layer.usage() for layer in run.model.experts()]
			print(append_row(run.folder / 'metrics.jsonl', row), flush=True)
			losses, since, clock = [], done, time.monotonic()
		if done % config.save_every == 0 or done == config.steps:
			run.save(done)
			run.look(done)
			# 저장 · 글쓰기에 걸린 시간은 스텝 속도에서 빼요
			losses, since, clock = [], done, time.monotonic()


def pretrain(config: PretrainConfig, folder: Path, seed: int, resume: bool = False) -> Path:
	"""처음부터 끝까지 학습하고 마지막 모델을 final/ 에 저장해요.

	Args:
		config: 사전학습 설정.
		folder: 결과를 남길 run 폴더.
		seed: 랜덤 시드.
		resume: 마지막 체크포인트에서 이어서 학습할지.

	Returns:
		final 폴더 (model.safetensors · config.json · tokenizer.json).

	Raises:
		FileExistsError: 이미 학습한 폴더인데 resume 이 아닐 때.
	"""
	if not resume and checkpoints(folder):
		raise FileExistsError(
			f'{folder} 에 학습한 결과가 있어요. --resume 으로 이어서 하거나 시드를 바꿔요'
		)
	run = _build(config, folder, seed)
	folder.mkdir(parents=True, exist_ok=True)
	_write_env(run)
	if resume:
		start = _resume(run)
	else:
		start = 0
		for name in ('metrics.jsonl', 'samples.jsonl'):
			(folder / name).unlink(missing_ok=True)
		# 아무것도 모를 때 쓴 글을 남겨 둬야 얼마나 배웠는지 보여요
		run.look(0)
	print(f'학습 시작: {start:,} → {config.steps:,} 스텝', flush=True)
	_loop(run, start)
	final = folder / 'final'
	shutil.copytree(
		checkpoints(folder)[-1],
		final,
		ignore=shutil.ignore_patterns('trainer.pt'),
		dirs_exist_ok=True,
	)
	return final
