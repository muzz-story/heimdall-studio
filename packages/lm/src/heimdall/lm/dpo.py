"""선호 쌍으로 모델을 다듬어요 (DPO · Direct Preference Optimization).

같은 질문에 사람이 고른 답(chosen)과 안 고른 답(rejected)을 주면, 고른 답의 확률은 올리고
안 고른 답의 확률은 내려요. 기준 모델(학습 전 모델)에서 너무 멀어지지 않게 beta 로 잡아요.
따로 점수 모델이 없어도 돼요. 기준 모델의 확률은 학습 전에 한 번 재 두고 써서, 모델을 두 벌
올리지 않아요. 어댑터 · 체크포인트 · 이어서 학습은 SFT 와 같은 틀이에요 (`heimdall.lm.sft`).

기준 모델 없이 배우는 손실도 골라요 (`preference`). SimPO 는 답 토큰 평균 로그 확률의 차이가 gamma
보다 크게, ORPO 는 고른 답 SFT 손실에 오즈비 손실을 더해요. 둘 다 기준 확률을 재지 않아서 빨라요.

vision 이면 질문의 user 줄에 이미지가 있는 선호 쌍(블라인드 투표의 `-images.jsonl`)으로 VLM 을
다듬어요. 고른 답 · 안 고른 답이 같은 이미지를 같이 봐요 (`heimdall.lm.vlm`).
"""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.functional import logsigmoid
from transformers import PreTrainedTokenizerBase

from heimdall.core.config import data_path
from heimdall.core.device import Device
from heimdall.lm.config import SftConfig
from heimdall.lm.formats import read_pairs
from heimdall.lm.sft import (
	EVAL_LIMIT,
	IGNORE,
	Example,
	SftRun,
	collate,
	encode,
	make_optimizer,
	prepare,
)
from heimdall.lm.vlm import Picture, Vision, pictured


class Pair(NamedTuple):
	"""토큰으로 바꾼 선호 쌍 하나. 둘 다 마지막 답 자리만 정답이에요."""

	chosen: Example
	rejected: Example
	images: tuple[Path, ...] = ()
	"""질문의 이미지 (vision 일 때, 두 답이 같이 봐요)."""


def _encode_pair(
	tokenizer: PreTrainedTokenizerBase,
	vision: Vision | None,
	chat: list[dict],
	context: int,
) -> tuple[Example | None, tuple[Path, ...]]:
	"""답 하나까지의 대화를 토큰으로 바꿔요. vision 이면 이미지 자리를 늘리고 이미지도 돌려줘요.

	Raises:
		ValueError: vision 인데 질문에 이미지가 없을 때.
	"""
	if vision is None:
		return encode(tokenizer, chat, context, True), ()
	messages, images = pictured(chat, data_path)
	if not images:
		raise ValueError('이미지 학습(vision) 선호 쌍은 질문의 user 줄에 "image" 가 있어야 해요')
	return vision.encode(Picture(messages, images), context), tuple(images)


def _encode_pairs(
	tokenizer: PreTrainedTokenizerBase, path: str | None, context: int, vision: Vision | None
) -> tuple[list[Pair], int]:
	"""선호 쌍 파일을 토큰으로 바꿔요. 잘려서 답이 안 남은 쌍 수도 같이 돌려줘요."""
	if path is None:
		return [], 0
	read = read_pairs(data_path(path))
	pairs = []
	for prompt, chosen, rejected in read:
		good, images = _encode_pair(
			tokenizer, vision, [*prompt, {'role': 'assistant', 'content': chosen}], context
		)
		bad, _ = _encode_pair(
			tokenizer, vision, [*prompt, {'role': 'assistant', 'content': rejected}], context
		)
		if good and bad:
			pairs.append(Pair(good, bad, images))
	return pairs, len(read) - len(pairs)


def answer_logps(model: nn.Module, batch: dict[str, Tensor], average: bool = False) -> Tensor:
	"""줄마다 답 토큰 로그 확률의 합이에요. average 면 답 토큰 수로 나눈 평균이에요.

	로짓을 답 자리만 골라 32bit 로 바꿔요. 어휘가 큰 모델(Qwen3 15만)은 모든 자리를 바꾸면
	VRAM 이 모자라요.
	"""
	# 이미지 묶음이면 조각 값 · 격자도 같이 넘겨요
	logits = model(**{name: value for name, value in batch.items() if name != 'labels'}).logits
	labels = batch['labels'][:, 1:]
	mask = labels != IGNORE
	picked = logits[:, :-1][mask].float().log_softmax(-1)
	scores = picked.gather(-1, labels[mask].unsqueeze(-1)).squeeze(-1)
	rows = mask.nonzero()[:, 0]
	sums = torch.zeros(len(labels), device=scores.device).index_add(0, rows, scores)
	return sums / mask.sum(1).clamp(min=1) if average else sums


def margins(logps: Tensor, ref: Tensor, beta: float) -> Tensor:
	"""쌍마다 DPO 보상 차이예요: beta × (고른 답이 기준보다 오른 만큼 − 안 고른 답이 오른 만큼).

	Args:
		logps: 지금 모델의 [고른 답들 …, 안 고른 답들 …] 로그 확률.
		ref: 기준 모델의 (쌍 수, 2) 로그 확률 (0 = 고른 답, 1 = 안 고른 답).
		beta: DPO beta.

	Returns:
		쌍마다 차이. 0 보다 크면 고른 답 쪽으로 배운 거예요.
	"""
	chosen, rejected = logps.chunk(2)
	return beta * ((chosen - ref[:, 0]) - (rejected - ref[:, 1]))


def _log_odds(mean_logp: Tensor) -> Tensor:
	"""평균 로그 확률 p 의 로그 오즈 log(p / (1 − p)) 예요."""
	# 확률이 1 에 붙으면 log(1 − p) 가 −inf 라 조금 띄워요
	return mean_logp - torch.log1p(-mean_logp.exp().clamp(max=1 - 1e-6))


def gaps(config: SftConfig, logps: Tensor, ref: Tensor) -> Tensor:
	"""쌍마다 고른 답이 앞선 정도예요. 0 보다 크면 고른 답 쪽이에요.

	Args:
		config: preference · beta · gamma 를 읽어요.
		logps: [고른 답들 …, 안 고른 답들 …] 로그 확률 (SimPO · ORPO 는 답 토큰 평균).
		ref: DPO 기준 모델 로그 확률 (쌍 수, 2). SimPO · ORPO 는 안 써요.
	"""
	chosen, rejected = logps.chunk(2)
	if config.preference == 'simpo':
		return config.beta * (chosen - rejected) - config.gamma
	if config.preference == 'orpo':
		return _log_odds(chosen) - _log_odds(rejected)
	return margins(logps, ref, config.beta)


def pair_loss(config: SftConfig, logps: Tensor, gap: Tensor) -> Tensor:
	"""쌍 묶음의 손실 −log σ(앞선 정도) 예요. ORPO 는 고른 답 SFT 손실에 beta 만큼 더해요."""
	loss = -logsigmoid(gap).mean()
	if config.preference == 'orpo':
		return -logps.chunk(2)[0].mean() + config.beta * loss
	return loss


@dataclass
class DpoRun(SftRun):
	"""DPO 한 번에 필요한 것. SFT 묶음에 선호 쌍 · 기준 확률을 더해요.

	train 은 고른 답들이라서 스텝마다 섞기 · 개수 세기는 SFT 와 같아요.

	Attributes:
		pairs: 학습 선호 쌍.
		eval_pairs: 평가 선호 쌍 (학습에 섞지 않아요).
		ref: 학습 쌍의 기준 모델 로그 확률 (쌍 수, 2).
		eval_ref: 평가 쌍의 기준 모델 로그 확률.
		seen: 지난 진행 줄 이후 쌍마다 보상 차이.
		vision: 이미지 전처리 (vision 일 때).
	"""

	pairs: list[Pair]
	eval_pairs: list[Pair]
	ref: Tensor
	eval_ref: Tensor
	seen: list[Tensor] = field(default_factory=list)
	vision: Vision | None = None

	def _logps(self, pairs: list[Pair]) -> Tensor:
		"""쌍 묶음의 [고른 답들, 안 고른 답들] 로그 확률이에요."""
		rows = [pair.chosen for pair in pairs] + [pair.rejected for pair in pairs]
		if self.vision is None:
			batch = collate(rows, self.pad, self.device)
		else:
			# 고른 답들 다음 안 고른 답들이라, 이미지도 같은 순서로 두 번이에요
			images = [image for pair in pairs for image in pair.images] * 2
			batch = self.vision.batch(rows, images, self.device)
		with torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'):
			return answer_logps(self.model, batch, average=self.config.preference != 'dpo')

	def reference(self, pairs: list[Pair]) -> Tensor:
		"""지금(학습 전) 모델의 로그 확률을 재 둬요. 이것이 기준 모델이에요."""
		self.model.eval()
		found = []
		with torch.no_grad():
			for start in range(0, len(pairs), self.config.batch_size):
				logps = self._logps(pairs[start : start + self.config.batch_size])
				found.append(torch.stack(logps.chunk(2), dim=1).cpu())
		self.model.train()
		return torch.cat(found) if found else torch.zeros(0, 2)

	def tokens(self, picks: list[int]) -> int:
		"""고른 답 · 안 고른 답 토큰을 같이 세요."""
		return sum(len(self.pairs[i].chosen.ids) + len(self.pairs[i].rejected.ids) for i in picks)

	def batch_loss(self, picks: list[int]) -> Tensor:
		"""쌍 묶음의 선호 손실이에요 (DPO · SimPO · ORPO)."""
		logps = self._logps([self.pairs[i] for i in picks])
		gap = gaps(self.config, logps, self.ref[picks].to(self.device))
		self.seen.append(gap.detach())
		return pair_loss(self.config, logps, gap)

	def extras(self) -> dict[str, float]:
		"""고른 답 쪽이 이긴 쌍의 비율(accuracy)과 보상 차이 평균(margin)이에요."""
		if not self.seen:
			return {}
		gaps = torch.cat(self.seen)
		self.seen.clear()
		return {
			'accuracy': round((gaps > 0).float().mean().item(), 3),
			'margin': round(gaps.mean().item(), 4),
		}

	def evaluate(self) -> dict[str, float | None]:
		"""평가 쌍의 선호 손실 · 맞힌 비율이에요."""
		pairs = self.eval_pairs[:EVAL_LIMIT]
		if not pairs:
			return {'val_loss': None}
		size, found, logps = self.config.batch_size, [], []
		with torch.no_grad():
			for start in range(0, len(pairs), size):
				part = self._logps(pairs[start : start + size])
				ref = self.eval_ref[start : start + size].to(self.device)
				found.append(gaps(self.config, part, ref))
				logps.append(torch.stack(part.chunk(2)))
		gap = torch.cat(found)
		every = torch.cat(logps, dim=1).flatten()
		return {
			'val_loss': round(pair_loss(self.config, every, gap).item(), 4),
			'val_accuracy': round((gap > 0).float().mean().item(), 3),
		}


def build(
	config: SftConfig, folder: Path, seed: int, device: Device, tokenizer: PreTrainedTokenizerBase
) -> DpoRun:
	"""선호 쌍 · 모델 · 기준 확률 · 옵티마이저를 준비해요.

	Args:
		config: objective 가 dpo 인 설정.
		folder: run 폴더.
		seed: 랜덤 시드.
		device: 학습 장치.
		tokenizer: 베이스 모델 토크나이저.

	Returns:
		기준 확률까지 잰 학습 묶음.

	Raises:
		ValueError: 학습 선호 쌍이 하나도 없을 때.
	"""
	vision = Vision(config.base, tokenizer, config.image_pixels) if config.vision else None
	pairs, dropped = _encode_pairs(tokenizer, config.train, config.context, vision)
	if not pairs:
		raise ValueError(
			f'{config.train} 에 학습할 선호 쌍이 없어요 '
			f'(context {config.context} 로 잘라 답이 안 남았을 수도 있어요)'
		)
	evals, _ = _encode_pairs(tokenizer, config.eval, config.context, vision)
	model = prepare(config, seed, device)
	size = config.batch_size * config.grad_accum
	run = DpoRun(
		config=config,
		folder=folder,
		seed=seed,
		device=device,
		model=model,
		tokenizer=tokenizer,
		optimizer=make_optimizer(model, config, device),
		train=[pair.chosen for pair in pairs],
		eval=[],
		steps=config.steps or max(1, math.ceil(config.epochs * len(pairs) / size)),
		dropped=dropped,
		pairs=pairs,
		eval_pairs=evals,
		ref=torch.zeros(0, 2),
		eval_ref=torch.zeros(0, 2),
		vision=vision,
	)
	if config.preference != 'dpo':
		# SimPO · ORPO 는 기준 모델을 안 써요
		run.ref, run.eval_ref = torch.zeros(len(pairs), 2), torch.zeros(len(evals), 2)
		return run
	print(f'기준 모델 확률 재기: 선호 쌍 {len(pairs) + len(evals):,}개', flush=True)
	run.ref = run.reference(pairs)
	run.eval_ref = run.reference(evals[:EVAL_LIMIT])
	return run
