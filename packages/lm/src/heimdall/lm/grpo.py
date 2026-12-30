"""정답을 기계로 확인할 수 있는 문제로 모델을 다듬어요 (GRPO · Group Relative Policy Optimization).

한 문제에 답을 group 개 써 보고 검증기(`heimdall.lm.reward`)로 채점해요. 같은 문제의 답끼리
점수를 견줘서 평균보다 잘한 답은 더 자주, 못한 답은 덜 나오게 배워요. 점수 모델(가치 모델)이
따로 없어요. 기준 모델은 학습 전 어댑터예요: 그 가중치를 한 벌 복사해 두고 KL 을 잴 때만 바꿔
끼워서, 모델을 두 벌 올리지 않아요 (새 어댑터면 처음 값이 0 이라 베이스와 같아요).

써 본 답 묶음으로 updates 번 고쳐요. 첫 번째는 답을 쓴 바로 그 모델이라 확률 비율이 1 이고, 두
번째부터는 첫 번째에 잰 확률과 견준 비율을 1 ± clip 으로 잘라요 (PPO 잘라내기). 답 쓰기는
transformers 로 하거나, vllm 을 켜면 vLLM 서버로 한 번에 써요 (`heimdall.lm.rollout`). vision 이면
문제의 user 줄 이미지를 같이 보고 풀어요. 어댑터 · 체크포인트 · 이어서 학습은 SFT 와 같아요.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, NamedTuple

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase

from heimdall.core.config import data_path
from heimdall.core.device import Device
from heimdall.lm.config import SftConfig
from heimdall.lm.reward import Problem, correct, read_problems, score
from heimdall.lm.rollout import Writer
from heimdall.lm.sft import IGNORE, Chat, Example, SftRun, collate, make_optimizer, prepare, render
from heimdall.lm.vlm import Vision, pictured

Images = tuple[Path, ...]
"""문제 하나의 이미지 (vision 이 아니면 비어요)."""

WRITE_TOKENS: Final = 12288
"""transformers 로 한 번에 쓰는 토큰 수예요: 줄 수 × (가장 긴 질문 + answer_tokens).

문제 여러 개를 왼쪽 채워 같이 써요. 캐시가 이 토큰 수만큼 커져서 (Qwen3-0.6B 에서 약 1.4GB)
긴 질문은 적게, 짧은 문제는 많이 묶어요. shortcut: 모델 크기와 상관없이 고정이에요. 큰 모델에서
메모리가 모자라면 설정으로 빼요.
"""


class Rollout(NamedTuple):
	"""한 문제에 써 본 답 묶음."""

	examples: list[Example]
	rewards: list[float]
	solved: list[bool]
	images: Images = ()


def token_logps(model: torch.nn.Module, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
	"""답 자리 토큰마다 로그 확률이에요.

	로짓을 답 자리만 골라 32bit 로 바꿔요 (어휘가 큰 모델은 모든 자리를 바꾸면 VRAM 이 모자라요).

	Returns:
		(줄 × 자리 로그 확률, 답 자리 표시). 답이 아닌 자리는 0 이에요.
	"""
	# 이미지 묶음이면 조각 값 · 격자도 같이 넘겨요
	logits = model(**{name: value for name, value in batch.items() if name != 'labels'}).logits
	labels = batch['labels'][:, 1:]
	mask = labels != IGNORE
	picked = logits[:, :-1][mask].float().log_softmax(-1)
	scores = picked.gather(-1, labels[mask].unsqueeze(-1)).squeeze(-1)
	logps = torch.zeros(mask.shape, device=scores.device, dtype=scores.dtype)
	logps[mask] = scores
	return logps, mask


def advantages(rewards: list[float]) -> Tensor:
	"""같은 문제의 답끼리 견준 점수예요: (점수 − 평균) / 표준편차. 다 같으면 모두 0 이에요."""
	values = torch.tensor(rewards, dtype=torch.float32)
	return (values - values.mean()) / (values.std(unbiased=False) + 1e-4)


def clipped_gain(ratio: Tensor, gains: Tensor, clip: float) -> Tensor:
	"""PPO 잘라내기 목표예요: min(비율 × 이득, 자른 비율 × 이득).

	비율이 1 ± clip 을 벗어나 이득 쪽으로 더 가려는 토큰은 기울기가 0 이 돼서, 답을 쓴 모델에서
	너무 멀어지지 않아요. 비율이 1 이면 이득 그대로예요.
	"""
	return torch.minimum(ratio * gains, ratio.clamp(1 - clip, 1 + clip) * gains)


def _stop_ids(model: torch.nn.Module, tokenizer: PreTrainedTokenizerBase) -> set[int]:
	"""답을 끝내는 토큰들이에요 (Qwen3 는 <|im_end|> · <|endoftext|> 둘)."""
	found = getattr(getattr(model, 'generation_config', None), 'eos_token_id', None)
	ids = found if isinstance(found, list) else [found, tokenizer.eos_token_id]
	return {int(token) for token in ids if token is not None}


@dataclass
class GrpoRun(SftRun):
	"""GRPO 한 번에 필요한 것. SFT 묶음에 문제 · 기준 어댑터를 더해요.

	train 은 문제마다 질문 토큰(labels 없음)이라 스텝마다 섞기 · 개수 세기는 SFT 와 같아요.

	Attributes:
		problems: 학습 문제 (train 과 같은 순서).
		eval_problems: 평가 문제 (학습에 섞지 않아요).
		reference: 학습 전 어댑터 가중치 (이름 → 값). KL 을 잴 때만 바꿔 끼워요.
		seen: 지난 진행 줄 이후 답마다 (점수, 정답, KL).
		made: 지난 스텝에 쓴 답 토큰 수.
		images: 학습 문제마다 이미지 (train 과 같은 순서, vision 일 때).
		vision: 이미지 전처리 (vision 일 때).
		writer: 답을 쓰는 vLLM 서버 (vllm 일 때).
		clipped: 지난 진행 줄 이후 두 번째 고치기부터 잘라낸 토큰 비율들.
	"""

	problems: list[Problem] = field(default_factory=list)
	eval_problems: list[Problem] = field(default_factory=list)
	reference: dict[str, Tensor] = field(default_factory=dict)
	seen: list[tuple[float, bool, float]] = field(default_factory=list)
	made: int = 0
	images: list[Images] = field(default_factory=list)
	vision: Vision | None = None
	writer: Writer | None = None
	clipped: list[float] = field(default_factory=list)

	@property
	def per_step(self) -> int:
		"""한 스텝에 푸는 문제 수예요."""
		return self.config.grad_accum

	def tokens(self, picks: list[int]) -> int:
		"""지난 스텝에 쓴 답 토큰 수예요 (답은 스텝 안에서 써서 picks 로 셀 수 없어요)."""
		return self.made

	def _batch(self, examples: list[Example], images: Images) -> dict[str, Tensor]:
		"""한 문제의 답 묶음을 올려요. 이미지 문제면 답마다 같은 이미지를 붙여요."""
		if self.vision is None:
			return collate(examples, self.pad, self.device)
		return self.vision.batch(examples, list(images) * len(examples), self.device)

	def _inputs(self, prompts: list[list[int]], count: int, images: Images) -> dict[str, Tensor]:
		"""질문마다 count 줄로 올린 generate 입력이에요 (짧은 질문은 왼쪽을 채워요).

		이미지 문제면 이미지 값까지 붙여요. 이미지 문제는 문제마다 따로 써서 질문 하나만 받아요.
		"""
		width = max(len(prompt) for prompt in prompts)
		rows = [prompt for prompt in prompts for _ in range(count)]
		start = torch.tensor(
			[[self.pad] * (width - len(row)) + row for row in rows], device=self.device
		)
		mask = torch.tensor(
			[[0] * (width - len(row)) + [1] * len(row) for row in rows], device=self.device
		)
		inputs = {'input_ids': start, 'attention_mask': mask}
		if self.vision is None:
			return inputs
		pixels = self.vision.pixels(list(images) * count)
		return {
			**inputs,
			**{name: value.to(self.device) for name, value in pixels.items()},
			'mm_token_type_ids': (start == self.vision.pad).long(),
		}

	def _generate(
		self,
		prompts: list[list[int]],
		count: int,
		sample: bool,
		images: Images = (),
		tokens: int | None = None,
	) -> list[list[list[int]]]:
		"""질문마다 답을 count 개 한 번에 써요 (tokens 까지, 없으면 answer_tokens). 빈칸은 잘라요.

		sample 이면 모델의 추천 값(Qwen3 는 temperature 0.6 · top_k 20) 대신 있는 그대로의
		확률(temperature 1)로 골라요. 그래야 학습하는 확률과 답을 고른 확률이 같아요.
		"""
		training = self.model.training
		self.model.eval()
		self.model.config.use_cache = True
		options = (
			{'do_sample': True, 'temperature': 1.0, 'top_k': 0, 'top_p': 1.0}
			if sample
			else {'do_sample': False}
		)
		try:
			with torch.no_grad():
				# PeftModel 은 generate 를 안쪽 모델로 넘겨서 타입 정의에는 안 보여요
				written = self.model.generate(  # pyright: ignore[reportCallIssue]
					**self._inputs(prompts, count, images),
					max_new_tokens=tokens or self.config.answer_tokens,
					pad_token_id=self.pad,
					**options,
				)
		finally:
			self.model.config.use_cache = False
			self.model.train(training)
		rows = [self._cut(row) for row in written[:, max(map(len, prompts)) :].tolist()]
		return [rows[start : start + count] for start in range(0, len(rows), count)]

	def _chunks(
		self, prompts: list[list[int]], count: int, tokens: int | None = None
	) -> list[list[list[int]]]:
		"""한 번에 쓸 질문 묶음이에요 (순서 그대로). 글은 WRITE_TOKENS 까지, 이미지는 하나씩."""
		answer = tokens or self.config.answer_tokens
		chunks: list[list[list[int]]] = []
		width = 0
		for prompt in prompts:
			grown = max(width, len(prompt))
			rows = (len(chunks[-1]) + 1) * count if chunks else 0
			fits = rows * (grown + answer) <= WRITE_TOKENS
			if chunks and self.vision is None and fits:
				chunks[-1].append(prompt)
				width = grown
			else:
				chunks.append([prompt])
				width = len(prompt)
		return chunks

	def _cut(self, answer: list[int]) -> list[int]:
		"""첫 끝 토큰까지만 남겨요 (뒤는 빈칸이에요)."""
		stops = _stop_ids(self.model, self.tokenizer)
		end = next((i + 1 for i, token in enumerate(answer) if token in stops), len(answer))
		return answer[:end]

	def _write(
		self, picks: list[int], count: int, sample: bool, seed: int
	) -> list[list[list[int]]]:
		"""문제마다 답을 count 개 써요. vLLM 이면 지금 어댑터를 끼우고 한 번에 써요."""
		if self.vision is not None and self.writer is None:
			return [
				self._generate([self.train[index].ids], count, sample, self.images[index])[0]
				for index in picks
			]
		return self._write_ids([self.train[index].ids for index in picks], count, sample, seed)

	def _write_ids(
		self, prompts: list[list[int]], count: int, sample: bool, seed: int
	) -> list[list[list[int]]]:
		"""글 질문 토큰마다 답을 count 개 써요 (학습 문제가 아닌 질문도)."""
		if self.writer is None:
			return [
				group
				for chunk in self._chunks(prompts, count)
				for group in self._generate(chunk, count, sample)
			]
		answers = self._sync().write(prompts, count, self.config.answer_tokens, sample, seed)
		return [[self._cut(answer) for answer in group] for group in answers]

	def _complete(self, prompts: list[list[int]], tokens: int) -> list[list[int]]:
		"""글 질문마다 greedy 답 하나예요 (tokens 까지, vLLM 이면 한 번에)."""
		if self.writer is None:
			chunks = self._chunks(prompts, 1, tokens)
			return [
				group[0]
				for chunk in chunks
				for group in self._generate(chunk, 1, False, tokens=tokens)
			]
		found = self._sync().write(prompts, 1, tokens, False, 0)
		return [self._cut(group[0]) for group in found]

	def _sync(self) -> Writer:
		"""지금 어댑터를 저장해서 vLLM 서버에 끼워요."""
		assert self.writer is not None
		self.model.save_pretrained(str(self.writer.adapter))
		self.writer.load()
		return self.writer

	def _text(self, answer: list[int]) -> str:
		"""답 토큰을 글로 바꿔요."""
		return str(self.tokenizer.decode(answer, skip_special_tokens=True))

	def _score(self, index: int, answers: list[list[int]]) -> Rollout:
		"""문제 하나에 써 본 답들을 채점해요."""
		prompt, problem = self.train[index].ids, self.problems[index]
		self.made += sum(len(answer) for answer in answers)
		texts = [self._text(answer) for answer in answers]
		return Rollout(
			examples=[
				Example(prompt + answer, [IGNORE] * len(prompt) + answer) for answer in answers
			],
			rewards=[score(text, problem.answer, self.config.rewards) for text in texts],
			solved=[correct(text, problem.answer) for text in texts],
			images=self.images[index] if self.images else (),
		)

	def _swap(self) -> None:
		"""지금 어댑터와 학습 전 어댑터 가중치를 맞바꿔요 (복사 없이 저장 자리만 바꿔요)."""
		for name, weight in self.model.named_parameters():
			if name in self.reference:
				weight.data, self.reference[name] = self.reference[name], weight.data

	def _reference_logps(self, rollout: Rollout) -> list[Tensor]:
		"""학습 전 어댑터로 잰 답 토큰 로그 확률이에요 (묶음마다)."""
		size, found = self.config.batch_size, []
		training = self.model.training
		self.model.eval()
		self._swap()
		try:
			with (
				torch.no_grad(),
				torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'),
			):
				for start in range(0, len(rollout.examples), size):
					batch = self._batch(rollout.examples[start : start + size], rollout.images)
					found.append(token_logps(self.model, batch)[0])
		finally:
			self._swap()
			self.model.train(training)
		return found

	def _chunk_loss(
		self,
		examples: list[Example],
		gains: Tensor,
		ref: Tensor,
		images: Images,
		old: Tensor | None,
	) -> tuple[Tensor, list[float], Tensor]:
		"""답 묶음의 GRPO 손실 합이에요: 답마다 토큰 평균 −(잘라낸 비율 × 이득) + β × KL.

		Args:
			examples: 답 묶음.
			gains: 답마다 이득.
			ref: 기준 모델 로그 확률.
			images: 문제의 이미지.
			old: 첫 번째 고치기에 잰 로그 확률. 첫 번째면 None 이에요 (비율 1).

		Returns:
			(답마다 손실의 합, 답마다 KL, 지금 로그 확률). 나누기는 부르는 쪽에서 해요.
		"""
		batch = self._batch(examples, images)
		with torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'):
			logps, mask = token_logps(self.model, batch)
		ratio = torch.exp(logps - (logps.detach() if old is None else old))
		gain = clipped_gain(ratio, gains.to(self.device).unsqueeze(1), self.config.clip)
		if old is not None:
			outside = (ratio.detach() - 1).abs() > self.config.clip
			self.clipped.append(((outside & mask).sum() / mask.sum().clamp(min=1)).item())
		gap = ref - logps
		kl = torch.exp(gap) - gap - 1
		per_token = -gain + self.config.beta * kl
		counts = mask.sum(1).clamp(min=1)
		losses = (per_token * mask).sum(1) / counts
		kls = ((kl * mask).sum(1) / counts).detach().tolist()
		return losses.sum(), kls, logps.detach()

	def _learn(
		self, number: int, rollout: Rollout, refs: list[Tensor], olds: dict, share: float
	) -> tuple[Tensor, list[float]]:
		"""한 문제의 답 묶음으로 기울기를 모아요 (한 번 고치기 분량).

		첫 번째 고치기에 잰 로그 확률을 olds 에 (문제 번호, 묶음 번호)로 남기고, 두 번째부터 써요.
		"""
		gains = advantages(rollout.rewards)
		size = self.config.batch_size
		total, kls = torch.zeros((), device=self.device), []
		for chunk, start in enumerate(range(0, len(rollout.examples), size)):
			key = (number, chunk)
			loss, kl, logps = self._chunk_loss(
				rollout.examples[start : start + size],
				gains[start : start + size],
				refs[chunk],
				rollout.images,
				olds.get(key),
			)
			olds.setdefault(key, logps)
			(loss * share).backward()
			total += loss.detach() * share
			kls.extend(kl)
		return total, kls

	def step(self, step: int) -> tuple[Tensor, Tensor]:
		"""문제 grad_accum 개를 풀어 보고 updates 번 고쳐요.

		Args:
			step: 0 부터 세는 스텝.

		Returns:
			(첫 번째 고치기의 손실, 마지막 고치기의 자르기 전 기울기 크기).
		"""
		picks = self.picks(step)
		# 답 고르기 · 어댑터 dropout 을 (시드, 스텝)으로 정해야 이어서 학습해도 같아요
		seed = self.seed * 1_000_003 + step
		torch.manual_seed(seed)
		self.made = 0
		answers = self._write(picks, self.config.group, sample=True, seed=seed)
		rollouts = [self._score(index, found) for index, found in zip(picks, answers, strict=True)]
		learn = [
			number for number, r in enumerate(rollouts) if advantages(r.rewards).abs().sum() > 0
		]
		refs = {number: self._reference_logps(rollouts[number]) for number in learn}
		kls = [[0.0] * len(rollout.rewards) for rollout in rollouts]
		share, olds = 1 / (len(picks) * self.config.group), {}
		first, norm = torch.zeros((), device=self.device), torch.zeros(())
		# 이득이 모두 0 이면 고칠 것이 없어서 한 번만 (빈 기울기로) 넘어가요
		for update in range(self.config.updates if learn else 1):
			for number in learn:
				loss, kl = self._learn(number, rollouts[number], refs[number], olds, share)
				if update == 0:
					first, kls[number] = first + loss, kl
			norm = self.update(step)
		for rollout, kl in zip(rollouts, kls, strict=True):
			self.seen.extend(zip(rollout.rewards, rollout.solved, kl, strict=True))
		return first, norm

	def extras(self) -> dict[str, float]:
		"""지난 진행 줄 이후 답의 평균 점수(reward) · 정답 비율(solved) · KL · 잘라낸 비율이에요."""
		if not self.seen:
			return {}
		rewards, solved, kls = zip(*self.seen, strict=True)
		self.seen.clear()
		found = {
			'reward': round(sum(rewards) / len(rewards), 3),
			'solved': round(sum(solved) / len(solved), 3),
			'kl': round(sum(kls) / len(kls), 5),
		}
		if self.clipped:
			found['clipped'] = round(sum(self.clipped) / len(self.clipped), 4)
			self.clipped.clear()
		return found

	def evaluate(self) -> dict[str, float | None]:
		"""평가 문제를 greedy 로 하나씩 풀어 본 정답 비율 · 평균 점수예요."""
		problems = self.eval_problems[: self.config.eval_problems]
		if not problems:
			return {'val_loss': None}
		solved, rewards = 0, 0.0
		for problem, answer in zip(problems, self._solve(problems), strict=True):
			text = self._text(answer)
			solved += correct(text, problem.answer)
			rewards += score(text, problem.answer, self.config.rewards)
		return {
			'val_loss': None,
			'val_solved': round(solved / len(problems), 3),
			'val_reward': round(rewards / len(problems), 3),
		}

	def _solve(self, problems: list[Problem]) -> list[list[int]]:
		"""평가 문제마다 greedy 답 하나예요 (vLLM 이면 한 번에)."""
		prompts = [prompt_ids(self.tokenizer, self.vision, problem) for problem in problems]
		if self.vision is not None:
			return [
				self._generate([ids], 1, sample=False, images=images)[0][0]
				for ids, images in prompts
			]
		return self._complete([ids for ids, _ in prompts], self.config.answer_tokens)


def encode_prompt(tokenizer: PreTrainedTokenizerBase, prompt: Chat) -> list[int]:
	"""질문까지의 대화를 대화 틀로 감싼 토큰이에요 (끝에 assistant 차례 머리를 붙여요)."""
	return list(
		tokenizer(render(tokenizer, prompt, prompt=True), add_special_tokens=False)['input_ids']
	)


def prompt_ids(
	tokenizer: PreTrainedTokenizerBase, vision: Vision | None, problem: Problem
) -> tuple[list[int], Images]:
	"""문제의 질문 토큰과 이미지예요. vision 이면 이미지 자리를 이미지 조각 수만큼 늘려요.

	Raises:
		ValueError: vision 인데 질문에 이미지가 없을 때.
	"""
	if vision is None:
		return encode_prompt(tokenizer, problem.prompt), ()
	messages, images = pictured(problem.prompt, data_path)
	if not images:
		raise ValueError('이미지 학습(vision) 문제는 질문의 user 줄에 "image" 가 있어야 해요')
	grids = vision.pixels(images)['image_grid_thw']
	return vision.ids(vision.text(messages, grids, prompt=True)), tuple(images)


def _problems(
	tokenizer: PreTrainedTokenizerBase, vision: Vision | None, path: str | None, room: int
) -> tuple[list[Problem], list[Example], list[Images], int]:
	"""문제 파일을 읽어 질문 토큰으로 바꿔요. 질문이 room 보다 길면 빼고 그 수를 같이 돌려줘요."""
	if path is None:
		return [], [], [], 0
	read = read_problems(data_path(path))
	kept, prompts, images = [], [], []
	for problem in read:
		ids, found = prompt_ids(tokenizer, vision, problem)
		if len(ids) <= room:
			kept.append(problem)
			prompts.append(Example(ids, []))
			images.append(found)
	return kept, prompts, images, len(read) - len(kept)


def _writer(config: SftConfig, folder: Path, device: Device) -> Writer | None:
	"""vllm 이면 답을 쓸 vLLM 서버를 띄워요. 학습 모델보다 먼저 올려야 메모리 몫을 나눠요."""
	if not config.vllm:
		return None
	# self_reward 심사 질문은 질문 + 답에 심사 글이 더 붙어서 context 보다 조금 길어요
	room = config.context + 256
	writer = Writer(config.base, folder, config.lora.r, room, config.vllm_memory)
	if device == 'cuda':
		# 학습 프로세스 몫을 서버가 잡고 남은 만큼으로 다시 정해요 (넘치면 RAM 으로 새서 느려져요)
		free, total = torch.cuda.mem_get_info()
		torch.cuda.set_per_process_memory_fraction(free / total)
	return writer


def build(
	config: SftConfig,
	folder: Path,
	seed: int,
	device: Device,
	tokenizer: PreTrainedTokenizerBase,
	kind: type[GrpoRun] = GrpoRun,
) -> GrpoRun:
	"""문제 · 모델 · 학습 전 어댑터 복사본 · 옵티마이저를 준비해요 (vllm 이면 서버도).

	Args:
		config: objective 가 grpo (또는 rest) 인 설정.
		folder: run 폴더.
		seed: 랜덤 시드.
		device: 학습 장치.
		tokenizer: 베이스 모델 토크나이저.
		kind: 만들 학습 묶음 종류 (rest 는 같은 문제 · 답 쓰기를 쓰는 RestRun).

	Returns:
		학습 묶음.

	Raises:
		ValueError: 학습 문제가 하나도 없을 때.
	"""
	vision = Vision(config.base, tokenizer, config.image_pixels) if config.vision else None
	room = config.context - config.answer_tokens
	problems, prompts, images, dropped = _problems(tokenizer, vision, config.train, room)
	if not problems:
		raise ValueError(
			f'{config.train} 에 학습할 문제가 없어요 '
			f'(질문이 context − answer_tokens = {room} 토큰보다 길 수도 있어요)'
		)
	evals, _, _, _ = _problems(tokenizer, vision, config.eval, room)
	writer = _writer(config, folder, device)
	model = prepare(config, seed, device)
	reference = {
		name: weight.detach().clone()
		for name, weight in model.named_parameters()
		if weight.requires_grad
	}
	return kind(
		config=config,
		folder=folder,
		seed=seed,
		device=device,
		model=model,
		tokenizer=tokenizer,
		optimizer=make_optimizer(model, config, device),
		train=prompts,
		eval=[],
		steps=config.steps or max(1, math.ceil(config.epochs * len(problems) / config.grad_accum)),
		dropped=dropped,
		problems=problems,
		eval_problems=evals,
		reference=reference,
		images=images if vision else [],
		vision=vision,
		writer=writer,
	)
