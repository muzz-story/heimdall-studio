"""자기 개선 학습이에요 (ReST-EM · Singh 외 2023, "Beyond Human Data").

한 바퀴(round)는 두 걸음이에요.

1. 풀기 (E-step): 지금 모델이 학습 문제 round_problems 개에 답을 group 개씩 써요. 검증기
   (`heimdall.lm.reward.correct`)로 맞은 답만, 문제마다 다른 답으로 per_problem 개까지 남겨요.
   끝 토큰까지 못 쓰고 잘린 답은 맞아도 빼요 (멈추지 않는 버릇을 배우지 않게).
2. 배우기 (M-step): 어댑터를 학습 전 값으로 되돌리고 옵티마이저도 새로 만든 뒤, 남긴 답으로
   round_steps 스텝 SFT 해요 (답 자리만 손실). 논문처럼 바퀴마다 처음에서 다시 배워서 지난 바퀴의
   치우침이 쌓이지 않아요. 다음 바퀴는 이렇게 나아진 모델이 다시 풀어요.

past_rounds 를 주면 지난 바퀴들에 남긴 답도 같이 배워요 (논문은 0).
남긴 답은 run 폴더 rounds/round-<n>.jsonl 에 써요 (첫 줄은 그 바퀴의 정답 비율). 모델이 스스로
만든 학습 데이터를 볼 수 있고, 바퀴 중간에서 이어서 학습하면 다시 풀지 않고 읽어요. 학습률은
바퀴마다 warmup 부터 다시 올려요. 답 쓰기 · 이미지 문제 · vLLM · 평가(평가 문제를 greedy 로 푼
정답 비율)는 GRPO 와 같아요. 사람 정답이 아니라 이 모델이 쓴 답으로 배우지만, 맞았는지는 문제의
정답으로 가려요.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from heimdall.lm.grpo import GrpoRun, Images, _stop_ids
from heimdall.lm.pretrain import learning_rate
from heimdall.lm.reward import correct
from heimdall.lm.sft import IGNORE, Example, collate, make_optimizer, shuffled


@dataclass
class RestRun(GrpoRun):
	"""rest 한 번에 필요한 것. GRPO 묶음(문제 · 답 쓰기 · 학습 전 어댑터)에 이번 바퀴의 답을 더해요.

	Attributes:
		round: 지금 바퀴 (0 부터). 아직 안 풀었으면 -1 이에요.
		kept: 이번 바퀴에 남긴 답 (질문 + 답 토큰, 손실은 답 자리만).
		kept_images: 남긴 답마다 문제 이미지 (vision 일 때).
		round_solved: 이번 바퀴에 써 본 답의 정답 비율.
	"""

	round: int = -1
	kept: list[Example] = field(default_factory=list)
	kept_images: list[Images] = field(default_factory=list)
	round_solved: float = 0.0

	def __post_init__(self) -> None:
		"""전체 스텝은 바퀴 수 × 바퀴마다 스텝이에요 (epochs · steps 는 안 써요)."""
		self.steps = self.config.rounds * self.config.round_steps

	def rate(self, step: int) -> float:
		"""바퀴 안에서 센 학습률이에요 (바퀴마다 처음부터 다시 배워서)."""
		size = self.config.round_steps
		return learning_rate(self.config, step % size, size)

	def step(self, step: int) -> tuple[Tensor, Tensor]:
		"""바퀴 첫 스텝이면 풀고 고른 뒤, 남긴 답으로 한 스텝 SFT 해요.

		Args:
			step: 0 부터 세는 스텝.

		Returns:
			(손실, 자르기 전 기울기 크기). 남긴 답이 없으면 손실 0 으로 그냥 넘어가요.
		"""
		size = self.config.round_steps
		if step // size != self.round:
			self._begin(step // size, fresh=step % size == 0)
		torch.manual_seed(self.seed * 1_000_003 + step)
		per_step = self.config.batch_size * self.config.grad_accum
		key = (self.seed, self.round)
		picks = shuffled(key, len(self.kept), step % size, per_step) if self.kept else []
		total = torch.zeros((), device=self.device)
		self.made = 0
		for start in range(0, len(picks), self.config.batch_size):
			chosen = picks[start : start + self.config.batch_size]
			loss = self._loss(chosen) / self.config.grad_accum
			loss.backward()
			total += loss.detach()
			self.made += sum(len(self.kept[index].ids) for index in chosen)
		return total, self.update(step)

	def _loss(self, picks: list[int]) -> Tensor:
		"""남긴 답 묶음의 SFT 손실이에요 (이미지 문제면 답마다 그 문제 이미지를 붙여요)."""
		examples = [self.kept[index] for index in picks]
		if self.vision is None:
			batch = collate(examples, self.pad, self.device)
		else:
			images = [image for index in picks for image in self.kept_images[index]]
			batch = self.vision.batch(examples, images, self.device)
		with torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'):
			return self.model(**batch, use_cache=False).loss

	def _begin(self, number: int, fresh: bool) -> None:
		"""바퀴를 시작해요: 지금 모델로 풀어 고르고(파일이 있으면 읽고), 어댑터를 되돌려요.

		Args:
			number: 바퀴 번호 (0 부터).
			fresh: 바퀴 첫 스텝인지. 바퀴 중간에서 이어서 학습할 때는 False 라 되돌리지 않아요.
		"""
		self.round = number
		file = self._file(number)
		if fresh or not file.exists():
			# 지난 바퀴에서 배운 모델이 풀어야 해서, 되돌리기는 풀고 난 뒤예요
			lines = self._round_answers(number)
			file.parent.mkdir(parents=True, exist_ok=True)
			file.write_text(
				'\n'.join(json.dumps(row, ensure_ascii=False) for row in lines) + '\n', 'utf-8'
			)
		else:
			lines = [json.loads(line) for line in file.read_text('utf-8').splitlines() if line]
		if fresh:
			self._reset()
		self.round_solved = lines[0]['solved']
		rows = lines[1:] + self._past(number)
		self.kept = [
			Example(
				self.train[row['problem']].ids + row['ids'],
				[IGNORE] * len(self.train[row['problem']].ids) + row['ids'],
			)
			for row in rows
		]
		self.kept_images = [self.images[row['problem']] if self.images else () for row in rows]
		print(
			f'바퀴 {number + 1}/{self.config.rounds}: 정답 비율 {self.round_solved:.3f} · '
			f'남긴 답 {len(self.kept)}개',
			flush=True,
		)

	def _file(self, number: int) -> Path:
		"""바퀴 number (0 부터) 의 파일이에요 (rounds/round-<n>.jsonl)."""
		return self.folder / 'rounds' / f'round-{number + 1}.jsonl'

	def _past(self, number: int) -> list[dict]:
		"""지난 past_rounds 바퀴 파일에서 그 바퀴에 새로 만든 줄이에요 (첫 줄 요약은 빼요).

		spin 파일에는 지난 바퀴 쌍도 같이 들어 있어서, round 가 그 파일 바퀴인 줄만 골라요.
		"""
		rows: list[dict] = []
		for back in range(max(0, number - self.config.past_rounds), number):
			file = self._file(back)
			if file.exists():
				lines = file.read_text('utf-8').splitlines()[1:]
				rows += [
					row
					for row in (json.loads(line) for line in lines if line)
					if row.get('round', back) == back
				]
		return rows

	def _round_answers(self, number: int) -> list[dict]:
		"""학습 문제를 골라 풀고 맞은 답을 남겨요. 첫 줄은 {"solved": 정답 비율} 이에요."""
		order = np.random.default_rng((self.seed, number)).permutation(len(self.problems))
		picks = [int(index) for index in order[: self.config.round_problems]]
		seed = self.seed * 1_000_003 + number
		torch.manual_seed(seed)
		answers = self._write(picks, self.config.group, sample=True, seed=seed)
		rows, right = [], 0
		for index, group in zip(picks, answers, strict=True):
			kept, solved = self._good(index, group)
			right += solved
			rows += [{'problem': index, 'ids': ids, 'text': self._text(ids)} for ids in kept]
		return [{'solved': round(right / max(1, len(picks) * self.config.group), 4)}, *rows]

	def _good(self, index: int, answers: list[list[int]]) -> tuple[list[list[int]], int]:
		"""한 문제의 답 중 남길 것과 맞은 수예요 (맞고 · 끝까지 쓴 다른 답, per_problem 개까지)."""
		stops = _stop_ids(self.model, self.tokenizer)
		gold = self.problems[index].answer
		right = [answer for answer in answers if correct(self._text(answer), gold)]
		kept: list[list[int]] = []
		for answer in right:
			finished = bool(answer) and answer[-1] in stops
			if finished and answer not in kept and len(kept) < self.config.per_problem:
				kept.append(answer)
		return kept, len(right)

	def _reset(self) -> None:
		"""어댑터를 학습 전 값으로 되돌리고 옵티마이저를 새로 만들어요."""
		with torch.no_grad():
			for name, weight in self.model.named_parameters():
				if name in self.reference:
					weight.copy_(self.reference[name])
		self.optimizer = make_optimizer(self.model, self.config, self.device)

	def extras(self) -> dict[str, float]:
		"""바퀴 · 남긴 답 수 · 이번 바퀴에 정답 비율이에요 (reward 도 같은 값, 차트용)."""
		solved = round(self.round_solved, 3)
		return {'round': self.round + 1, 'kept': len(self.kept), 'solved': solved, 'reward': solved}
