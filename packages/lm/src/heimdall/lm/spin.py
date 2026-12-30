"""자기 대국 (SPIN) · 자기 보상 (Self-Rewarding) 학습이에요. 바퀴마다 스스로 쌍을 만들어 DPO 해요.

SPIN (Chen 외 2024, "Self-Play Fine-Tuning"): 사람이 쓴 대화 데이터(SFT 와 같은 파일)만으로,
따로 고른 선호 쌍 없이 DPO 를 되풀이해요. 한 바퀴(round)는 두 걸음이에요.

1. 답 쓰기: 지금 모델이 학습 대화 round_problems 개의 질문에 greedy 로 답을 하나씩 써요. 사람 답과
   글이 똑같은 답은 배울 것이 없어서 빼요 (그 비율이 same, 1 에 가까우면 다 따라온 거예요).
2. 배우기: 사람 답을 고른 답, 모델 답을 안 고른 답으로 round_steps 스텝 DPO 해요. 기준 모델은
   이번 바퀴를 시작한 모델이에요. 그래서 바퀴마다 "지난 나" 와 사람 답을 가르는 법을 배워요.
   past_rounds 바퀴 전까지 만든 쌍도 같이 써요 (논문은 1, 기준 확률은 이번 바퀴 시작 모델로
   다시 재요).

Self-Rewarding (Yuan 외 2024, "Self-Rewarding Language Models"): 사람 답 없이, 모델이 질문마다 답을
group 개 써 보고 같은 모델이 심사위원이 되어 1 ~ 5점을 매겨요
("점수: " 다음 토큰 확률의 기댓값). 가장 높은 답을 고른 답, 가장 낮은
답을 안 고른 답으로 DPO 해요. 점수 차가 judge_gap 보다 작은 질문은 빼요 (그 비율이 skipped).
new_questions 면 바퀴마다 모델이 학습 질문을 본떠 새 질문도 만들어요 (논문의 지시 만들기).

rest 와 달리 어댑터를 되돌리지 않고 이어서 배워요 (바퀴마다 나아진 모델이 다음 상대 · 심사위원).
옵티마이저 · 학습률은 바퀴마다 새로 시작해요. 쌍과 기준 확률은 run 폴더 rounds/round-<n>.jsonl 에
써서(첫 줄은 그 바퀴 요약), 바퀴 중간에서 이어서 학습하면 다시 쓰지 않고 읽어요. 평가는 평가 대화의
사람 답 손실이에요 (SFT 와 같아요).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import logsigmoid
from transformers import PreTrainedTokenizerBase

from heimdall.core.config import data_path
from heimdall.core.device import Device
from heimdall.lm.config import SftConfig
from heimdall.lm.dpo import Pair, answer_logps, margins
from heimdall.lm.grpo import Images, _stop_ids, _writer, encode_prompt
from heimdall.lm.rest import RestRun
from heimdall.lm.sft import (
	EVAL_LIMIT,
	IGNORE,
	Example,
	SftRun,
	collate,
	encode,
	make_optimizer,
	prepare,
	read_chats,
)
from heimdall.lm.vlm import Picture, Vision, pictured

JUDGE: Final = (
	'아래 질문에 대한 답을 1 ~ 5점으로 매겨요. '
	'정확한지, 질문에 맞게 답했는지, 도움이 되는지 봐요.\n\n'
	'질문:\n{question}\n\n답:\n{answer}'
)
"""Self-Rewarding 심사 질문이에요 (논문의 덧셈식 5점 기준을 짧게 줄였어요)."""

VERDICT: Final = '점수: '
"""심사 답 앞에 미리 써 두는 글이에요. 바로 다음 토큰이 점수예요."""

MAKE: Final = (
	'아래는 사용자가 한 질문 예시예요. 비슷한 주제와 말투로 새로운 질문을 하나만 써요. '
	'질문만 쓰고 답은 쓰지 않아요.\n\n{examples}'
)
"""Self-Rewarding 새 질문 만들기 지시예요 (논문의 8-shot 지시 만들기를 SHOTS 개로 줄였어요)."""

SHOTS: Final = 4
"""새 질문을 만들 때 보여 주는 학습 질문 수."""

SHOT_CHARS: Final = 300
"""예시 질문을 이 글자 수까지만 보여 줘요 (긴 질문이 컨텍스트를 다 먹지 않게)."""


@dataclass
class SpinRun(RestRun):
	"""spin 한 번에 필요한 것. rest 의 바퀴 · 답 쓰기에 사람 답 · 이번 바퀴 쌍을 더해요.

	train 은 대화마다 질문 토큰이에요 (GRPO 문제처럼 답을 써요).

	Attributes:
		answers: 학습 대화마다 사람 답까지의 예시 (train 과 같은 순서, 손실은 마지막 답 자리만).
		questions: 학습 대화마다 마지막 질문 글 (Self-Rewarding 심사용).
		pairs: 이번 바퀴 쌍 (고른 답, 안 고른 답). kept 는 그중 고른 답이에요.
		ref: 이번 바퀴 쌍의 기준(바퀴 시작) 모델 로그 확률 (쌍 수, 2).
		head: 이번 바퀴 요약 (spin 은 same, self_reward 는 skipped · score).
		gaps: 지난 진행 줄 이후 쌍마다 보상 차이.
		eval_images: 평가 대화마다 이미지 (vision 일 때, eval 과 같은 순서).
	"""

	answers: list[Example] = field(default_factory=list)
	questions: list[str] = field(default_factory=list)
	pairs: list[Pair] = field(default_factory=list)
	ref: Tensor = field(default_factory=lambda: torch.zeros(0, 2))
	head: dict[str, float] = field(default_factory=dict)
	gaps: list[Tensor] = field(default_factory=list)
	eval_images: list[Images] = field(default_factory=list)

	def _logps(self, pairs: list[Pair]) -> Tensor:
		"""쌍 묶음의 [고른 답들, 안 고른 답들] 로그 확률 합이에요."""
		rows = [pair.chosen for pair in pairs] + [pair.rejected for pair in pairs]
		if self.vision is None:
			batch = collate(rows, self.pad, self.device)
		else:
			# 고른 답들 다음 안 고른 답들이라, 이미지도 같은 순서로 두 번이에요
			images = [image for pair in pairs for image in pair.images] * 2
			batch = self.vision.batch(rows, images, self.device)
		with torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'):
			return answer_logps(self.model, batch)

	def _loss(self, picks: list[int]) -> Tensor:
		"""쌍 묶음의 DPO 손실이에요 (기준 = 바퀴 시작 모델)."""
		logps = self._logps([self.pairs[index] for index in picks])
		gap = margins(logps, self.ref[picks].to(self.device), self.config.beta)
		self.gaps.append(gap.detach())
		return -logsigmoid(gap).mean()

	def _begin(self, number: int, fresh: bool) -> None:
		"""바퀴를 시작해요: 지금 모델로 쌍을 만들고 기준 확률을 재요 (파일이 있으면 읽어요).

		Args:
			number: 바퀴 번호 (0 부터).
			fresh: 바퀴 첫 스텝인지. 첫 스텝이면 옵티마이저를 새로 만들어요.
		"""
		self.round = number
		file = self._file(number)
		if fresh or not file.exists():
			head, rows = self._round_rows(number)
			rows += self._previous(number)
			self._measure(rows)
			lines = [head, *rows]
			file.parent.mkdir(parents=True, exist_ok=True)
			file.write_text(
				'\n'.join(json.dumps(row, ensure_ascii=False) for row in lines) + '\n', 'utf-8'
			)
		else:
			lines = [json.loads(line) for line in file.read_text('utf-8').splitlines() if line]
		if fresh:
			self.optimizer = make_optimizer(self.model, self.config, self.device)
		self.head, rows = lines[0], lines[1:]
		self.pairs = [self._pair(row) for row in rows]
		self.kept = [pair.chosen for pair in self.pairs]
		self.ref = torch.tensor([row['ref'] for row in rows], dtype=torch.float32).reshape(-1, 2)
		summary = ' · '.join(f'{name} {value:.3f}' for name, value in self.head.items())
		print(
			f'바퀴 {number + 1}/{self.config.rounds}: {summary} · 쌍 {len(self.pairs)}개',
			flush=True,
		)

	def _pair(self, row: dict) -> Pair:
		"""쌍 파일 한 줄의 (고른 답, 안 고른 답)이에요. 고른 답이 없으면 사람 답이에요."""
		prompt = row['prompt'] if 'prompt' in row else self.train[row['problem']].ids

		def answer(ids: list[int]) -> Example:
			return Example(prompt + ids, [IGNORE] * len(prompt) + ids)

		chosen = answer(row['chosen']) if 'chosen' in row else self.answers[row['problem']]
		images = self.images[row['problem']] if self.images and row['problem'] >= 0 else ()
		return Pair(chosen, answer(row['ids']), images)

	def _round_rows(self, number: int) -> tuple[dict[str, float], list[dict]]:
		"""고른 대화에 greedy 로 답을 쓰고, 사람 답과 다른 것만 쌍으로 남겨요 (요약은 same)."""
		picks = self._picks(number)
		written = self._write(picks, 1, sample=False, seed=self.seed * 1_000_003 + number)
		rows = []
		for index, (answer,) in zip(picks, written, strict=True):
			human = [token for token in self.answers[index].labels if token != IGNORE]
			if self._text(answer).strip() != self._text(human).strip():
				rows.append(
					{'problem': index, 'ids': answer, 'text': self._text(answer), 'round': number}
				)
		return {'same': round(1 - len(rows) / max(1, len(picks)), 4)}, rows

	def _picks(self, number: int) -> list[int]:
		"""이번 바퀴에 답을 써 볼 대화 번호예요 ((시드, 바퀴) 로 섞어 round_problems 개)."""
		order = np.random.default_rng((self.seed, number)).permutation(len(self.train))
		return [int(index) for index in order[: self.config.round_problems]]

	def _previous(self, number: int) -> list[dict]:
		"""지난 past_rounds 바퀴에 새로 만든 쌍이에요 (기준 확률은 다시 재요)."""
		return [
			{name: value for name, value in row.items() if name != 'ref'}
			for row in self._past(number)
		]

	def _measure(self, rows: list[dict]) -> None:
		"""쌍마다 지금(바퀴 시작) 모델의 [고른 답, 안 고른 답] 로그 확률을 ref 에 적어요."""
		pairs = [self._pair(row) for row in rows]
		size = self.config.batch_size
		self.model.eval()
		with torch.no_grad():
			for start in range(0, len(rows), size):
				chosen, rejected = self._logps(pairs[start : start + size]).chunk(2)
				for offset, ref in enumerate(zip(chosen.tolist(), rejected.tolist(), strict=True)):
					rows[start + offset]['ref'] = list(ref)
		self.model.train()

	def extras(self) -> dict[str, float]:
		"""바퀴 · 바퀴 요약 · 고른 답 쪽이 이긴 비율(accuracy) · 보상 차이(margin)예요."""
		found = {'round': self.round + 1} | {k: round(v, 3) for k, v in self.head.items()}
		if self.gaps:
			gaps = torch.cat(self.gaps)
			self.gaps.clear()
			found |= {
				'accuracy': round((gaps > 0).float().mean().item(), 3),
				'margin': round(gaps.mean().item(), 4),
			}
		return found

	def evaluate(self) -> dict[str, float | None]:
		"""평가 대화의 사람 답 손실이에요 (SFT 와 같아요, 이미지 대화는 하나씩)."""
		if self.vision is None:
			return SftRun.evaluate(self)
		if not self.eval:
			return {'val_loss': None}
		total, count = 0.0, 0
		with (
			torch.no_grad(),
			torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'),
		):
			for example, images in zip(self.eval[:EVAL_LIMIT], self.eval_images, strict=False):
				batch = self.vision.batch([example], list(images), self.device)
				tokens = int((batch['labels'][:, 1:] != IGNORE).sum())
				total += self.model(**batch).loss.item() * tokens
				count += tokens
		return {'val_loss': round(total / max(count, 1), 4)}


@dataclass
class SelfRewardRun(SpinRun):
	"""self_reward 한 번에 필요한 것. 쌍을 사람 답 대신 스스로 매긴 점수로 골라요."""

	def _round_rows(self, number: int) -> tuple[dict[str, float], list[dict]]:
		"""질문마다 답을 group 개 써서 스스로 매기고, 가장 높은 답 · 낮은 답을 쌍으로 남겨요.

		질문은 고른 학습 대화의 질문에, new_questions 가 있으면 모델이 새로 만든 질문을 더해요
		(그 줄은 problem -1 에 질문 토큰 prompt 를 같이 적어요). 같은 답은 한 번만 매겨요. 요약은
		skipped (쌍을 못 만든 비율) · score (점수 평균) · made (새로 만든 질문 수).
		"""
		picks = self._picks(number)
		seed = self.seed * 1_000_003 + number
		torch.manual_seed(seed)
		made = self._new_questions(number, seed)
		asks = [self._ask(text) for text in made]
		prompts = [self.train[index].ids for index in picks] + asks
		questions = [self.questions[index] for index in picks] + made
		images = [self.images[index] if self.images else () for index in picks] + [()] * len(made)
		group = self.config.group
		written = self._write(picks, group, sample=True, seed=seed)
		written += self._write_ids(asks, group, sample=True, seed=seed) if asks else []
		groups = [[a for i, a in enumerate(group) if a and a not in group[:i]] for group in written]
		scores = self._scores(questions, groups, images)
		rows = []
		for slot, (group, found) in enumerate(zip(groups, scores, strict=True)):
			if row := self._best_worst(group, found):
				own = slot < len(picks)
				place = (
					{'problem': picks[slot]}
					if own
					else {'problem': -1, 'prompt': prompts[slot], 'question': questions[slot]}
				)
				rows.append(place | row | {'round': number})
		every = [score for found in scores for score in found]
		head = {
			'skipped': round(1 - len(rows) / max(1, len(prompts)), 4),
			'score': round(sum(every) / max(1, len(every)), 3),
		}
		return head | ({'made': len(made)} if self.config.new_questions else {}), rows

	def _ask(self, text: str) -> list[int]:
		"""새로 만든 질문 하나를 대화 틀을 입힌 질문 토큰으로 바꿔요."""
		return encode_prompt(self.tokenizer, [{'role': 'user', 'content': text}])

	def _new_questions(self, number: int, seed: int) -> list[str]:
		"""학습 질문 SHOTS 개를 예시로 보여 주고 모델이 새 질문을 new_questions 번 써요.

		끝 토큰까지 쓰고, 비어 있지 않고, 학습 질문 · 앞서 만든 질문과 다른 것만 남겨요.
		"""
		if not self.config.new_questions:
			return []
		rng = np.random.default_rng((self.seed, number, 1))
		size = min(SHOTS, len(self.questions))
		asks = []
		for _ in range(self.config.new_questions):
			shots = rng.choice(len(self.questions), size=size, replace=False)
			examples = '\n\n'.join(
				f'예시 {n + 1}:\n{self.questions[index][:SHOT_CHARS]}'
				for n, index in enumerate(shots)
			)
			asks.append(self._ask(MAKE.format(examples=examples)))
		stops = _stop_ids(self.model, self.tokenizer)
		made: list[str] = []
		for (answer,) in self._write_ids(asks, 1, sample=True, seed=seed + 1):
			text = self._text(answer).strip()
			fresh = text and text not in made and text not in self.questions
			if answer and answer[-1] in stops and fresh:
				made.append(text)
		return made

	def _best_worst(self, group: list[list[int]], found: list[float]) -> dict | None:
		"""끝까지 쓴 답 중 가장 높은 답 · 모든 답 중 가장 낮은 답 쌍이에요. 못 만들면 None.

		고른 답은 끝 토큰까지 쓴 답 중에서만 골라요 (잘린 답을 따라 하지 않게, 안 고른 답은 잘려도
		돼요). 점수 차가 judge_gap 보다 작으면 심사가 못 가른 거라 빼요.
		"""
		rated = list(zip(found, group, strict=True))
		stops = _stop_ids(self.model, self.tokenizer)
		finished = [pair for pair in rated if pair[1][-1] in stops]
		if len(rated) < 2 or not finished:
			return None
		best = max(finished, key=lambda pair: pair[0])
		worst = min(rated, key=lambda pair: pair[0])
		if best[0] - worst[0] < self.config.judge_gap or best is worst:
			return None
		return {
			'chosen': best[1],
			'ids': worst[1],
			'text': self._text(worst[1]),
			'scores': [round(best[0], 3), round(worst[0], 3)],
		}

	def _scores(
		self, questions: list[str], groups: list[list[list[int]]], images: list[Images]
	) -> list[list[float]]:
		"""답마다 지금 모델이 심사위원으로 매긴 점수예요 (1 ~ 5, 이미지 질문은 이미지를 같이 봐요).

		답을 생성하지 않고, "점수: " 다음 토큰이 1 ~ 5 일 확률로 기댓값을 내요. greedy 로 숫자를
		쓰게 하면 작은 모델은 거의 모든 답에 같은 점수를 줘서 (Qwen3-1.7B 는 32문제 중 91% 가 동점)
		쌍이 안 남아요.
		"""
		pairs = [
			(self._judge_ids(question, answer, shown), shown)
			for question, group, shown in zip(questions, groups, images, strict=True)
			for answer in group
		]
		found = iter(self._expected([ids for ids, _ in pairs], [shown for _, shown in pairs]))
		return [[next(found) for _ in group] for group in groups]

	def _judge_ids(self, question: str, answer: list[int], images: Images) -> list[int]:
		"""질문과 답을 심사 질문으로 감싸고 "점수: " 까지 붙인 토큰이에요 (이미지 자리도)."""
		text = JUDGE.format(question=question, answer=self._text(answer))
		verdict = list(self.tokenizer.encode(VERDICT, add_special_tokens=False))
		if self.vision is None or not images:
			return encode_prompt(self.tokenizer, [{'role': 'user', 'content': text}]) + verdict
		chat = [{'role': 'user', 'content': text, 'image': str(images[0])}]
		messages, _ = pictured(chat, str)
		grids = self.vision.pixels(images[:1])['image_grid_thw']
		return self.vision.ids(self.vision.text(messages, grids, prompt=True)) + verdict

	def _digits(self) -> list[int]:
		"""1 ~ 5 숫자 토큰 번호예요."""
		return [self.tokenizer.encode(str(n), add_special_tokens=False)[-1] for n in range(1, 6)]

	def _expected(self, prompts: list[list[int]], images: list[Images]) -> list[float]:
		"""질문마다 다음 토큰이 1 ~ 5 일 확률(그 다섯 중에서)로 낸 점수 기댓값이에요.

		vllm 이면 서버에서 다음 토큰 로그 확률 상위 20개를 받아 같은 식으로 내요. 이미지 질문은
		이미지 크기가 달라 하나씩 재요.
		"""
		digits = self._digits()
		if self.vision is not None:
			return [
				self._seen(ids, shown, digits) for ids, shown in zip(prompts, images, strict=True)
			]
		if self.writer is not None:
			tops = self._sync().next_logprobs(prompts)
			return [
				expected(torch.tensor([top.get(d, -torch.inf) for d in digits])) for top in tops
			]
		scores: list[float] = []
		self.model.eval()
		with torch.no_grad():
			for chunk in self._chunks(prompts, 1, 1):
				# 왼쪽을 채워 마지막 자리가 늘 진짜 토큰이에요. 그래야 마지막 자리 logits 만 꺼내요
				width = max(len(ids) for ids in chunk)
				ids = torch.tensor([[self.pad] * (width - len(row)) + row for row in chunk])
				mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in chunk])
				with torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'):
					logits = self.model(
						input_ids=ids.to(self.device),
						attention_mask=mask.to(self.device),
						position_ids=(mask.cumsum(-1) - 1).clamp(min=0).to(self.device),
						logits_to_keep=1,
					).logits[:, -1, digits]
				scores += [expected(row) for row in logits.float().cpu()]
		self.model.train()
		return scores

	def _seen(self, ids: list[int], images: Images, digits: list[int]) -> float:
		"""이미지 심사 질문 하나의 점수 기댓값이에요 (첫 이미지만 같이 봐요)."""
		assert self.vision is not None
		self.model.eval()
		with torch.no_grad():
			batch = self.vision.batch([Example(ids, ids)], list(images[:1]), self.device)
			batch.pop('labels')
			with torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'):
				logits = self.model(**batch, logits_to_keep=1).logits[0, -1, digits]
		self.model.train()
		return expected(logits.float().cpu())


def expected(logits: Tensor) -> float:
	"""1 ~ 5 다섯 숫자의 logits(로그 확률)로 낸 점수 기댓값이에요. 다 없으면(-inf) 3 이에요."""
	if torch.isinf(logits).all():
		return 3.0
	return float(logits.softmax(-1) @ torch.arange(1, 6, dtype=torch.float32))


class Chats(NamedTuple):
	"""읽은 대화 파일이에요 (같은 순서)."""

	prompts: list[Example]
	answers: list[Example]
	questions: list[str]
	images: list[Images]
	dropped: int


def _encode(
	tokenizer: PreTrainedTokenizerBase, vision: Vision | None, chat: list[dict], context: int
) -> tuple[list[int], Example | None, Images]:
	"""대화 하나의 질문 토큰 · 사람 답 예시 · 이미지예요. vision 이면 이미지 자리를 늘려요."""
	if vision is None:
		return encode_prompt(tokenizer, chat[:-1]), encode(tokenizer, chat, context, last=True), ()
	messages, images = pictured(chat, data_path)
	if not images:
		return [], None, ()
	grids = vision.pixels(images)['image_grid_thw']
	prompt = vision.ids(vision.text(messages[:-1], grids, prompt=True))
	return prompt, vision.encode(Picture(messages, images), context), tuple(images)


def _chats(
	tokenizer: PreTrainedTokenizerBase, vision: Vision | None, path: str | None, config: SftConfig
) -> Chats:
	"""대화 파일을 읽어 질문 · 사람 답 · 이미지로 바꿔요. 너무 길거나 이미지가 없으면 빼요."""
	found = Chats([], [], [], [], 0)
	if path is None:
		return found
	room = config.context - config.answer_tokens
	chats = read_chats(data_path(path))
	for chat in chats:
		prompt, human, images = _encode(tokenizer, vision, chat, config.context)
		if human and len(prompt) <= room:
			found.prompts.append(Example(prompt, []))
			found.answers.append(human)
			found.questions.append(str(chat[-2].get('content', '')) if len(chat) > 1 else '')
			found.images.append(images)
	return found._replace(dropped=len(chats) - len(found.prompts))


def build(
	config: SftConfig, folder: Path, seed: int, device: Device, tokenizer: PreTrainedTokenizerBase
) -> SpinRun:
	"""학습 대화 · 모델 · 옵티마이저를 준비해요 (vllm 이면 서버도).

	Args:
		config: objective 가 spin 이나 self_reward 인 설정.
		folder: run 폴더.
		seed: 랜덤 시드.
		device: 학습 장치.
		tokenizer: 베이스 모델 토크나이저.

	Returns:
		학습 묶음 (self_reward 면 SelfRewardRun).

	Raises:
		ValueError: 학습할 대화가 하나도 없을 때.
	"""
	vision = Vision(config.base, tokenizer, config.image_pixels) if config.vision else None
	train = _chats(tokenizer, vision, config.train, config)
	if not train.prompts:
		room = config.context - config.answer_tokens
		raise ValueError(
			f'{config.train} 에 학습할 대화가 없어요 (질문이 context − answer_tokens = {room} '
			'토큰보다 길거나, vision 인데 질문에 이미지가 없을 수도 있어요)'
		)
	evals = _chats(tokenizer, vision, config.eval, config)
	writer = _writer(config, folder, device)
	model = prepare(config, seed, device)
	kind = SelfRewardRun if config.objective == 'self_reward' else SpinRun
	return kind(
		config=config,
		folder=folder,
		seed=seed,
		device=device,
		model=model,
		tokenizer=tokenizer,
		optimizer=make_optimizer(model, config, device),
		train=train.prompts,
		eval=evals.answers,
		steps=0,
		dropped=train.dropped,
		answers=train.answers,
		questions=train.questions,
		images=train.images if vision else [],
		vision=vision,
		eval_images=evals.images,
		writer=writer,
	)
