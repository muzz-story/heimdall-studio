"""GRPO 문제 · 검증기: 문제 파일 읽기 · 모델 답 채점 (torch 없이, 스튜디오도 써요).

정답 비교는 답의 마지막 줄(또는 <answer> 태그 안)을 정답과 견줘요. 정답이 숫자면 그 줄의
마지막 숫자만 비교해서 "102개" · "답: 102" 도 맞아요. GSM8K 처럼 정답 칸이 풀이 + "#### 72" 면
#### 뒤만 써요.
"""

import json
import re
from pathlib import Path
from typing import Final, Literal, NamedTuple

Reward = Literal['answer', 'format']
"""answer = 정답이면 1점, format = <answer> 태그를 한 번 지키면 0.2점."""

FORMAT_POINTS: Final = 0.2

NUMBER: Final = re.compile(r'-?\d[\d,]*(?:\.\d+)?')
TAG: Final = re.compile(r'<answer>(.*?)</answer>', re.DOTALL)


class Problem(NamedTuple):
	"""문제 하나: 질문까지의 대화와 정답 칸."""

	prompt: list[dict[str, str]]
	answer: str


def read_problems(path: Path) -> list[Problem]:
	"""문제 jsonl 을 읽어요.

	Args:
		path: 줄마다 {"prompt": [... user 로 끝남] 또는 "question": "...", "answer": "..."} 인 파일.

	Returns:
		문제 목록.

	Raises:
		ValueError: 질문이 user 로 끝나지 않거나 정답이 비었을 때.
	"""
	problems = []
	for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
		if not line.strip():
			continue
		row = json.loads(line)
		question = row.get('question')
		prompt = [{'role': 'user', 'content': str(question)}] if question else row.get('prompt')
		answer = str(row.get('answer') or '').strip()
		if not prompt or prompt[-1].get('role') != 'user' or not answer:
			raise ValueError(
				f'{path.name} {number}번째 줄: prompt 는 user 로 끝나거나 question 이 있고, '
				f'answer 가 있어야 해요'
			)
		problems.append(Problem(prompt, answer))
	return problems


def final_answer(text: str) -> str:
	"""답에서 채점할 부분이에요: <answer> 태그 안, 없으면 마지막 빈 줄 아닌 줄."""
	tagged = TAG.findall(text)
	if tagged:
		return str(tagged[-1]).strip()
	lines = [line.strip() for line in text.splitlines() if line.strip()]
	return lines[-1] if lines else ''


def gold_answer(gold: str) -> str:
	"""정답 칸에서 비교할 부분이에요. GSM8K 모양("풀이 … #### 72")이면 #### 뒤만 써요."""
	return gold.rsplit('####', 1)[-1].strip()


def _number(text: str) -> float | None:
	"""글의 마지막 숫자예요 (쉼표는 빼요)."""
	found = NUMBER.findall(text)
	return float(found[-1].replace(',', '')) if found else None


def correct(answer: str, gold: str) -> bool:
	"""모델 답이 정답과 같은지예요.

	Args:
		answer: 모델이 쓴 답 전체.
		gold: 데이터의 정답 칸.

	Returns:
		정답이 숫자면 마지막 숫자가 같을 때, 아니면 공백 · 대소문자를 빼고 글이 같을 때 True.
	"""
	mine, expected = final_answer(answer), gold_answer(gold)
	if NUMBER.fullmatch(expected):
		value = _number(mine)
		return value is not None and abs(value - float(expected.replace(',', ''))) < 1e-6
	return ''.join(mine.split()).casefold() == ''.join(expected.split()).casefold()


def score(answer: str, gold: str, rewards: list[Reward]) -> float:
	"""고른 검증기 점수의 합이에요.

	Args:
		answer: 모델이 쓴 답 전체.
		gold: 데이터의 정답 칸.
		rewards: 쓸 검증기.

	Returns:
		answer 1점 + format 0.2점 중 맞은 것의 합.
	"""
	points = 0.0
	if 'answer' in rewards and correct(answer, gold):
		points += 1.0
	if 'format' in rewards and len(TAG.findall(answer)) == 1:
		points += FORMAT_POINTS
	return points
