"""대화 데이터 형식을 알아보고 학습 모양({"messages": [...]})으로 바꿔요. torch 를 부르지 않아요.

ChatML(messages) · Alpaca(instruction · input · output) · ShareGPT(conversations · from · value)
와, 이름이 다른 열은 질문 · 답 열을 골라서(columns) 읽어요.
파일은 jsonl(줄마다 하나) · json(목록 하나) · csv(머리줄이 열 이름)예요.
DPO 선호 쌍 파일도 여기서 읽어요.
"""

import csv
import json
import random
from pathlib import Path
from typing import Any, Final, Literal, TypeVar

Format = Literal['chatml', 'alpaca', 'sharegpt', 'columns']

FORMATS: Final[tuple[Format, ...]] = ('chatml', 'alpaca', 'sharegpt', 'columns')
"""읽을 수 있는 형식."""

SHAREGPT_ROLES: Final = {
	'system': 'system',
	'human': 'user',
	'user': 'user',
	'gpt': 'assistant',
	'assistant': 'assistant',
}
"""ShareGPT 의 from → 역할."""

Chat = list[dict[str, Any]]
"""말 목록: role · content 는 글, image 는 경로나 경로 목록이에요."""

Item = TypeVar('Item')
"""split 이 나누는 것 (대화 · GRPO 문제)."""

Columns = dict[str, str]
"""columns 형식의 열 고르기: question · answer (필수) · system · image (선택) → 열 이름.

image 열(데이터 폴더 기준 이미지 경로 · 목록)을 고르면 user 줄에 "image" 로 붙여요 (VLM 학습용).
"""


def read_records(path: Path) -> list[dict]:
	"""jsonl · json · csv 파일의 줄(객체)들이에요.

	Raises:
		ValueError: JSON 이 아니거나 객체 목록이 아닐 때.
	"""
	text = path.read_text(encoding='utf-8-sig')
	if path.suffix == '.csv':
		return list(csv.DictReader(text.splitlines()))
	if path.suffix == '.json':
		records = json.loads(text)
	else:
		records = [json.loads(line) for line in text.splitlines() if line.strip()]
	if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
		raise ValueError(f'{path.name}: 객체 목록이 아니에요')
	return records


def detect(record: dict) -> Format | None:
	"""줄 하나의 형식이에요. 모르는 모양이면 None 이에요."""
	if isinstance(record.get('messages'), list):
		return 'chatml'
	if isinstance(record.get('conversations'), list):
		return 'sharegpt'
	if 'instruction' in record and 'output' in record:
		return 'alpaca'
	return None


def _alpaca(record: dict) -> Chat:
	"""Alpaca 한 줄을 대화로 바꿔요. input 이 있으면 지시 아래 빈 줄 뒤에 붙여요."""
	question = '\n\n'.join(
		str(part) for part in (record['instruction'], record.get('input')) if part
	)
	chat = [
		{'role': 'user', 'content': question},
		{'role': 'assistant', 'content': str(record['output'])},
	]
	if record.get('system'):
		chat.insert(0, {'role': 'system', 'content': str(record['system'])})
	return chat


def _sharegpt(record: dict) -> Chat:
	"""ShareGPT 한 줄을 대화로 바꿔요. 모르는 from 은 빼요."""
	return [
		{'role': SHAREGPT_ROLES[str(turn.get('from'))], 'content': str(turn.get('value', ''))}
		for turn in record['conversations']
		if str(turn.get('from')) in SHAREGPT_ROLES
	]


Image = str | list[str]
"""말 하나에 붙은 이미지: 경로 하나나 경로 목록 (여러 장이면 그 순서대로 말 앞에 놓여요)."""


def image_value(value: object) -> Image | None:
	"""이미지 열 값이에요: 경로, 목록 열이면 빈 칸을 뺀 경로 목록 (한 장이면 경로). 없으면 None."""
	if isinstance(value, list):
		paths = [item for item in value if isinstance(item, str) and item]
		return paths[0] if len(paths) == 1 else paths or None
	return value if isinstance(value, str) and value else None


def image_paths(value: object) -> list[str]:
	"""말의 image 값(경로 · 경로 목록)을 경로 목록으로 펴요."""
	image = image_value(value)
	return [image] if isinstance(image, str) else image or []


def _columns(record: dict, columns: Columns) -> Chat:
	"""고른 열로 한 줄을 대화로 바꿔요. system 열이 비면 안 넣어요."""
	chat: Chat = [
		{'role': 'user', 'content': str(record[columns['question']])},
		{'role': 'assistant', 'content': str(record[columns['answer']])},
	]
	if columns.get('image') and (image := image_value(record.get(columns['image']))):
		chat[0]['image'] = image
	if columns.get('system') and record.get(columns['system']):
		chat.insert(0, {'role': 'system', 'content': str(record[columns['system']])})
	return chat


def _message(message: dict) -> dict[str, Any]:
	"""ChatML 줄 하나예요. 이미지 경로(image, 여러 장이면 목록)가 있으면 남겨요."""
	kept: dict[str, Any] = {'role': str(message['role']), 'content': str(message['content'])}
	if image := image_value(message.get('image')):
		kept['image'] = image
	return kept


def to_chat(record: dict, form: Format, columns: Columns | None = None) -> Chat | None:
	"""줄 하나를 학습 대화로 바꿔요. 답으로 끝나지 않거나 빈 답이면 None 이에요 (학습에서 빼요)."""
	try:
		if form == 'columns':
			chat = _columns(record, columns or {})
		elif form == 'alpaca':
			chat = _alpaca(record)
		elif form == 'sharegpt':
			chat = _sharegpt(record)
		else:
			chat = [_message(m) for m in record['messages']]
	except (KeyError, TypeError):
		return None
	if not chat or chat[-1]['role'] != 'assistant' or not chat[-1]['content'].strip():
		return None
	return chat


def convert(
	records: list[dict], form: Format, columns: Columns | None = None
) -> tuple[list[Chat], int]:
	"""줄들을 학습 대화로 바꿔요.

	Args:
		records: 파일의 줄들.
		form: 형식.
		columns: columns 형식일 때 고른 열.

	Returns:
		(대화들, 뺀 줄 수).

	Raises:
		ValueError: columns 형식인데 질문 · 답 열을 안 골랐을 때.
	"""
	if form == 'columns' and not (columns and columns.get('question') and columns.get('answer')):
		raise ValueError('질문 열 · 답 열을 골라요')
	chats = [chat for record in records if (chat := to_chat(record, form, columns))]
	return chats, len(records) - len(chats)


def split(chats: list[Item], share: float, seed: int = 0) -> tuple[list[Item], list[Item]]:
	"""평가용을 떼어 둬요. 시드가 같으면 늘 같은 대화(문제)가 평가로 가요.

	Args:
		chats: 대화들.
		share: 평가로 뗄 비율 (0 이면 안 떼요).
		seed: 섞기 시드.

	Returns:
		(학습, 평가). 평가는 share > 0 이면 적어도 1개예요.
	"""
	order = list(range(len(chats)))
	random.Random(seed).shuffle(order)
	count = max(1, round(len(chats) * share)) if share > 0 and len(chats) > 1 else 0
	held = set(order[:count])
	train = [chat for i, chat in enumerate(chats) if i not in held]
	return train, [chat for i, chat in enumerate(chats) if i in held]


def write_chats(path: Path, chats: list[Chat]) -> None:
	"""대화들을 학습 jsonl 로 써요."""
	lines = [json.dumps({'messages': chat}, ensure_ascii=False) for chat in chats]
	path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _answer(value: object) -> str:
	"""답 칸을 글로 읽어요. TRL 대화 모양([{"role": "assistant", ...}])과 글 둘 다 받아요."""
	if isinstance(value, list) and value and isinstance(value[-1], dict):
		return str(value[-1].get('content', ''))
	return str(value or '')


def read_pairs(path: Path) -> list[tuple[Chat, str, str]]:
	"""선호 쌍 jsonl 을 읽어요.

	Args:
		path: 줄마다 {"prompt": [...], "chosen": ..., "rejected": ...} 인 파일.

	Returns:
		(질문까지의 대화, 고른 답, 안 고른 답) 목록.

	Raises:
		ValueError: 질문이 user 로 끝나지 않거나, 답이 비었거나 둘이 같을 때.
	"""
	pairs = []
	for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
		if not line.strip():
			continue
		row = json.loads(line)
		prompt = row.get('prompt') or [{}]
		chosen, rejected = _answer(row.get('chosen')), _answer(row.get('rejected'))
		if prompt[-1].get('role') != 'user' or not chosen.strip() or chosen == rejected:
			raise ValueError(
				f'{path.name} {number}번째 줄: prompt 는 user 로 끝나고, '
				f'chosen · rejected 는 서로 다른 답이어야 해요'
			)
		pairs.append((prompt, chosen, rejected))
	return pairs
