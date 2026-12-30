"""대화 데이터를 학습 전에 살펴봐요: 형식 · 개수 · 토큰 길이 · 잘리는 대화 · 모델이 실제로 보는 글.

토크나이저만 불러요 (모델 가중치는 안 받아요).
이미지 대화는 Qwen VL 베이스면 이미지 토큰까지 길이에 넣어요.
"""

import base64
import io
from pathlib import Path
from typing import Final

from PIL import Image
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from heimdall.core.config import data_path
from heimdall.lm.formats import FORMATS, Columns, Format, convert, detect, image_paths, read_records
from heimdall.lm.sft import render
from heimdall.lm.vlm import IMAGE_PAD, Vision

LIMIT: Final = 5000
"""길이를 잴 최대 대화 수 (앞에서부터)."""


PREVIEW: Final = 256
"""첫 이미지 미리보기의 긴 변 (화소)."""


def _images_of(chat: list[dict]) -> list[str]:
	"""대화에 딸린 이미지 경로들이에요 (데이터 폴더 기준, 말 순서대로)."""
	return [path for message in chat for path in image_paths(message.get('image'))]


def _preview(file: Path) -> str:
	"""이미지를 작게 줄인 data URL 이에요 (화면이 따로 파일을 부르지 않게)."""
	image = Image.open(file).convert('RGB')
	image.thumbnail((PREVIEW, PREVIEW))
	buffer = io.BytesIO()
	image.save(buffer, 'JPEG', quality=80)
	return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


def _images(base: str, tokenizer: PreTrainedTokenizerBase, chats: list[list[dict]]) -> dict:
	"""이미지 대화를 살펴봐요: 이미지 수 · 없는 파일 · 토큰 수(Qwen VL 만) · 첫 이미지.

	Returns:
		이미지가 딸린 대화가 없으면 빈 dict.
	"""
	per_chat = [_images_of(chat) for chat in chats]
	files = [name for names in per_chat for name in names]
	found = {name for name in files if data_path(name).is_file()}
	if not files:
		return {}
	vision = Vision(base, tokenizer) if IMAGE_PAD in tokenizer.get_vocab() else None
	tokens = None
	if vision is not None:
		count = {name: vision.tokens(data_path(name)) for name in found}
		tokens = [sum(count.get(name, 0) for name in names) for names in per_chat]
	return {
		'images': len(files),
		'missing': sum(name not in found for name in files),
		'image_tokens': tokens,
		'preview': next((_preview(data_path(name)) for name in files if name in found), None),
	}


def check(
	path: Path, base: str, context: int, form: Format | None = None, columns: Columns | None = None
) -> dict[str, object]:
	"""파일 하나를 살펴봐요.

	Args:
		path: 대화 파일 (jsonl · json).
		base: 대화 틀 · 토크나이저를 빌릴 모델 (Hugging Face 이름 · 폴더).
		context: 대화 하나의 최대 토큰 수. 넘으면 학습 때 잘려요.
		form: 형식. 비면 첫 줄로 알아봐요.
		columns: columns 형식일 때 고른 열.

	Returns:
		형식 · 알아본 형식 · 첫 줄의 열 이름 · 대화 수 · 뺀 줄 수 · 길이들 · 잘리는 수 · 첫 대화 ·
		모델이 보는 첫 대화 글. 이미지 대화면 이미지 수 · 없는 파일 수 · 이미지 토큰 수 ·
		첫 이미지 미리보기도.

	Raises:
		ValueError: columns 형식인데 질문 · 답 열을 안 골랐을 때.
	"""
	records = read_records(path)
	detected = detect(records[0]) if records else None
	chosen = form or detected
	keys = list(records[0]) if records else []
	if chosen not in FORMATS:
		# 형식을 몰라도 열 이름을 돌려줘서 화면이 질문 · 답 열을 고르게 해요
		empty = {'lengths': [], 'truncated': 0, 'example': [], 'template': ''}
		return {
			'format': None,
			'detected': None,
			'keys': keys,
			'count': 0,
			'skipped': len(records),
		} | empty
	chats, skipped = convert(records, chosen, columns)
	tokenizer = AutoTokenizer.from_pretrained(base)
	lengths = [
		len(tokenizer(render(tokenizer, chat, prompt=False), add_special_tokens=False)['input_ids'])
		for chat in chats[:LIMIT]
	]
	pictures = _images(base, tokenizer, chats[:LIMIT])
	if pictures.get('image_tokens'):
		lengths = [
			length + extra for length, extra in zip(lengths, pictures['image_tokens'], strict=True)
		]
	return pictures | {
		'format': chosen,
		'detected': detected,
		'keys': keys,
		'count': len(chats),
		'skipped': skipped,
		'lengths': lengths,
		'truncated': sum(length > context for length in lengths),
		'example': chats[0] if chats else [],
		'template': render(tokenizer, chats[0], prompt=False) if chats else '',
	}
