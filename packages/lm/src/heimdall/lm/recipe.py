"""데이터 레시피: 가진 문서로 대화 데이터 초안을 만들어요 (사람이 검수한 것만 학습에 써요).

문서 → 나누기(글자 수) → 조각마다 질문 쓰기 → 조각만 보고 답 쓰기. 질문 · 답은 로컬 오픈 모델
(Qwen3 등, transformers)로만 써요. 상용 LLM 출력은 학습 데이터로 쓰지 않아요 (docs/lm-studio.md).
답마다 토큰 확률의 평균을 남겨서, 낮으면 화면이 "확인 필요" 로 보여요.

선호 쌍 레시피(pairs)는 대화 파일의 질문에 로컬 모델 둘이 각각 답해요. 사람이 고른 답이 chosen.
"""

import csv
import gc
import json
import random
import re
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Final
from xml.etree import ElementTree

import pypdf
import torch
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from heimdall.lm.evaluate import load_chat_model
from heimdall.lm.formats import Chat
from heimdall.lm.sft import read_chats, render

DOCS: Final = ('.txt', '.md', '.csv', '.pdf', '.docx')
"""읽을 수 있는 문서."""

WORD: Final = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
"""DOCX 본문 XML 의 이름공간."""

PROMPTS: Final = {
	'ko': (
		'다음 글을 읽고, 글 안에서 답을 찾을 수 있는 질문 {count}개를 한 줄에 하나씩 써 줘.'
		' 번호나 설명 없이 질문만 써.\n\n글:\n{chunk}',
		'다음 글만 보고 질문에 짧고 정확하게 답해 줘. 글에 없는 내용이면 "글에 없어요" 라고만 해.'
		'\n\n글:\n{chunk}\n\n질문: {question}',
	),
	'en': (
		'Read the text and write {count} questions it answers, one per line.'
		' Questions only, no numbers or notes.\n\nText:\n{chunk}',
		'Answer the question briefly and exactly from the text only.'
		' If the text does not say, reply "Not in the text".'
		'\n\nText:\n{chunk}\n\nQuestion: {question}',
	),
}
"""언어별 (질문 쓰기, 답 쓰기) 지시."""

BULLET: Final = re.compile(r'^\s*(?:\d+[.)]|[-*•]|Q\d*[:.]|질문\s*\d*[:.])\s*')
"""모델이 지시와 달리 붙이는 번호 · 글머리표."""


def _pdf(path: Path) -> str:
	"""PDF 의 글이에요 (쪽마다 문단 하나). 스캔한 그림 PDF 는 글이 없어 비어요."""
	return '\n\n'.join(page.extract_text() or '' for page in pypdf.PdfReader(path).pages)


def _docx(path: Path) -> str:
	"""DOCX 의 글이에요 (본문 문단마다 한 문단). 표 칸의 글도 문단으로 들어와요."""
	with zipfile.ZipFile(path) as package:
		root = ElementTree.fromstring(package.read('word/document.xml'))
	paragraphs = root.iter(f'{WORD}p')
	return '\n\n'.join(''.join(run.text or '' for run in p.iter(f'{WORD}t')) for p in paragraphs)


def read_doc(path: Path) -> str:
	"""문서 하나의 글이에요. csv 는 줄마다 "열: 값" 을 이어 문단 하나로 만들어요."""
	if path.suffix == '.pdf':
		return _pdf(path)
	if path.suffix == '.docx':
		return _docx(path)
	text = path.read_text(encoding='utf-8-sig', errors='replace')
	if path.suffix != '.csv':
		return text
	rows = csv.DictReader(text.splitlines())
	return '\n\n'.join(
		'\n'.join(f'{key}: {value}' for key, value in row.items() if value) for row in rows
	)


def chunks(text: str, size: int) -> list[str]:
	"""글을 size 글자 안팎으로 나눠요. 문단(빈 줄)을 자르지 않고 모으고, 긴 문단만 잘라요."""
	pieces: list[str] = []
	for paragraph in re.split(r'\n\s*\n', text):
		paragraph = paragraph.strip()
		pieces.extend(paragraph[i : i + size] for i in range(0, len(paragraph), size))
	out: list[str] = []
	for piece in pieces:
		if out and len(out[-1]) + len(piece) + 2 <= size:
			out[-1] += '\n\n' + piece
		else:
			out.append(piece)
	return out


def questions(text: str, count: int) -> list[str]:
	"""모델이 쓴 글에서 질문을 count 개까지 골라요.

	번호 · 글머리표는 떼고, 물음표로 끝나지 않는 줄(작은 모델이 질문 대신 쓰는 설명)과 겹치는 질문은
	빼요.
	"""
	found: list[str] = []
	for line in text.splitlines():
		question = BULLET.sub('', line).strip()
		if len(question) >= 5 and question.endswith(('?', '？')) and question not in found:
			found.append(question)
	return found[:count]


def write(
	model: PreTrainedModel | PeftModel,
	tokenizer: PreTrainedTokenizerBase,
	prompt: str | Chat,
	tokens: int,
) -> tuple[str, float]:
	"""지시 하나(또는 질문으로 끝나는 대화)에 답을 써요. 늘 같은 답이 나오게 greedy 로 써요.

	Returns:
		(쓴 글, 쓴 토큰 확률의 평균).
	"""
	messages = [{'role': 'user', 'content': prompt}] if isinstance(prompt, str) else prompt
	text = render(tokenizer, messages, prompt=True)
	device = next(model.parameters()).device
	start = tokenizer(text, add_special_tokens=False, return_tensors='pt').to(device)
	with torch.no_grad():
		# PeftModel 은 generate 를 안쪽 모델로 넘겨서 타입 정의에는 안 보여요
		out = model.generate(  # pyright: ignore[reportCallIssue]
			**start,
			max_new_tokens=tokens,
			do_sample=False,
			pad_token_id=tokenizer.pad_token_id,
			output_scores=True,
			return_dict_in_generate=True,
		)
	new = out.sequences[0, start['input_ids'].shape[1] :]
	picked = [
		torch.softmax(score[0].float(), -1)[token].item()
		for score, token in zip(out.scores, new, strict=False)
	]
	written = str(tokenizer.decode(new, skip_special_tokens=True)).strip()
	return written, round(sum(picked) / max(1, len(picked)), 4)


def _drafts(
	model: PreTrainedModel | PeftModel,
	tokenizer: PreTrainedTokenizerBase,
	chunk: str,
	count: int,
	lang: str,
) -> Iterator[tuple[str, str, float]]:
	"""조각 하나로 (질문, 답, 답 확률) 을 count 개까지 써요."""
	ask, answer = PROMPTS[lang]
	listed, _ = write(model, tokenizer, ask.format(count=count, chunk=chunk), 64 * count)
	for question in questions(listed, count):
		reply, prob = write(model, tokenizer, answer.format(chunk=chunk, question=question), 256)
		yield question, reply, prob


def recipe(
	docs: list[Path], out: Path, model_name: str, size: int, count: int, lang: str
) -> dict[str, object]:
	"""문서들로 대화 초안을 만들어 jsonl 로 써요. 조각마다 진행 줄을 JSON 한 줄씩 내요.

	Args:
		docs: 문서들 (.txt · .md · .csv).
		out: 만들 초안 jsonl (줄마다 source · chunk_no · chunk · question · answer · prob).
		model_name: 질문 · 답을 쓸 로컬 오픈 모델 (Hugging Face 이름 · 폴더).
		size: 조각 글자 수.
		count: 조각마다 쓸 질문 수.
		lang: 지시 언어 (ko · en).

	Returns:
		초안 파일 · 초안 수 · 조각 수.

	Raises:
		ValueError: 읽을 수 있는 문서 · 글이 없을 때.
	"""
	parts = [
		(doc.name, chunk)
		for doc in docs
		if doc.suffix in DOCS
		for chunk in chunks(read_doc(doc), size)
	]
	if not parts:
		raise ValueError('글이 있는 문서(.txt · .md · .csv)가 없어요')
	model, tokenizer = load_chat_model(model_name)
	out.parent.mkdir(parents=True, exist_ok=True)
	made, clock = 0, time.monotonic()
	with out.open('w', encoding='utf-8') as file:
		for no, (source, chunk) in enumerate(parts, 1):
			for question, answer, prob in _drafts(model, tokenizer, chunk, count, lang):
				row = {'source': source, 'chunk_no': no, 'chunk': chunk, 'question': question}
				file.write(
					json.dumps(row | {'answer': answer, 'prob': prob}, ensure_ascii=False) + '\n'
				)
				made += 1
			file.flush()
			pace = (time.monotonic() - clock) / no
			progress = {'step': no, 'of': len(parts), 'eta_s': round(pace * (len(parts) - no))}
			print(json.dumps(progress | {'drafts': made}), flush=True)
	return {'done': str(out), 'drafts': made, 'chunks': len(parts)}


def questions_of(chats: list[Chat], limit: int, seed: int = 0) -> list[Chat]:
	"""대화마다 첫 질문까지(시스템 프롬프트 포함)를 떼어 limit 개를 뽑아요 (같은 질문은 하나만).

	Args:
		chats: 대화들.
		limit: 뽑을 질문 수.
		seed: 뽑기 시드 (같으면 같은 질문).

	Returns:
		질문으로 끝나는 대화들.
	"""
	seen: set[str] = set()
	prompts = []
	for chat in chats:
		first = next((no for no, m in enumerate(chat) if m['role'] == 'user'), None)
		if first is None or chat[first]['content'] in seen:
			continue
		seen.add(chat[first]['content'])
		# 답할 모델은 글만 봐서 이미지 경로는 빼요
		prompts.append([{'role': m['role'], 'content': m['content']} for m in chat[: first + 1]])
	return random.Random(seed).sample(prompts, min(limit, len(prompts)))


def pairs(chats_file: Path, out: Path, models: list[str], limit: int, tokens: int) -> dict:
	"""대화 파일의 질문마다 모델들이 각각 답을 써서 선호 쌍 후보 jsonl 로 써요.

	모델은 하나씩 올려 모든 질문에 답한 뒤 내려요 (8GB 에 둘을 같이 올리지 않게).
	줄마다 prompt(질문까지 대화) · answers([{model, text}]) 예요. 진행 줄을 JSON 한 줄씩 내요.

	Args:
		chats_file: 대화 jsonl.
		out: 쓸 후보 jsonl.
		models: 답할 로컬 모델들 (Hugging Face 이름 · 폴더 · SFT 어댑터 폴더), 2개 이상.
		limit: 질문 수.
		tokens: 답마다 최대 토큰.

	Returns:
		후보 파일 · 질문 수.

	Raises:
		ValueError: 질문이 없거나 모델이 둘보다 적을 때.
	"""
	prompts = questions_of(read_chats(chats_file), limit)
	if not prompts or len(set(models)) < 2:
		raise ValueError('질문이 있는 대화 파일과 서로 다른 모델 둘이 있어야 해요')
	answers: list[list[dict]] = [[] for _ in prompts]
	total, done, clock = len(prompts) * len(models), 0, time.monotonic()
	for name in models:
		model, tokenizer = load_chat_model(name)
		for no, prompt in enumerate(prompts):
			text, _ = write(model, tokenizer, prompt, tokens)
			answers[no].append({'model': name, 'text': text})
			done += 1
			eta = (time.monotonic() - clock) / done * (total - done)
			print(json.dumps({'step': done, 'of': total, 'eta_s': round(eta)}), flush=True)
		del model
		gc.collect()
		torch.cuda.empty_cache()
	out.parent.mkdir(parents=True, exist_ok=True)
	rows = [
		{'prompt': prompt, 'answers': got} for prompt, got in zip(prompts, answers, strict=True)
	]
	out.write_text(
		''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8'
	)
	return {'done': str(out), 'questions': len(rows)}
