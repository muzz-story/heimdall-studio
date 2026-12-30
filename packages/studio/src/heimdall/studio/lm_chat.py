"""스튜디오 API 의 LM 채팅: 답할 모델 · 답 쓰기(토큰마다 흘려 보내기) · 저장한 답 · 블라인드 투표.

답은 `heimdall-lm chat-serve` 프로세스가 써요. 모델마다 한 번 불러 두고 (2개까지) 다음 질문에 바로
답해요. 한동안 안 쓰거나 (GPU 1분 · CPU 5분) GPU 작업이 돌기 시작하면 끝내서 GPU 메모리를 오래 잡지
않아요. 불러 둔 것이 다른 질문에 답하는 중이면 그 질문만 새 프로세스(`heimdall-lm chat`)로 답해요.
학습이 GPU 를 쓰는 동안에는 CPU 로 답해서 학습을 방해하지 않아요. 저장한 답은 사람이 보고
고른 것만 대화 jsonl 로 내보내서 다음 SFT 학습 데이터로 써요. 블라인드 투표(모델 이름을 가리고
고른 답)는 DPO 선호 쌍 jsonl 로 내보내요. 이미지 대화는 이미지 파일째 저장해서 VLM 학습
데이터가 돼요.
"""

import atexit
import base64
import binascii
import json
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Final, Literal

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from psycopg.types.json import Jsonb
from pydantic import AfterValidator, BaseModel, Field

from heimdall.core.config import data_path
from heimdall.core.i18n import t
from heimdall.lm.config import ChatRequest, Message, check_images
from heimdall.studio.db import ACTOR, connect
from heimdall.studio.jobs import LM

router = APIRouter(prefix='/api/lm')
"""LM 채팅 엔드포인트 묶음."""

SAVED = 'lm/sft/saved'
"""저장한 답을 내보내는 폴더 (데이터 폴더 기준). SFT 실험의 데이터 목록에 보여요."""

VOTES = 'lm/dpo/votes'
"""투표를 선호 쌍으로 내보내는 폴더 (데이터 폴더 기준). DPO 실험의 데이터 목록에 보여요."""


Chat = Annotated[list[Message], AfterValidator(check_images)]
"""말 목록. 이미지는 user 말에만 · 대화 하나에 MAX_IMAGES 장까지예요."""


class ChatBody(ChatRequest):
	"""답 쓰기 요청.

	Attributes:
		model: /api/lm/chat/models 의 id.
		device: auto 면 GPU 가 비었을 때 GPU, 학습 중이면 CPU 예요.
	"""

	model: str = Field(max_length=1000)
	device: Literal['auto', 'cpu'] = 'auto'


class AnswerInput(BaseModel):
	"""저장할 답. 대화째 저장해요 (마지막 말이 답이에요).

	Attributes:
		model: 답한 모델.
		messages: 시스템 프롬프트 · 질문 · 답. 마지막이 assistant 예요.
		edited: 사람이 고친 답인지.

	user 말의 image(base64)는 파일로 두고 경로로 남겨요. 이미지 학습(VLM) 데이터가 돼요.
	"""

	model: str = Field(max_length=1000)
	messages: Chat = Field(min_length=2, max_length=100)
	edited: bool = False


IMAGE_KINDS: Final = {b'\x89PNG': 'png', b'\xff\xd8\xff': 'jpg', b'GIF8': 'gif', b'RIFF': 'webp'}
"""저장하는 이미지 파일의 첫 바이트 → 확장자예요 (PIL 이 여는 흔한 모양만)."""


VISION: Final = "COALESCE((e.config->>'vision')::boolean, false)"
"""이미지 학습(VLM) 실험인지 (SQL 조건)."""

_SUFFIX: Final = "CASE WHEN messages @? '$[*].image' THEN '-images.jsonl' ELSE '.jsonl' END"
"""내보낼 파일 이름 끝이에요 (SQL). 이미지가 붙은 대화는 VLM 데이터라 따로 모아요."""


@router.get('/chat/models')
def chat_models() -> list[dict]:
	"""답할 수 있는 모델이에요: 끝난 학습 run 의 final (최근 실험부터) + SFT 베이스 원본.

	vision 은 이미지 학습(VLM) 실험의 run · 베이스예요. 채팅에 이미지를 붙일 수 있어요.
	"""
	with connect() as conn:
		runs = conn.execute(
			"SELECT r.final AS id, e.kind, e.id AS experiment, r.seed, e.note, e.config->>'base'"
			f" AS base, e.config->>'objective' AS objective, {VISION} AS vision"
			' FROM lm_run r JOIN lm_experiment e ON e.id = r.experiment'
			" WHERE r.status = 'done' AND r.final IS NOT NULL"
			' ORDER BY e.id DESC, r.seed'
		).fetchall()
		bases = conn.execute(
			f"SELECT config->>'base' AS id, bool_or({VISION}) AS vision FROM lm_experiment e"
			" WHERE kind = 'sft' GROUP BY 1 ORDER BY 1"
		).fetchall()
	originals = [{**row, 'kind': 'base', 'base': row['id']} for row in bases]
	return [*runs, *originals]


def _gpu_busy() -> bool:
	"""GPU 작업(학습 · 채점 …)이 돌고 있는지예요."""
	with connect() as conn:
		row = conn.execute(
			"SELECT EXISTS (SELECT 1 FROM job WHERE resource = 'gpu' AND status = 'running')"
			' AS busy'
		).fetchone()
	return bool(row and row['busy'])


IDLE_S: Final = {'auto': 60.0, 'cpu': 300.0}
"""불러 둔 채팅 모델을 안 쓰면 끝내는 시간 (GPU 는 메모리를 비우려고 짧게)."""

MAX_HELD: Final = 2
"""한꺼번에 불러 둘 채팅 모델 수 (블라인드 투표 · 나란히 비교가 둘이라)."""

REAP_S: Final = 10.0
"""불러 둔 모델을 끝낼지 살피는 간격."""


@dataclass
class Held:
	"""불러 둔 채팅 프로세스 하나 (`heimdall-lm chat-serve`). lock 을 잡은 요청 하나만 써요."""

	process: subprocess.Popen[str]
	device: str
	lock: threading.Lock = field(default_factory=threading.Lock)
	used: float = field(default_factory=time.monotonic)


_held: dict[tuple[str, str], Held] = {}
_pool = threading.Lock()
_reaper: list[threading.Thread] = []


def _end(key: tuple[str, str]) -> None:
	"""불러 둔 프로세스를 끝내고 목록에서 빼요 (_pool 을 잡고 불러요)."""
	held = _held.pop(key, None)
	if held is not None:
		held.process.kill()
		held.process.wait()


def _take(model: str, device: str) -> Held | None:
	"""이 모델 · 장치로 불러 둔 프로세스를 잡아요. 없으면 띄우고, 다른 질문에 답하는 중이면 None."""
	key = (model, device)
	with _pool:
		for gone in [k for k, held in _held.items() if held.process.poll() is not None]:
			_end(gone)
		held = _held.get(key)
		if held is not None:
			return held if held.lock.acquire(blocking=False) else None
		idle = sorted((h.used, k) for k, h in _held.items() if not h.lock.locked())
		if len(_held) >= MAX_HELD:
			if not idle:
				return None
			_end(idle[0][1])
		held = Held(_spawn('chat-serve', model, device), device)
		held.lock.acquire()
		_held[key] = held
		_watch()
		return held


def _spawn(command: str, model: str, device: str) -> subprocess.Popen[str]:
	"""채팅 프로세스를 띄워요 (chat 은 한 번 답하고 끝, chat-serve 는 불러 두고 줄마다 답)."""
	return subprocess.Popen(
		[*LM, command, model, '--device', device],
		stdin=subprocess.PIPE,
		stdout=subprocess.PIPE,
		stderr=subprocess.DEVNULL,
		text=True,
		encoding='utf-8',
	)


def reap(now: float) -> None:
	"""안 쓴 지 오래됐거나, GPU 작업이 도는데 GPU 를 잡고 있는 불러 둔 프로세스를 끝내요."""
	busy = _gpu_busy() if any(h.device == 'auto' for h in _held.values()) else False
	with _pool:
		for key, held in list(_held.items()):
			stale = now - held.used > IDLE_S[held.device] or (busy and held.device == 'auto')
			if stale and not held.lock.locked():
				_end(key)


def _watch() -> None:
	"""불러 둔 프로세스를 살피는 스레드를 한 번만 띄워요."""
	if _reaper:
		return

	def loop() -> None:
		while True:
			time.sleep(REAP_S)
			reap(time.monotonic())

	_reaper.append(threading.Thread(target=loop, daemon=True, name='lm-chat-reaper'))
	_reaper[0].start()


@atexit.register
def _end_all() -> None:
	"""API 가 끝나면 불러 둔 채팅 프로세스도 끝내요."""
	with _pool:
		for key in list(_held):
			_end(key)


def _held_stream(held: Held, key: tuple[str, str], request: str, first: dict) -> Iterator[str]:
	"""불러 둔 프로세스에 질문 한 줄을 보내고 요약 줄까지 흘려 보내요.

	요약 전에 연결이 끊기면 남은 답이 다음 질문에 섞이지 않게 프로세스를 끝내요.
	"""
	finished = False
	try:
		yield json.dumps(first) + '\n'
		assert held.process.stdin is not None and held.process.stdout is not None
		held.process.stdin.write(request + '\n')
		held.process.stdin.flush()
		for line in held.process.stdout:
			if not line.startswith('{') or line.startswith('{"ready"'):
				continue
			yield line
			if not line.startswith('{"token"'):
				finished = True
				break
	finally:
		held.used = time.monotonic()
		if not finished:
			with _pool:
				if _held.get(key) is held:
					_end(key)
				else:
					held.process.kill()
		held.lock.release()


def _stream(process: subprocess.Popen[str], first: dict) -> Iterator[str]:
	"""프로세스가 쓰는 JSON 줄을 그대로 흘려 보내요. 연결이 끊기면 프로세스를 끝내요."""
	try:
		yield json.dumps(first) + '\n'
		assert process.stdout is not None
		for line in process.stdout:
			# 라이브러리가 표준 출력에 남기는 다른 글은 빼요
			if line.startswith('{'):
				yield line
	finally:
		process.kill()
		process.wait()


@router.post('/chat')
def chat(body: ChatBody) -> StreamingResponse:
	"""대화에 답을 써요. 줄마다 JSON 하나예요 (application/x-ndjson).

	첫 줄은 {"cpu": 학습 때문에 CPU 로 바꿨는지}, 그다음 글 조각 {"token", "p", "top"} 들,
	마지막은 요약 {"text", "tokens", "seconds", "tok_s", "device"} 이나 {"error"} 예요.

	Raises:
		LookupError: 목록에 없는 모델일 때 (서버의 아무 폴더나 불러오지 못하게).
		ValueError: 이미지를 못 보는 모델에 이미지를 붙였을 때.
	"""
	model = next((one for one in chat_models() if one['id'] == body.model), None)
	if model is None:
		raise LookupError(
			t(f'답할 수 있는 모델이 아니에요: {body.model}', f'Not a chat model: {body.model}')
		)
	if any(message.image for message in body.messages) and not model['vision']:
		raise ValueError(
			t('이미지는 이미지 학습(VLM) 모델만 봐요', 'Only image-trained (VLM) models see images')
		)
	busy = body.device == 'auto' and _gpu_busy()
	device = 'cpu' if busy or body.device == 'cpu' else 'auto'
	request = body.model_dump_json(exclude={'model', 'device'})
	key = (body.model, device)
	held = _take(*key)
	if held is not None:
		stream = _held_stream(held, key, request, {'cpu': busy})
		return StreamingResponse(stream, media_type='application/x-ndjson')
	process = _spawn('chat', body.model, device)
	assert process.stdin is not None
	process.stdin.write(request)
	process.stdin.close()
	return StreamingResponse(_stream(process, {'cpu': busy}), media_type='application/x-ndjson')


def _dump(messages: list[Message]) -> list[dict]:
	"""말들을 저장할 모양이에요. 이미지가 없는 말엔 image 키를 두지 않아요 (이미지 대화 가리기)."""
	return [message.model_dump(exclude_none=True) for message in messages]


def _attach(messages: list[dict]) -> list[tuple[str, bytes]]:
	"""말마다 base64 이미지를 "image" 경로로 바꾸고, 저장할 경로 · 내용들을 돌려줘요.

	VLM 학습 데이터 모양이에요 (heimdall.lm.vlm.read_pictures). 파일은 기록과 같은 트랜잭션에서
	써요.

	Raises:
		ValueError: base64 가 아니거나 흔한 이미지 모양(PNG · JPEG · GIF · WebP)이 아닐 때.
	"""
	files = []
	for message in messages:
		if message.get('image'):
			files.append(_file(message['image']))
			message['image'] = files[-1][0]
	return files


def _file(image: str) -> tuple[str, bytes]:
	"""base64 이미지 하나의 저장할 경로 · 내용이에요.

	Raises:
		ValueError: base64 가 아니거나 흔한 이미지 모양이 아닐 때.
	"""
	try:
		content = base64.b64decode(image, validate=True)
	except binascii.Error as error:
		raise ValueError(t('이미지를 읽지 못했어요', 'Could not read the image')) from error
	kind = next((ext for head, ext in IMAGE_KINDS.items() if content.startswith(head)), None)
	if kind is None or (kind == 'webp' and content[8:12] != b'WEBP'):
		raise ValueError(
			t('PNG · JPEG · GIF · WebP 이미지만 저장해요', 'Only PNG, JPEG, GIF or WebP')
		)
	return f'{SAVED}/images/{uuid.uuid4().hex}.{kind}', content


def _keep(files: list[tuple[str, bytes]]) -> None:
	"""붙인 이미지 파일들을 써요. 못 쓰면 오류가 나서 기록도 되돌려져요."""
	for name, content in files:
		path = data_path(name)
		path.parent.mkdir(parents=True, exist_ok=True)
		path.write_bytes(content)


@router.post('/answers')
def save_answer(body: AnswerInput) -> dict:
	"""답을 저장해요 (좋은 답 · 고친 답). 이미지는 파일로 두고 그 user 말에 "image" 경로를 남겨요.

	Raises:
		ValueError: 대화가 질문 → 답으로 끝나지 않거나, 이미지를 읽지 못할 때.
	"""
	roles = [message.role for message in body.messages]
	if roles[-1] != 'assistant' or 'user' not in roles or not body.messages[-1].content.strip():
		raise ValueError(
			t('질문과 답이 있는 대화만 저장해요', 'Only chats with a question and an answer')
		)
	messages = _dump(body.messages)
	files = _attach(messages)
	with connect() as conn:
		row = conn.execute(
			'INSERT INTO lm_answer (model, messages, edited, created_by) VALUES (%s, %s, %s, %s)'
			' RETURNING id',
			(body.model, Jsonb(messages), body.edited, ACTOR.get()),
		).fetchone()
		_keep(files)
	assert row is not None
	return {'id': row['id']}


@router.get('/answers')
def answers() -> dict:
	"""아직 내보내지 않은 저장한 답이에요: 좋은 답 · 고친 답 수와 최근 10개."""
	with connect() as conn:
		counts = conn.execute(
			'SELECT count(*) FILTER (WHERE NOT edited) AS good, count(*) FILTER (WHERE edited)'
			' AS edited FROM lm_answer WHERE exported IS NULL'
		).fetchone()
		recent = conn.execute(
			'SELECT id, model, messages, edited, created_by, created FROM lm_answer'
			' WHERE exported IS NULL ORDER BY id DESC LIMIT 10'
		).fetchall()
	return {**(counts or {}), 'recent': recent}


@router.post('/answers/export')
def export_answers() -> dict:
	"""아직 내보내지 않은 답을 대화 jsonl 로 내보내요. SFT 실험의 학습 데이터로 고를 수 있어요.

	이미지 대화는 따로 `-images.jsonl` 로 내보내요. VLM 학습은 대화마다 이미지가 있어야 해서
	섞지 않아요.

	Raises:
		ValueError: 내보낼 답이 없을 때.
	"""
	stem = f'{SAVED}/answers-{datetime.now():%Y%m%d-%H%M%S}'
	with connect() as conn:
		rows = conn.execute(
			f'UPDATE lm_answer SET exported = %s || {_SUFFIX} WHERE exported IS NULL'
			' RETURNING id, messages, exported',
			(stem,),
		).fetchall()
		files: dict[str, list[str]] = {}
		for row in sorted(rows, key=lambda row: row['id']):
			line = json.dumps({'messages': row['messages']}, ensure_ascii=False)
			files.setdefault(row['exported'], []).append(line)
		if not files:
			raise ValueError(t('내보낼 답이 없어요', 'No saved answers to export'))
		_write(files)
	return {'paths': sorted(files), 'count': len(rows)}


def _write(files: dict[str, list[str]]) -> None:
	"""파일마다 jsonl 줄을 써요. 빈 파일은 안 만들어요.

	Raises:
		ValueError: 쓸 줄이 하나도 없을 때 (선호 쌍이 다 같은 글이면).
	"""
	if not any(files.values()):
		raise ValueError(t('내보낼 선호 쌍이 없어요', 'No preference pairs to export'))
	for name, lines in files.items():
		if not lines:
			continue
		path = data_path(name)
		path.parent.mkdir(parents=True, exist_ok=True)
		# 파일을 못 쓰면 트랜잭션이 되돌려져서 "내보냄" 으로 남지 않아요
		with path.open('x', encoding='utf-8') as file:
			file.write('\n'.join(lines) + '\n')


class Entry(BaseModel):
	"""투표에 나온 답 하나.

	Attributes:
		model: 답한 모델.
		text: 답 글.
	"""

	model: str = Field(max_length=1000)
	text: str = Field(min_length=1, max_length=20000)


class VoteInput(BaseModel):
	"""블라인드 투표 하나.

	Attributes:
		messages: 시스템 프롬프트 · 질문까지의 대화. 마지막이 user 예요.
		answers: 모델마다 답 (2 ~ 4개, 화면에 보인 순서).
		picked: 고른 답 번호 (0 부터). 비슷해요 · 다 별로예요면 비어요.
		outcome: pick = 하나를 골랐어요. tie = 비슷해요. bad = 다 별로예요 (선호 쌍이 안 돼요).

	user 말의 image(base64)는 파일로 두고 경로로 남겨요.
	"""

	messages: Chat = Field(min_length=1, max_length=100)
	answers: list[Entry] = Field(min_length=2, max_length=4)
	picked: int | None = Field(None, ge=0)
	outcome: Literal['pick', 'tie', 'bad'] = 'pick'


@router.post('/votes')
def vote(body: VoteInput) -> dict:
	"""블라인드 투표를 남겨요.

	Raises:
		ValueError: 대화가 질문으로 끝나지 않거나, 고른 번호가 없거나, 같은 모델이 두 번 나올 때.
	"""
	models = [entry.model for entry in body.answers]
	picked = body.picked is not None and body.picked < len(models)
	if body.messages[-1].role != 'user' or picked != (body.outcome == 'pick'):
		raise ValueError(t('질문과 고른 답이 있어야 해요', 'Needs a question and a picked answer'))
	if len(set(models)) < len(models):
		raise ValueError(t('같은 모델이 두 번 나왔어요', 'The same model appears twice'))
	messages = _dump(body.messages)
	files = _attach(messages)
	with connect() as conn:
		row = conn.execute(
			'INSERT INTO lm_vote (messages, answers, picked, outcome, created_by)'
			' VALUES (%s, %s, %s, %s, %s) RETURNING id',
			(
				Jsonb(messages),
				Jsonb([a.model_dump() for a in body.answers]),
				body.picked,
				body.outcome,
				ACTOR.get(),
			),
		).fetchone()
		_keep(files)
	assert row is not None
	return {'id': row['id']}


@router.get('/votes')
def votes() -> dict:
	"""모델마다 뽑힌 수 · 비슷해요 · 다 별로예요 · 나온 수와 아직 내보내지 않은 선호 쌍 수예요."""
	with connect() as conn:
		tally = conn.execute(
			"SELECT a->>'model' AS model, count(*) AS shown,"
			' count(*) FILTER (WHERE n - 1 = v.picked) AS wins,'
			" count(*) FILTER (WHERE v.outcome = 'tie') AS ties,"
			" count(*) FILTER (WHERE v.outcome = 'bad') AS bad"
			' FROM lm_vote v, jsonb_array_elements(v.answers) WITH ORDINALITY AS x(a, n)'
			' GROUP BY 1 ORDER BY wins DESC, shown, model'
		).fetchall()
		count = conn.execute(
			'SELECT count(*) AS votes, COALESCE(sum(jsonb_array_length(answers) - 1)'
			" FILTER (WHERE exported IS NULL AND outcome = 'pick'), 0) AS pending FROM lm_vote"
		).fetchone()
	return {**(count or {}), 'models': tally}


def _pairs(row: dict) -> list[dict]:
	"""투표 하나를 선호 쌍으로 바꿔요: 고른 답 = chosen, 나머지 답마다 rejected.

	글이 같은 답끼리는 무엇을 배울지 없어서 빼요. 비슷해요 · 다 별로예요는 쌍이 안 돼요.
	"""
	if row['picked'] is None:
		return []
	texts = [entry['text'] for entry in row['answers']]
	chosen = texts[row['picked']]
	return [
		{
			'prompt': row['messages'],
			'chosen': [{'role': 'assistant', 'content': chosen}],
			'rejected': [{'role': 'assistant', 'content': text}],
		}
		for text in texts
		if text.strip() != chosen.strip()
	]


@router.post('/votes/export')
def export_votes() -> dict:
	"""아직 내보내지 않은 투표를 선호 쌍 jsonl 로 내보내요. DPO 실험의 학습 데이터로 골라요.

	이미지 투표는 따로 `-images.jsonl` 이에요 (글만 보는 DPO 에 이미지 없는 질문이 섞이지 않게).

	Raises:
		ValueError: 내보낼 쌍이 없을 때.
	"""
	stem = f'{VOTES}-{datetime.now():%Y%m%d-%H%M%S}'
	with connect() as conn:
		rows = conn.execute(
			f'UPDATE lm_vote SET exported = %s || {_SUFFIX} WHERE exported IS NULL'
			' RETURNING id, messages, answers, picked, exported',
			(stem,),
		).fetchall()
		files: dict[str, list[str]] = {}
		for row in sorted(rows, key=lambda row: row['id']):
			lines = [json.dumps(pair, ensure_ascii=False) for pair in _pairs(row)]
			files.setdefault(row['exported'], []).extend(lines)
		_write(files)
	return {
		'paths': sorted(name for name, lines in files.items() if lines),
		'count': sum(map(len, files.values())),
	}
