"""스튜디오 API 의 LM 데이터 레시피 (2단계): 문서 → 로컬 오픈 모델 초안 → 사람 검수 → 학습 데이터.

- 문서 올리기 (lm/recipe/docs/, .txt · .md · .csv · .pdf · .docx).
- 레시피 만들기: 문서 · 초안을 쓸 모델 · 나누기 설정을 lm_recipe 에 남기고 `heimdall-lm recipe` 를
  GPU 작업으로 줄 세워요. 끝나면 워커가 초안을 lm_draft 에 넣어요.
- 검수: 초안마다 승인 · 고치기 · 버리기. 승인한 것만 학습 데이터(lm/sft/<이름>/)로 넘어가요.
- 말뭉치(사전학습): lm/corpora/<이름>/ 에 올린 글을 정리 → 토크나이저 → 토큰 데이터셋 (CPU 작업),
  어휘 크기마다 다시 만들어 글자당 토큰을 견줘요.
- 선호 쌍(DPO): 대화 파일의 질문에 로컬 모델 둘이 답한 후보(GPU 작업)를 사람이 블라인드로 골라
  투표로 남겨요. 선호 쌍 jsonl 은 블라인드 투표와 같이 내보내요.

초안은 로컬 오픈 모델로만 써요. 상용 LLM(도우미) 출력은 학습 데이터로 쓰지 않아요.
"""

import json
from pathlib import Path
from typing import Final, Literal

from fastapi import APIRouter, UploadFile
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from heimdall.core.config import data_path
from heimdall.core.i18n import LANG, t
from heimdall.studio.db import ACTOR, connect
from heimdall.studio.jobs import HUB_MODEL, LmCorpusInput, LmPairsInput, enqueue
from heimdall.studio.lm_chat import VoteInput, vote
from heimdall.studio.lm_store import folder_name, inside_file, save_upload, write_dataset

router = APIRouter(prefix='/api/lm')
"""LM 데이터 레시피 엔드포인트 묶음."""

DOCS: Final = 'lm/recipe/docs'
"""올린 문서 폴더 (데이터 폴더 기준)."""

SUFFIXES: Final = ('.txt', '.md', '.csv', '.pdf', '.docx')
"""올릴 수 있는 문서."""


@router.post('/recipe/docs')
def upload_doc(file: UploadFile) -> dict:
	"""문서(.txt · .md · .csv · .pdf · .docx)를 lm/recipe/docs/ 에 올려요. 같은 이름이면 멈춰요."""
	return {'path': save_upload(file, DOCS, SUFFIXES)}


@router.get('/recipe/docs')
def docs() -> list[dict]:
	"""올린 문서들이에요 (경로 · 크기)."""
	root = data_path(DOCS)
	files = (
		sorted(path for path in root.glob('*') if path.suffix in SUFFIXES) if root.exists() else []
	)
	return [{'path': f'{DOCS}/{path.name}', 'bytes': path.stat().st_size} for path in files]


class RecipeRequest(BaseModel):
	"""새 데이터 레시피.

	Attributes:
		name: 알아볼 이름.
		docs: 문서들 (데이터 폴더 기준).
		model: 질문 · 답을 쓸 로컬 오픈 모델 (Hugging Face 이름 · 데이터 폴더 안).
		chunk: 문서를 나눌 글자 수.
		per_chunk: 조각마다 쓸 질문 수.
	"""

	name: str = Field(min_length=1, max_length=80)
	docs: list[str] = Field(min_length=1, max_length=50)
	model: str = Field(default='Qwen/Qwen3-1.7B', max_length=200)
	chunk: int = Field(default=800, ge=200, le=4000)
	per_chunk: int = Field(default=2, ge=1, le=5)


@router.post('/recipes')
def create(body: RecipeRequest) -> dict:
	"""레시피를 남기고 초안 만들기를 줄 세워요.

	Raises:
		PermissionError: 문서 · 모델이 데이터 폴더 밖일 때.
		LookupError: 문서가 없을 때.
		ValueError: 읽을 수 없는 문서일 때.
	"""
	for doc in body.docs:
		if not str(inside_file(doc)).endswith(SUFFIXES):
			raise ValueError(
				t(
					f'.txt · .md · .csv · .pdf · .docx 문서만 써요: {doc}',
					f'Docs must be .txt, .md, .csv, .pdf or .docx: {doc}',
				)
			)
	if not HUB_MODEL.match(body.model):
		inside_file(f'{body.model}/config.json')
	lang = 'en' if LANG.get() == 'en' else 'ko'
	with connect() as conn:
		row = conn.execute(
			'INSERT INTO lm_recipe (name, docs, model, chunk, per_chunk, lang, created_by)'
			' VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id',
			(
				body.name,
				Jsonb(body.docs),
				body.model,
				body.chunk,
				body.per_chunk,
				lang,
				ACTOR.get(),
			),
		).fetchone()
		assert row is not None
		job = enqueue(conn, 'lm_recipe', {'recipe': row['id']})
		conn.execute('UPDATE lm_recipe SET job = %s WHERE id = %s', (job, row['id']))
	return {'id': row['id'], 'job': job}


@router.get('/recipes')
def recipes() -> list[dict]:
	"""레시피들이에요 (최근부터): 설정 · 작업 상태 · 진행 · 초안 상태별 수."""
	with connect() as conn:
		return conn.execute(
			'SELECT r.*, j.status, j.error, j.progress,'
			' (SELECT count(*) FROM lm_draft d WHERE d.recipe = r.id) AS drafts,'
			" (SELECT count(*) FROM lm_draft d WHERE d.recipe = r.id AND d.state = 'ok') AS ok,"
			' (SELECT count(*) FROM lm_draft d'
			"  WHERE d.recipe = r.id AND d.state = 'dropped') AS dropped"
			' FROM lm_recipe r LEFT JOIN job j ON j.id = r.job ORDER BY r.id DESC'
		).fetchall()


@router.get('/recipes/{recipe}/drafts')
def drafts(recipe: int) -> list[dict]:
	"""레시피의 초안들이에요 (만든 순서)."""
	with connect() as conn:
		return conn.execute(
			'SELECT * FROM lm_draft WHERE recipe = %s ORDER BY id', (recipe,)
		).fetchall()


class DraftChange(BaseModel):
	"""초안 검수: 상태를 바꾸거나 질문 · 답을 고쳐요 (고치면 승인돼요)."""

	state: Literal['draft', 'ok', 'dropped'] | None = None
	question: str | None = Field(default=None, min_length=1, max_length=4000)
	answer: str | None = Field(default=None, min_length=1, max_length=8000)


@router.patch('/drafts/{draft}')
def review(draft: int, body: DraftChange) -> dict:
	"""초안 하나를 검수해요.

	Raises:
		LookupError: 없는 초안일 때.
	"""
	text = body.question is not None or body.answer is not None
	state = body.state or ('ok' if text else None)
	with connect() as conn:
		row = conn.execute(
			'UPDATE lm_draft SET state = coalesce(%s, state), question = coalesce(%s, question),'
			' answer = coalesce(%s, answer), edited = edited OR %s WHERE id = %s RETURNING *',
			(state, body.question, body.answer, text, draft),
		).fetchone()
	if row is None:
		raise LookupError(t(f'초안 {draft} 이 없어요', f'No draft {draft}'))
	return row


class SaveRequest(BaseModel):
	"""승인한 초안으로 학습 데이터 만들기."""

	name: str
	eval_share: float = Field(default=0.1, ge=0, le=0.5)


@router.post('/recipes/{recipe}/save')
def save(recipe: int, body: SaveRequest) -> dict:
	"""승인한 초안을 대화로 바꿔 lm/sft/<이름>/ 에 써요 (평가용을 떼어 둬요).

	Raises:
		ValueError: 승인한 초안이 없거나 이름이 틀렸거나 있을 때.
	"""
	with connect() as conn:
		rows = conn.execute(
			"SELECT question, answer FROM lm_draft WHERE recipe = %s AND state = 'ok' ORDER BY id",
			(recipe,),
		).fetchall()
		if not rows:
			raise ValueError(t('승인한 초안이 없어요', 'No approved drafts'))
		chats = [
			[
				{'role': 'user', 'content': row['question']},
				{'role': 'assistant', 'content': row['answer']},
			]
			for row in rows
		]
		result = write_dataset(body.name, chats, body.eval_share)
		conn.execute('UPDATE lm_recipe SET saved = %s WHERE id = %s', (result['train'], recipe))
	return result


CORPORA: Final = 'lm/corpora'
"""말뭉치 원본 폴더 (데이터 폴더 기준). 폴더 하나가 말뭉치 하나예요."""

CORPUS_SUFFIXES: Final = ('.txt', '.md', '.pdf', '.docx', '.parquet')
"""말뭉치로 올릴 수 있는 파일 (parquet 은 text 열)."""


@router.post('/corpora/{name}/files')
def upload_corpus_file(name: str, file: UploadFile) -> dict:
	"""말뭉치 파일을 lm/corpora/<이름>/ 에 올려요. 같은 이름이 있으면 멈춰요."""
	return {'path': save_upload(file, f'{CORPORA}/{folder_name(name)}', CORPUS_SUFFIXES)}


def _tree(folder: Path) -> dict:
	"""말뭉치 폴더 하나: 경로 · 파일 수 · 바이트."""
	files = [path for path in folder.rglob('*') if path.suffix in CORPUS_SUFFIXES]
	return {
		'path': str(folder.relative_to(data_path('.'))),
		'files': len(files),
		'bytes': sum(path.stat().st_size for path in files),
	}


def _dataset_row(info_file: Path) -> dict:
	"""토큰 데이터셋 하나: 어휘 크기 · 글자당 토큰 · 말뭉치 (어휘 크기 비교 표의 한 줄)."""
	info = json.loads(info_file.read_text(encoding='utf-8'))
	folder = info_file.parent
	root = data_path('.')
	corpus = Path(info['corpus'])
	tokens = info['train_tokens'] + info['val_tokens'] - info['documents']
	return {
		'path': str(folder.relative_to(root)),
		'tokenizer': str((folder / 'tokenizer.json').relative_to(root)),
		'corpus': str(corpus.relative_to(root)) if corpus.is_relative_to(root) else str(corpus),
		'vocab_size': info['vocab_size'],
		'documents': info['documents'],
		'characters': info['characters'],
		# 글 끝 토큰은 빼고 세요 (글자당 토큰은 토크나이저가 글을 얼마나 잘게 쪼개는지예요)
		'tokens_per_char': round(tokens / info['characters'], 4) if info['characters'] else None,
	}


@router.get('/corpora')
def corpora() -> dict:
	"""말뭉치 화면 자료: 원본 폴더 · 정리 보고서 · 토큰 데이터셋 · 최근 말뭉치 작업."""
	root = data_path('lm')
	sources = sorted((root / 'corpora').glob('*/')) if (root / 'corpora').exists() else []
	reports = sorted((root / 'clean').glob('*.json')) if (root / 'clean').exists() else []
	with connect() as conn:
		jobs = conn.execute(
			"SELECT id, status, input, progress, result, error FROM job WHERE kind = 'lm_corpus'"
			' ORDER BY id DESC LIMIT 10'
		).fetchall()
	return {
		'sources': [_tree(folder) for folder in sources if folder.is_dir()],
		'cleaned': [
			{'name': path.stem, **json.loads(path.read_text(encoding='utf-8'))} for path in reports
		],
		'datasets': [_dataset_row(info) for info in sorted(root.glob('datasets/*/info.json'))],
		'jobs': jobs,
	}


@router.post('/corpora/build')
def build_corpus(body: LmCorpusInput) -> dict:
	"""말뭉치 만들기를 CPU 작업으로 줄 세워요 (정리 → 토크나이저 → 토큰 데이터셋).

	Raises:
		PermissionError: 원본이 데이터 폴더 밖일 때.
		LookupError: 원본이 없을 때.
		FileExistsError: 같은 이름 · 어휘 크기의 데이터셋이 이미 있을 때.
	"""
	source = data_path(body.source).resolve()
	if not source.is_relative_to(data_path('.').resolve()):
		raise PermissionError(t('데이터 폴더 밖 경로예요', 'Outside the data folder'))
	cleaned = data_path(f'lm/clean/{body.name}.parquet').exists()
	if not cleaned and not source.exists():
		raise LookupError(t(f'말뭉치가 없어요: {body.source}', f'No corpus: {body.source}'))
	size = f'{body.vocab_size // 1000}k' if body.vocab_size % 1000 == 0 else str(body.vocab_size)
	if data_path(f'lm/datasets/{body.name}-{size}').exists():
		raise FileExistsError(
			t(f'{body.name}-{size} 데이터셋이 이미 있어요', f'Dataset {body.name}-{size} exists')
		)
	with connect() as conn:
		job = enqueue(conn, 'lm_corpus', body)
	return {'job': job, 'reuses_clean': cleaned}


def _check_model(model: str) -> None:
	"""답할 모델이 허깅페이스 이름이거나 데이터 폴더 안 모델 폴더인지 봐요.

	Raises:
		PermissionError: 데이터 폴더 밖일 때.
		LookupError: 폴더가 없을 때.
	"""
	if HUB_MODEL.match(model) and not data_path(model).exists():
		return
	folder = data_path(model).resolve()
	if not folder.is_relative_to(data_path('.').resolve()):
		raise PermissionError(
			t(f'데이터 폴더 밖 경로예요: {model}', f'Outside the data folder: {model}')
		)
	if not folder.is_dir():
		raise LookupError(t(f'모델 폴더가 없어요: {model}', f'No model folder: {model}'))


@router.post('/pairs')
def make_pairs(body: LmPairsInput) -> dict:
	"""선호 쌍 후보 만들기를 GPU 작업으로 줄 세워요 (질문마다 로컬 모델 둘이 답해요).

	Raises:
		ValueError: 같은 모델을 둘 골랐을 때.
		PermissionError: 대화 파일 · 모델이 데이터 폴더 밖일 때.
		LookupError: 대화 파일 · 모델 폴더가 없을 때.
	"""
	if body.models[0] == body.models[1]:
		raise ValueError(t('서로 다른 모델 둘을 골라요', 'Pick two different models'))
	inside_file(body.source)
	for model in body.models:
		_check_model(model)
	with connect() as conn:
		return {'job': enqueue(conn, 'lm_pairs', body)}


@router.get('/pairs')
def pair_jobs() -> list[dict]:
	"""선호 쌍 레시피 작업들이에요 (최근부터): 설정 · 상태 · 진행 · 후보 수 · 고른 수."""
	with connect() as conn:
		return conn.execute(
			'SELECT j.id, j.status, j.input, j.progress, j.error,'
			' count(d.id) AS drafts, count(d.vote) AS voted'
			" FROM job j LEFT JOIN lm_pair_draft d ON d.job = j.id WHERE j.kind = 'lm_pairs'"
			' GROUP BY j.id ORDER BY j.id DESC LIMIT 20'
		).fetchall()


@router.get('/pairs/{job}/drafts')
def pair_drafts(job: int) -> list[dict]:
	"""아직 고르지 않은 후보들이에요 (만든 순서, 200개까지)."""
	with connect() as conn:
		return conn.execute(
			'SELECT id, messages, answers FROM lm_pair_draft'
			' WHERE job = %s AND vote IS NULL ORDER BY id LIMIT 200',
			(job,),
		).fetchall()


class PairPick(BaseModel):
	"""후보 하나 고르기: 고른 답 번호(후보의 원래 순서) · 결과 (pick · tie · bad)."""

	picked: int | None = Field(None, ge=0, le=1)
	outcome: Literal['pick', 'tie', 'bad'] = 'pick'


@router.post('/pair-drafts/{draft}/vote')
def pick_pair(draft: int, body: PairPick) -> dict:
	"""후보를 블라인드 투표로 남겨요. 선호 쌍 내보내기(/api/lm/votes/export)가 투표와 같이 내보내요.

	Raises:
		LookupError: 없거나 이미 고른 후보일 때.
	"""
	with connect() as conn:
		row = conn.execute(
			'SELECT messages, answers FROM lm_pair_draft WHERE id = %s AND vote IS NULL', (draft,)
		).fetchone()
	if row is None:
		raise LookupError(t(f'고를 후보 {draft} 이 없어요', f'No open candidate {draft}'))
	made = vote(VoteInput.model_validate({**row, 'picked': body.picked, 'outcome': body.outcome}))
	with connect() as conn:
		conn.execute('UPDATE lm_pair_draft SET vote = %s WHERE id = %s', (made['id'], draft))
	return made
