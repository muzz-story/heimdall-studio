"""/api/lm/bench: 공개 모델 비교 (구조 · 이 PC 판정 · 공개 벤치마크 점수 리더보드).

구조는 Hugging Face 의 모델 정보 · config.json 만 받아 읽어요 (가중치는 안 받아요). 벤치마크 점수는
모델을 만든 곳이 모델 카드(README.md)에 적은 표에서 사람이 열을 확인해 가져오거나, 리더보드 ·
논문에서 출처 주소와 같이 옮겨 적어요. 확인 없이 저장하지 않아서 지어낸 숫자가 없어요.
"""

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Final

from fastapi import APIRouter
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError
from pydantic import BaseModel, Field

from heimdall.core.i18n import t
from heimdall.studio.db import ACTOR, connect
from heimdall.studio.jobs import LmBenchEvalInput, enqueue
from heimdall.studio.lm_store import inside_file
from heimdall.studio.settings import key_env

router = APIRouter(prefix='/api/lm/bench')

REPO: Final = r'^[\w-][\w.-]{0,95}/[\w-][\w.-]{0,95}$'
"""Hugging Face 모델 이름 (조직/이름)."""


class ModelName(BaseModel):
	"""비교에 더할 모델이에요."""

	name: str = Field(pattern=REPO)


class ScoreInput(BaseModel):
	"""옮겨 적는 공개 벤치마크 점수 하나예요. 출처 주소가 꼭 있어야 해요."""

	model: str = Field(pattern=REPO)
	benchmark: str = Field(min_length=1, max_length=80)
	score: float = Field(ge=-1e6, le=1e6)
	source: str = Field(pattern=r'^https://\S{4,500}$')
	note: str = Field(default='', max_length=200)


class AliasInput(BaseModel):
	"""같은 벤치마크로 묶을 이름이에요 (name 을 canonical 로 봐요)."""

	name: str = Field(min_length=1, max_length=80)
	canonical: str = Field(min_length=1, max_length=80)


def bench_key(name: str) -> str:
	"""이름을 견줄 열쇠예요 (웹의 benchKey 와 같아요: 대소문자 · 띄어쓰기만 다른 이름은 같아요)."""
	return ' '.join(name.lower().split())


class ScoreBatch(BaseModel):
	"""모델 카드 표에서 확인한 점수 묶음이에요 (한 번에 저장해요)."""

	scores: list[ScoreInput] = Field(min_length=1, max_length=300)


MAX_TABLES: Final = 40
MAX_ROWS: Final = 120
MAX_COLUMNS: Final = 16
_LINK = re.compile(r'\[([^\]]*)\](?:\([^)]*\)|\[[^\]]*\])')
_SEPARATOR = re.compile(r'^:?-{2,}:?$')


def _cell(text: str) -> str:
	"""표 칸 하나의 마크다운을 걷어요 (링크 · 굵게 · 역슬래시 · 줄바꿈 태그)."""
	text = _LINK.sub(r'\1', text)
	text = re.sub(r'<br\s*/?>', ' ', text, flags=re.IGNORECASE)
	text = re.sub(r'\\(.)', r'\1', text)
	return ' '.join(text.replace('**', '').replace('__', '').split())


def _cells(line: str) -> list[str]:
	"""표 한 줄을 칸으로 나눠요 (앞뒤 | 는 떼고, 역슬래시 붙은 | 는 칸 나누기가 아니에요)."""
	body = line.strip().removeprefix('|').removesuffix('|')
	return [_cell(part) for part in re.split(r'(?<!\\)\|', body)][:MAX_COLUMNS]


def _title(lines: list[str]) -> str:
	"""표 바로 위의 제목(# 줄 · 굵은 줄)이에요. 없으면 빈 글이에요."""
	for line in reversed(lines[-6:]):
		text = line.strip()
		if text.startswith('#') or (text.startswith('**') and text.endswith('**')):
			return _cell(text.lstrip('#'))[:80]
	return ''


def card_tables(markdown: str) -> list[dict]:
	"""모델 카드 마크다운에서 표만 꺼내요 (제목 · 머리 줄 · 칸).

	두 번째 줄이 --- 구분 줄인 것만 표로 봐요. 큰 카드도 화면이 버티게 표 · 줄 · 칸 수를 잘라요.

	Args:
		markdown: README.md 글.

	Returns:
		표마다 {'title', 'headers', 'rows'} 예요.
	"""
	lines = markdown.splitlines()
	tables: list[dict] = []
	start = 0
	while start < len(lines) and len(tables) < MAX_TABLES:
		end = start
		while end < len(lines) and lines[end].strip().startswith('|'):
			end += 1
		block = lines[start:end]
		if len(block) > 2 and all(
			_SEPARATOR.match(cell.replace(' ', '')) for cell in _cells(block[1])
		):
			rows = [_cells(line) for line in block[2 : 2 + MAX_ROWS]]
			tables.append(
				{'title': _title(lines[:start]), 'headers': _cells(block[0]), 'rows': rows}
			)
		start = max(end, start + 1)
	return tables


def _text_config(config: dict) -> dict:
	"""VLM 은 언어 쪽 설정이 text_config 안에 있어요."""
	return config.get('text_config') or config


def _first(config: dict, *names: str) -> object:
	"""모델마다 다른 이름 중 먼저 있는 값이에요 (예: num_experts · num_local_experts)."""
	return next((config[name] for name in names if config.get(name) is not None), None)


def _shape(config: dict) -> dict:
	"""config.json 에서 비교할 구조 값만 꺼내요."""
	text = _text_config(config)
	return {
		'model_type': config.get('model_type'),
		'vision': 'vision_config' in config,
		'layers': _first(text, 'num_hidden_layers', 'n_layer'),
		'hidden': _first(text, 'hidden_size', 'n_embd'),
		'heads': _first(text, 'num_attention_heads', 'n_head'),
		'kv_heads': _first(text, 'num_key_value_heads'),
		'context': _first(text, 'max_position_embeddings', 'n_positions'),
		'vocab': _first(text, 'vocab_size'),
		'experts': _first(text, 'num_experts', 'num_local_experts', 'n_routed_experts'),
		'experts_per_token': _first(text, 'num_experts_per_tok', 'moe_topk'),
	}


def _config(name: str, token: str | None) -> dict | None:
	"""config.json 이에요. 승인이 필요한 모델에 토큰이 없으면 None 이에요."""
	try:
		path = hf_hub_download(name, 'config.json', token=token)
	except GatedRepoError:
		return None
	return json.loads(Path(path).read_text(encoding='utf-8'))


@lru_cache(maxsize=64)
def _spec(name: str, token: str | None) -> dict:
	"""모델 하나의 비교 값이에요. 같은 이름은 API 프로세스가 도는 동안 다시 묻지 않아요.

	shortcut: 프로세스가 도는 동안은 캐시라 모델 카드가 바뀌어도 옛 값이에요,
	오래 띄워 두면 API 를 다시 띄워요.

	Raises:
		LookupError: 그런 모델이 없을 때.
	"""
	try:
		info = HfApi().model_info(name, files_metadata=True, token=token)
	except RepositoryNotFoundError as error:
		raise LookupError(
			t(f'Hugging Face 에 {name} 모델이 없어요', f'No model named {name} on Hugging Face')
		) from error
	card = info.card_data.to_dict() if info.card_data else {}
	weights = [
		file.size or 0 for file in info.siblings or [] if file.rfilename.endswith('.safetensors')
	]
	config = _config(name, token)
	return {
		'name': name,
		'author': info.author or name.split('/')[0],
		'created': info.created_at.isoformat() if info.created_at else None,
		'license': card.get('license'),
		'gated': bool(info.gated),
		'pipeline': info.pipeline_tag,
		'downloads': info.downloads,
		'params': info.safetensors.total if info.safetensors else None,
		'bytes': sum(weights) or None,
		'config': config is not None,
		**_shape(config or {}),
	}


def _ram_gb() -> float:
	"""이 PC(WSL 이면 WSL 에 준) 메모리예요. CPU 로 GGUF 채팅이 되는지 판정에 써요."""
	return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9


@router.get('')
def bench() -> dict:
	"""비교에 더한 모델 · 적어 둔 점수 · 묶은 이름 · 이 PC 에서 재는 작업 · 이 PC 메모리예요."""
	with connect() as conn:
		models = conn.execute('SELECT name FROM lm_bench_model ORDER BY created').fetchall()
		scores = conn.execute(
			'SELECT id, model, benchmark, score, source, note, created_by, created'
			' FROM lm_bench_score ORDER BY benchmark, model, id'
		).fetchall()
		aliases = conn.execute(
			'SELECT name, canonical FROM lm_bench_alias ORDER BY name'
		).fetchall()
		jobs = conn.execute(
			'SELECT id, status, input, error, created FROM job'
			" WHERE kind = 'lm_bench_eval' ORDER BY id DESC LIMIT 10"
		).fetchall()
	return {
		'models': [row['name'] for row in models],
		'scores': scores,
		'aliases': {row['name']: row['canonical'] for row in aliases},
		'jobs': jobs,
		'ram_gb': _ram_gb(),
	}


@router.post('/measure')
def measure(body: LmBenchEvalInput) -> dict:
	"""공개 모델을 이 PC 에서 평가 대화로 재는 GPU 작업을 줄 세워요.

	Raises:
		PermissionError: 대화 파일이 데이터 폴더 밖일 때.
		LookupError: 대화 파일이 없을 때.
	"""
	inside_file(body.data)
	with connect() as conn:
		return {'job': enqueue(conn, 'lm_bench_eval', body)}


@router.post('/aliases')
def add_alias(body: AliasInput) -> dict:
	"""벤치마크 이름 하나를 다른 이름과 같은 것으로 묶어요 (리더보드가 한 줄로 봐요).

	Raises:
		ValueError: 자기 자신과 묶을 때.
	"""
	name = bench_key(body.name)
	if name == bench_key(body.canonical):
		raise ValueError(t('다른 이름과 묶어요', 'Pick a different name'))
	with connect() as conn:
		conn.execute(
			'INSERT INTO lm_bench_alias (name, canonical) VALUES (%s, %s)'
			' ON CONFLICT (name) DO UPDATE SET canonical = EXCLUDED.canonical',
			(name, body.canonical.strip()),
		)
	return {'name': name}


@router.delete('/aliases')
def remove_alias(name: str) -> dict:
	"""묶은 이름을 풀어요."""
	with connect() as conn:
		gone = conn.execute(
			'DELETE FROM lm_bench_alias WHERE name = %s', (bench_key(name),)
		).rowcount
	return {'removed': gone}


@router.get('/spec')
def spec(name: str) -> dict:
	"""모델 하나의 구조 · 라이선스 · 크기예요 (Hugging Face 에서 읽어요).

	Raises:
		ValueError: 이름 모양이 틀렸을 때.
		LookupError: 그런 모델이 없을 때.
	"""
	ModelName(name=name)
	return _spec(name, key_env().get('HF_TOKEN'))


@router.get('/card')
def card(name: str) -> dict:
	"""모델 카드(README.md)의 표들이에요. 승인 모델에 토큰이 없으면 gated 예요.

	Raises:
		ValueError: 이름 모양이 틀렸을 때.
		LookupError: 그런 모델이나 모델 카드가 없을 때.
	"""
	ModelName(name=name)
	try:
		path = hf_hub_download(name, 'README.md', token=key_env().get('HF_TOKEN'))
	except GatedRepoError:
		return {'gated': True, 'tables': []}
	except (RepositoryNotFoundError, EntryNotFoundError) as error:
		raise LookupError(
			t(f'{name} 의 모델 카드가 없어요', f'{name} has no model card')
		) from error
	return {'gated': False, 'tables': card_tables(Path(path).read_text(encoding='utf-8'))}


@router.post('/models')
def add_model(body: ModelName) -> dict:
	"""비교할 모델을 더해요. Hugging Face 에 있는지 먼저 확인해요.

	Raises:
		LookupError: 그런 모델이 없을 때.
	"""
	found = _spec(body.name, key_env().get('HF_TOKEN'))
	with connect() as conn:
		conn.execute(
			'INSERT INTO lm_bench_model (name) VALUES (%s) ON CONFLICT DO NOTHING', (body.name,)
		)
	return found


@router.delete('/models')
def remove_model(name: str) -> dict:
	"""더한 모델을 비교에서 빼요. 적어 둔 점수는 남겨요."""
	with connect() as conn:
		gone = conn.execute('DELETE FROM lm_bench_model WHERE name = %s', (name,)).rowcount
	return {'removed': gone}


@router.post('/scores')
def add_score(body: ScoreInput) -> dict:
	"""공개 벤치마크 점수 하나를 출처와 같이 적어요."""
	with connect() as conn:
		row = conn.execute(
			'INSERT INTO lm_bench_score (model, benchmark, score, source, note, created_by)'
			' VALUES (%s, %s, %s, %s, %s, %s) RETURNING id',
			(body.model, body.benchmark.strip(), body.score, body.source, body.note, ACTOR.get()),
		).fetchone()
	assert row is not None
	return {'id': row['id']}


@router.post('/scores/batch')
def add_scores(body: ScoreBatch) -> dict:
	"""확인한 점수 여럿을 한 번에 적어요 (하나라도 틀리면 하나도 안 적어요)."""
	rows = [
		(score.model, score.benchmark.strip(), score.score, score.source, score.note, ACTOR.get())
		for score in body.scores
	]
	with connect() as conn, conn.cursor() as cursor:
		cursor.executemany(
			'INSERT INTO lm_bench_score (model, benchmark, score, source, note, created_by)'
			' VALUES (%s, %s, %s, %s, %s, %s)',
			rows,
		)
	return {'added': len(rows)}


@router.delete('/scores/{score}')
def remove_score(score: int) -> dict:
	"""적어 둔 점수 하나를 지워요.

	Raises:
		LookupError: 그런 점수가 없을 때.
	"""
	with connect() as conn:
		gone = conn.execute('DELETE FROM lm_bench_score WHERE id = %s', (score,)).rowcount
	if not gone:
		raise LookupError(t(f'점수 {score} 이 없어요', f'No score {score}'))
	return {'removed': gone}
