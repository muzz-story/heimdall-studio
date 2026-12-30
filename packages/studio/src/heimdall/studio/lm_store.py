"""스튜디오 API 의 LM 데이터 · 학습 기록 · 모델 저장소.

- 데이터(4단계): 대화 파일 올리기 · 살펴보기(형식 · 토큰 길이 · 모델이 보는 글,
  `heimdall-lm check`) ·
  학습 모양으로 바꾸고 평가용 떼어 두기 (lm/sft/<이름>/train.jsonl · eval.jsonl, 만든 뒤 안 고쳐요).
- 학습 기록: 모든 run 의 마지막 손실 · 진행 줄 (손실 겹쳐 보기).
- 모델 저장소: 내가 만든 모델(끝난 run) · 받아 둔 언어 모델(Hugging Face 캐시, STT 모델은 빼요) ·
  안 쓰는 베이스 지우기.
"""

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Final

from fastapi import APIRouter, Depends, UploadFile
from huggingface_hub import CachedRepoInfo, scan_cache_dir
from huggingface_hub.utils import CacheNotFound
from pydantic import BaseModel, Field

from heimdall.core.config import data_path
from heimdall.core.i18n import t
from heimdall.lm.formats import (
	Chat,
	Format,
	convert,
	image_value,
	read_pairs,
	read_records,
	split,
	write_chats,
)
from heimdall.studio.auth import require_admin
from heimdall.studio.db import connect
from heimdall.studio.jobs import HUB_MODEL, LM, enqueue, lm_experiment_dir

router = APIRouter(prefix='/api/lm')
"""LM 데이터 · 기록 · 모델 엔드포인트 묶음."""

UPLOADS: Final = 'lm/sft/uploads'
"""올린 대화 파일 폴더 (데이터 폴더 기준)."""

NAME: Final = re.compile(r'^[\w.-]{1,60}$')
"""만들 데이터 · 올릴 파일 이름 (한글 됨, 경로 구분자 안 됨)."""

POINTS: Final = 400
"""손실 겹쳐 보기에 run 마다 보낼 최대 점 수."""


def inside_file(path: str) -> Path:
	"""데이터 폴더 안 파일이에요.

	Raises:
		PermissionError: 데이터 폴더 밖을 가리킬 때.
		LookupError: 파일이 없을 때.
	"""
	full = data_path(path).resolve()
	if not full.is_relative_to(data_path('.').resolve()):
		raise PermissionError(
			t(f'데이터 폴더 밖 경로예요: {path}', f'Outside the data folder: {path}')
		)
	if not full.is_file():
		raise LookupError(t(f'파일이 없어요: {path}', f'No such file: {path}'))
	return full


def folder_name(name: str) -> str:
	"""파일 · 폴더 이름을 검사해요.

	Raises:
		ValueError: 글자 · 숫자 · . _ - 밖의 글자가 있을 때.
	"""
	if not NAME.match(name) or name.startswith('.'):
		raise ValueError(
			t(
				'이름은 글자 · 숫자 · . _ - 로 60자까지예요',
				'Names use letters, digits, . _ - (60 max)',
			)
		)
	return name


def save_upload(file: UploadFile, folder: str, suffixes: tuple[str, ...]) -> str:
	"""올린 파일을 데이터 폴더의 folder 아래에 그대로 써요. 같은 이름이 있으면 멈춰요.

	Returns:
		데이터 폴더 기준 경로.

	Raises:
		ValueError: 확장자 · 이름이 틀렸거나 같은 이름이 있을 때.
	"""
	name = folder_name(Path(file.filename or '').name)
	if Path(name).suffix not in suffixes:
		listed = ' · '.join(suffixes)
		raise ValueError(t(f'{listed} 파일만 올려요', f'Only {listed} files'))
	path = data_path(folder) / name
	path.parent.mkdir(parents=True, exist_ok=True)
	try:
		with path.open('xb') as out:
			shutil.copyfileobj(file.file, out)
	except FileExistsError as e:
		raise ValueError(t(f'이미 있는 이름이에요: {name}', f'Name already used: {name}')) from e
	return f'{folder}/{name}'


@router.post('/data/upload')
def upload(file: UploadFile) -> dict:
	"""대화 파일(.jsonl · .json · .csv)을 lm/sft/uploads/ 에 올려요. 같은 이름이 있으면 멈춰요."""
	return {'path': save_upload(file, UPLOADS, ('.jsonl', '.json', '.csv'))}


PAIRS: Final = 'lm/dpo/uploads'
"""올린 선호 쌍 파일 폴더 (데이터 폴더 기준). DPO 실험의 데이터 목록에 보여요."""


@router.post('/data/pairs')
def upload_pairs(file: UploadFile) -> dict:
	"""선호 쌍 파일(.jsonl)을 lm/dpo/uploads/ 에 올리고 읽어 봐요. 틀린 파일은 지워요.

	Raises:
		ValueError: 이름 · 확장자가 틀렸거나, 같은 이름이 있거나, 선호 쌍 모양이 아닐 때.
	"""
	name = save_upload(file, PAIRS, ('.jsonl',))
	try:
		pairs = read_pairs(data_path(name))
	except (ValueError, AttributeError, TypeError) as error:
		data_path(name).unlink()
		raise ValueError(
			t(f'선호 쌍 파일이 아니에요: {error}', f'Not a preference pair file: {error}')
		) from error
	if not pairs:
		data_path(name).unlink()
		raise ValueError(t('선호 쌍이 하나도 없어요', 'No preference pairs in the file'))
	return {'path': name, 'count': len(pairs)}


@router.get('/data/files')
def data_files() -> list[str]:
	"""고를 수 있는 대화 파일이에요 (lm/sft 아래 .jsonl · .json · 올린 .csv, 데이터 폴더 기준)."""
	root = data_path('lm/sft')
	files = [*root.rglob('*.jsonl'), *root.rglob('*.json'), *data_path(UPLOADS).glob('*.csv')]
	return sorted(str(path.relative_to(data_path('.'))) for path in files)


class CheckRequest(BaseModel):
	"""살펴볼 대화 파일."""

	path: str = Field(max_length=500)
	base: str = Field('Qwen/Qwen3-0.6B', max_length=200)
	context: int = Field(1024, ge=16, le=32768)
	format: Format | None = None
	columns: dict[str, str] | None = None


@router.post('/data/check')
def check(body: CheckRequest) -> dict:
	"""대화 파일의 형식 · 개수 · 토큰 길이 · 잘리는 대화 · 모델이 보는 글이에요.

	토크나이저만 받아요 (모델 가중치는 안 받아요).

	Raises:
		PermissionError: 베이스가 Hugging Face 이름 · 데이터 폴더 안이 아닐 때.
		ValueError: 파일을 읽지 못했을 때 (학습 코어가 알려준 이유).
	"""
	path = inside_file(body.path)
	if not HUB_MODEL.match(body.base):
		inside_file(str(Path(body.base) / 'config.json'))
	form = ['--format', body.format] if body.format else []
	if body.columns:
		form += ['--columns', json.dumps(body.columns, ensure_ascii=False)]
	argv = [*LM, 'check', str(path), '--base', body.base, '--context', str(body.context), *form]
	done = subprocess.run(argv, capture_output=True, text=True, encoding='utf-8', timeout=600)
	lines = done.stdout.strip().splitlines()
	result = json.loads(lines[-1]) if lines else {'error': done.stderr[-500:]}
	if 'error' in result:
		raise ValueError(str(result['error']))
	return result


class PrepareRequest(BaseModel):
	"""학습 데이터 만들기.

	Attributes:
		path: 원본 대화 파일 (데이터 폴더 기준).
		format: 원본 형식.
		columns: columns 형식일 때 고른 질문 · 답 · system 열.
		name: 만들 폴더 이름 (lm/sft/<이름>/).
		eval_share: 평가용으로 떼어 둘 비율 (0 = 안 떼요).
	"""

	path: str = Field(max_length=500)
	format: Format
	columns: dict[str, str] | None = None
	name: str
	eval_share: float = Field(default=0.1, ge=0, le=0.5)


@router.post('/data/prepare')
def prepare(body: PrepareRequest) -> dict:
	"""원본을 학습 모양으로 바꾸고 평가용을 떼어 lm/sft/<이름>/ 에 써요. 있는 이름이면 멈춰요.

	Raises:
		ValueError: 이름이 틀렸거나 있거나, 바꿀 수 있는 대화가 없을 때.
	"""
	chats, skipped = convert(read_records(inside_file(body.path)), body.format, body.columns)
	return write_dataset(body.name, chats, body.eval_share) | {'skipped': skipped}


def write_dataset(name: str, chats: list[Chat], eval_share: float) -> dict:
	"""대화들을 평가용을 떼어 lm/sft/<이름>/train.jsonl · eval.jsonl 로 써요. 있는 이름이면 멈춰요.

	Returns:
		학습 · 평가 파일 경로와 대화 수.

	Raises:
		ValueError: 이름이 틀렸거나 있거나, 대화가 없을 때.
	"""
	folder = data_path('lm/sft') / folder_name(name)
	if not chats:
		raise ValueError(t('학습에 쓸 수 있는 대화가 없어요', 'No usable chats in this file'))
	try:
		folder.mkdir(parents=True)
	except FileExistsError as e:
		raise ValueError(t(f'이미 있는 이름이에요: {name}', f'Name already used: {name}')) from e
	train, held = split(chats, eval_share)
	write_chats(folder / 'train.jsonl', train)
	result: dict[str, object] = {
		'train': f'lm/sft/{name}/train.jsonl',
		'train_count': len(train),
	}
	if held:
		write_chats(folder / 'eval.jsonl', held)
		result |= {'eval': f'lm/sft/{name}/eval.jsonl', 'eval_count': len(held)}
	return result


class TokenizeRequest(BaseModel):
	"""글을 토크나이저마다 쪼개 보기.

	Attributes:
		text: 쪼갤 글.
		tokenizers: tokenizer.json (데이터 폴더 기준) 이나 Hugging Face 모델 이름, 3개까지.
	"""

	text: str = Field(min_length=1, max_length=2000)
	tokenizers: list[str] = Field(min_length=1, max_length=3)


@router.post('/tokenize')
def tokenize(body: TokenizeRequest) -> list[dict]:
	"""토크나이저마다 글을 어떻게 쪼개는지예요 (조각 · 토큰 수 · 어휘 크기, 처음엔 받아요).

	Raises:
		PermissionError: .json 이 데이터 폴더 밖일 때.
		ValueError: Hugging Face 이름도 .json 도 아니거나, 쪼개지 못했을 때.
	"""
	for name in body.tokenizers:
		if name.endswith('.json'):
			inside_file(name)
		elif not HUB_MODEL.match(name):
			raise ValueError(t(f'토크나이저를 알 수 없어요: {name}', f'Unknown tokenizer: {name}'))
	argv = [*LM, 'pieces', *body.tokenizers]
	done = subprocess.run(
		argv, input=body.text, capture_output=True, text=True, encoding='utf-8', timeout=300
	)
	lines = done.stdout.strip().splitlines()
	result = json.loads(lines[-1]) if lines else {'error': done.stderr[-500:]}
	if isinstance(result, dict):
		raise ValueError(str(result.get('error')))
	return result


GRPO: Final = 'lm/grpo'
"""GRPO 문제 폴더 (데이터 폴더 기준)."""


@router.get('/data/columns')
def columns(path: str) -> dict:
	"""받은 원본 파일의 줄 수와 첫 줄의 열 이름 · 값이에요 (GRPO 문제 열 고르기용).

	Raises:
		PermissionError: 고를 수 있는 파일이 아닐 때.
	"""
	rows = _rows(inside_file(path))
	first = rows[0] if rows else {}
	return {
		'count': len(rows),
		'keys': list(first),
		'first': {k: str(v)[:300] for k, v in first.items()},
	}


class ProblemsRequest(BaseModel):
	"""받은 원본 파일에서 GRPO 문제 만들기.

	Attributes:
		path: 원본 파일 (lm/sft/uploads 아래 .jsonl).
		question: 질문 열.
		answer: 정답 열 (GSM8K 처럼 "풀이 … #### 72" 면 #### 뒤로 채점해요).
		name: 만들 폴더 이름 (lm/grpo/<이름>/).
		eval_share: 평가로 떼어 둘 비율.
		image: 이미지 열 (이미지 학습 VLM 용, 받을 때 파일로 푼 경로). 고르면 이미지 없는 줄은 빼요.
	"""

	path: str = Field(max_length=500)
	question: str = Field(max_length=200)
	answer: str = Field(max_length=200)
	image: str | None = Field(default=None, max_length=200)
	name: str
	eval_share: float = Field(default=0.1, ge=0, le=0.5)


def _problem(row: dict, body: ProblemsRequest) -> dict | None:
	"""받은 줄 하나의 GRPO 문제예요.

	빈 칸이거나, 이미지 열을 골랐는데 데이터 폴더 안 이미지 파일이 없으면 None 이에요.
	"""
	question = str(row.get(body.question) or '').strip()
	answer = str(row.get(body.answer) or '').strip()
	if not (question and answer):
		return None
	if not body.image:
		return {'question': question, 'answer': answer}
	image = image_value(row.get(body.image))  # 목록 열이면 경로 목록
	if image is None:
		return None
	try:
		for path in [image] if isinstance(image, str) else image:
			inside_file(path)
	except (PermissionError, LookupError):
		return None
	return {'prompt': [{'role': 'user', 'content': question, 'image': image}], 'answer': answer}


@router.post('/grpo/import')
def import_problems(body: ProblemsRequest) -> dict:
	"""받은 줄에서 질문 · 정답 열만 뽑아 GRPO 문제 파일(train · eval)로 써요. 빈 칸 줄은 빼요.

	Raises:
		ValueError: 이름이 틀렸거나 이미 있거나, 쓸 문제가 하나도 없을 때.
	"""
	rows = _rows(inside_file(body.path))
	problems = [problem for row in rows if (problem := _problem(row, body))]
	if not problems:
		raise ValueError(
			t('질문 · 정답이 다 있는 줄이 없어요', 'No rows have both a question and an answer')
		)
	folder = data_path(GRPO) / folder_name(body.name)
	try:
		folder.mkdir(parents=True)
	except FileExistsError as e:
		raise ValueError(
			t(f'이미 있는 이름이에요: {body.name}', f'Name already used: {body.name}')
		) from e
	train, held = split(problems, body.eval_share)
	result: dict[str, object] = {'skipped': len(rows) - len(problems)}
	for part, items in (('train', train), ('eval', held)):
		if items:
			lines = [json.dumps(item, ensure_ascii=False) for item in items]
			(folder / f'{part}.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
			result |= {part: f'{GRPO}/{body.name}/{part}.jsonl', f'{part}_count': len(items)}
	return result


class FetchRequest(BaseModel):
	"""Hugging Face 데이터셋 받기 (줄을 lm/sft/uploads/<이름>.jsonl 로)."""

	repo: str = Field(pattern=HUB_MODEL.pattern)
	split: str = Field(default='train', pattern=r'^[\w.-]{1,40}$')
	subset: str | None = Field(default=None, pattern=r'^[\w.-]{1,60}$')
	limit: int = Field(default=5000, ge=1, le=200_000)
	name: str


@router.post('/data/fetch')
def fetch(body: FetchRequest) -> dict:
	"""데이터셋 받기를 줄 세워요 (CPU 작업). 받은 뒤 살펴보기 · 열 고르기로 학습 데이터를 만들어요.

	Raises:
		ValueError: 이름이 틀렸거나 같은 이름의 파일이 있을 때.
	"""
	if (data_path(UPLOADS) / f'{folder_name(body.name)}.jsonl').exists():
		raise ValueError(t(f'이미 있는 이름이에요: {body.name}', f'Name already used: {body.name}'))
	with connect() as conn:
		job = enqueue(conn, 'lm_fetch', body.model_dump())
	return {'job': job, 'path': f'{UPLOADS}/{body.name}.jsonl'}


def _rows(path: Path) -> list[dict]:
	"""jsonl 줄들이에요. 없으면 빈 목록이에요."""
	if not path.exists():
		return []
	lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
	return [json.loads(line) for line in lines if line.strip()]


def _run_folder(experiment: int, seed: int) -> Path:
	"""run 폴더예요."""
	return lm_experiment_dir(experiment) / 'runs' / f'seed-{seed}'


@router.get('/runs')
def runs() -> list[dict]:
	"""모든 LM run 이에요 (최근 실험부터): 설정 · 상태 · 마지막 학습 손실 · 평가 손실 · 속도.

	속도(tokens_per_s)는 진행 줄들의 가운데 값이에요. 화면이 같은 베이스 · 방식의 새 학습 시간을
	어림해요.
	"""
	with connect() as conn:
		rows = conn.execute(
			'SELECT r.experiment, r.seed, r.status, r.final, e.kind, e.note, e.config, e.created'
			' FROM lm_run r JOIN lm_experiment e ON e.id = r.experiment'
			' ORDER BY r.experiment DESC, r.seed'
		).fetchall()
	for row in rows:
		folder = _run_folder(row['experiment'], row['seed'])
		metrics = _rows(folder / 'metrics.jsonl')
		evals = [
			s['val_loss'] for s in _rows(folder / 'samples.jsonl') if s.get('val_loss') is not None
		]
		speeds = sorted(m['tokens_per_s'] for m in metrics if m.get('tokens_per_s'))
		row |= {
			'tokens_per_s': speeds[len(speeds) // 2] if speeds else None,
			'loss': metrics[-1].get('loss') if metrics else None,
			'steps': metrics[-1].get('of') if metrics else None,
			'val_loss': evals[-1] if evals else None,
		}
	return rows


@router.get('/experiments/{experiment}/runs/{seed}/metrics')
def metrics(experiment: int, seed: int) -> list[dict]:
	"""run 의 학습 손실 (step · loss) 이에요. 많으면 고르게 POINTS 개로 줄여요 (마지막은 남겨요)."""
	rows = [r for r in _rows(_run_folder(experiment, seed) / 'metrics.jsonl') if 'loss' in r]
	every = max(1, -(-len(rows) // POINTS))
	kept = rows[::every] + ([rows[-1]] if rows and (len(rows) - 1) % every else [])
	return [{'step': r['step'], 'loss': r['loss']} for r in kept]


def checkpoint_steps(run: Path) -> list[int]:
	"""run 폴더에 남은 체크포인트 스텝들이에요 (작은 것부터). 내보낼 때 final 대신 골라요."""
	folders = (run / 'checkpoints').glob('step-*')
	return sorted(int(path.name[5:]) for path in folders if path.name[5:].isdigit())


def _bytes(path: Path) -> int:
	"""폴더 · 파일 크기예요 (링크가 가리키는 파일은 한 번만)."""
	if path.is_file():
		return path.stat().st_size
	return sum(f.stat().st_size for f in path.rglob('*') if f.is_file() and not f.is_symlink())


def _is_lm(repo: CachedRepoInfo) -> bool:
	"""글을 이어 쓰는 언어 모델이에요 (config.json 의 architectures 가 ...ForCausalLM).

	STT 의 Whisper · 화자 분리 모델도 같은 캐시에 있어서, LM 화면에서 지우지 않게 걸러요.
	"""
	for revision in repo.revisions:
		config = Path(revision.snapshot_path) / 'config.json'
		if config.is_file():
			names = json.loads(config.read_text(encoding='utf-8')).get('architectures') or []
			return any(str(name).endswith('ForCausalLM') for name in names)
	return False


def lm_cache() -> list[CachedRepoInfo]:
	"""Hugging Face 캐시 안의 언어 모델들이에요 (이름 순)."""
	try:
		cache = scan_cache_dir()
	except CacheNotFound:  # 아직 아무 모델도 받지 않았어요
		return []
	repos = [repo for repo in cache.repos if repo.repo_type == 'model' and _is_lm(repo)]
	return sorted(repos, key=lambda repo: repo.repo_id)


BASES_S: Final = 30.0
"""받아 둔 베이스 모델 목록을 다시 훑는 간격(초). 캐시 전체를 훑어서 무거워요."""

_bases_seen: tuple[float, list[dict]] = (0.0, [])


def _bases() -> list[dict]:
	"""Hugging Face 캐시에 받아 둔 언어 모델이에요 (BASES_S 동안 기억해요)."""
	global _bases_seen
	at, bases = _bases_seen
	if time.monotonic() - at > BASES_S:
		bases = [
			{'name': repo.repo_id, 'bytes': repo.size_on_disk, 'last_used': repo.last_accessed}
			for repo in lm_cache()
		]
		_bases_seen = (time.monotonic(), bases)
	return bases


@router.get('/models')
def models() -> dict:
	"""내 모델(끝난 run 의 final · 남은 체크포인트) · 받아 둔 베이스 모델 · 베이스별 실험 수예요.

	내 모델에는 계보(데이터 레시피 → 학습 데이터 → 베이스 · 시작 어댑터 → 실험 · 시드)를 그릴 값이
	같이 와요.
	"""
	with connect() as conn:
		mine = conn.execute(
			'SELECT r.experiment, r.seed, r.final, e.kind, e.note, e.created,'
			" e.config->>'base' AS base, e.config->>'method' AS method,"
			" e.config->>'train' AS train, e.config->>'dataset' AS dataset,"
			" e.config->>'objective' AS objective, e.config->>'adapter' AS adapter,"
			" (SELECT p.name FROM lm_recipe p WHERE p.saved = e.config->>'train'"
			'  ORDER BY p.id DESC LIMIT 1) AS recipe'
			" FROM lm_run r JOIN lm_experiment e ON e.id = r.experiment WHERE r.status = 'done'"
			' AND r.final IS NOT NULL ORDER BY r.experiment DESC, r.seed'
		).fetchall()
		used = conn.execute(
			"SELECT config->>'base' AS base, count(*) AS n FROM lm_experiment WHERE kind = 'sft'"
			' GROUP BY 1'
		).fetchall()
	counts = {row['base']: row['n'] for row in used}
	for row in mine:
		final = data_path(row['final'])
		row['bytes'] = _bytes(final) if final.exists() else None
		row['checkpoints'] = checkpoint_steps(final.parent)
	bases = [{**base, 'used_by': counts.get(base['name'], 0)} for base in _bases()]
	return {'mine': mine, 'bases': bases}


@router.delete('/models/base', dependencies=[Depends(require_admin)])
def delete_base(name: str) -> dict:
	"""받아 둔 베이스 모델을 캐시에서 지워요 (관리자). 다시 쓰면 Hugging Face 에서 다시 받아요.

	Raises:
		LookupError: 캐시에 없거나 언어 모델이 아닐 때 (STT 모델은 여기서 안 지워요).
		ValueError: LM 학습이 대기 · 진행 중일 때 (그 학습이 쓰고 있을 수 있어요).
	"""
	with connect() as conn:
		busy = conn.execute(
			"SELECT 1 FROM job WHERE kind = 'lm_sft' AND status IN ('queued', 'running') LIMIT 1"
		).fetchone()
	if busy:
		raise ValueError(
			t('SFT 학습이 대기 · 진행 중이라 지금은 못 지워요', 'An SFT run is queued or running')
		)
	repo = next((repo for repo in lm_cache() if repo.repo_id == name), None)
	if repo is None:
		raise LookupError(t(f'받아 둔 모델이 아니에요: {name}', f'Not in the model cache: {name}'))
	# delete_revisions 는 해시로 캐시 전체를 찾아서, 폴더를 바로 지우는 쪽이 확실해요
	shutil.rmtree(repo.repo_path)
	global _bases_seen
	_bases_seen = (0.0, [])
	return {'deleted': name, 'bytes': repo.size_on_disk}
