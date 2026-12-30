"""작업(Job) 종류와 작업 큐.

화면의 실행 버튼은 모두 작업 하나를 줄 세워요. 워커가 작업을 꺼내 학습 코어 · 데이터 파이프라인
CLI 를 따로 된 프로세스로 실행해요. 큐는 pgmq 대신 job 테이블과 `FOR UPDATE SKIP LOCKED` 로
해요 (확장 설치 없이 숨김 시간 · 재시도를 같은 방식으로 얻어요).

상태: queued → running → done | failed | canceled. 워커가 heartbeat 를 STALE 동안 못 남기면
죽은 것으로 보고 다른 워커가 다시 꺼내요 (최대 MAX_ATTEMPTS 번).
"""

import re
import sys
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Final, Literal, NamedTuple

import psycopg
import yaml
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from heimdall.core.config import data_path
from heimdall.core.i18n import t
from heimdall.studio.db import ACTOR, ADMIN, connect, note_job
from heimdall.studio.experiments import Name, experiment_dir
from heimdall.studio.settings import studio_language

STALE: Final = timedelta(seconds=60)
"""heartbeat 가 이만큼 끊기면 워커가 죽은 것으로 봐요."""

MAX_ATTEMPTS: Final = 3
"""한 작업을 꺼내 가는 최대 횟수. 넘으면 실패로 끝내요."""

CORE: Final = (sys.executable, '-m', 'heimdall.core')
"""학습 코어 CLI."""

DATA: Final = (sys.executable, '-m', 'heimdall.data')
"""데이터 파이프라인 CLI."""

STUDIO: Final = (sys.executable, '-m', 'heimdall.studio')
"""스튜디오 CLI (클라우드 패키지 묶기 · 결과 풀기)."""

LM: Final = (sys.executable, '-m', 'heimdall.lm')
"""언어 모델 학습 코어 CLI."""

HUB_MODEL: Final = re.compile(r'^\w[\w.-]*/\w[\w.-]*$')
"""허깅페이스 모델 이름 (사용자/이름). 점으로 시작하는 조각(..)은 안 돼요."""

Resource = Literal['cpu', 'gpu']
"""작업이 쓰는 자원. GPU 작업은 한 번에 하나만 돌아요 (VRAM 6GB)."""


class ImportInput(BaseModel):
	"""녹음 폴더 가져오기 (`heimdall-data import`)."""

	folder: str
	source: Name
	speaker: str = ''
	env: str = ''
	consent: bool = False


class ImportHfInput(BaseModel):
	"""허깅페이스 공개 데이터셋 가져오기 (`heimdall-data import-hf`)."""

	repo: str = Field(pattern=r'^[\w.-]+/[\w.-]+$')
	split: Name
	source: Name
	env: str = ''
	# 열 이름은 명령줄 인자로 넘어가요. - 로 시작하면 옵션으로 읽혀서 글자 · 숫자로 시작하게 해요
	text_column: str = Field('', pattern=r'^(\w[\w.-]*)?$', max_length=64)
	speaker_column: str = Field('', pattern=r'^(\w[\w.-]*)?$', max_length=64)
	max_files: int = Field(0, ge=0, le=100_000)
	"""앞에서 이만큼의 parquet 파일만 (0 이면 전부)."""


class DraftInput(BaseModel):
	"""new 클립에 AI 초안 달기 (`heimdall-data draft`)."""

	model: str | None = None
	batch_size: int = Field(8, ge=1)


class EvalsetInput(BaseModel):
	"""평가셋 버전 만들기 (`heimdall-data evalset`)."""

	name: Name
	test: float = Field(0.1, gt=0, lt=1)
	dev: float = Field(0.1, gt=0, lt=1)
	seed: int = 0
	general: list[Name] = Field(default_factory=list)
	longform_minutes: float = Field(30, gt=0)


class DatasetInput(BaseModel):
	"""데이터셋 버전 만들기 (`heimdall-data dataset`)."""

	name: Name
	evalset: Name


class BenchInput(BaseModel):
	"""20스텝만 돌려 예상 시간 · VRAM 재기 (`heimdall bench`)."""

	experiment: int
	seed: int = 1


class TrainInput(BaseModel):
	"""실험 하나를 시드 하나로 학습 (`heimdall train`).

	batch_size · grad_accum 은 GPU 메모리가 모자라 다시 돌 때만 워커가 채워요.
	"""

	experiment: int
	seed: int = 1
	resume: bool = False
	batch_size: int | None = Field(None, ge=1)
	grad_accum: int | None = Field(None, ge=1)


class LmTrainInput(BaseModel):
	"""LM 실험 하나를 시드 하나로 학습 (`heimdall-lm pretrain` · `sft`).

	batch_size · grad_accum 은 GPU 메모리가 모자라 다시 돌 때만 워커가 채워요.
	"""

	experiment: int
	seed: int = 1
	resume: bool = False
	batch_size: int | None = Field(default=None, ge=1)
	grad_accum: int | None = Field(default=None, ge=1)


class LmFetchInput(BaseModel):
	"""Hugging Face 데이터셋 줄을 대화 원본으로 받기 (`heimdall-lm fetch`).

	받은 줄은 lm/sft/uploads/<이름>.jsonl 에 써요.
	"""

	repo: str = Field(pattern=HUB_MODEL.pattern)
	split: str = Field(default='train', pattern=r'^[\w.-]{1,40}$')
	subset: str | None = Field(default=None, pattern=r'^[\w.-]{1,60}$')
	limit: int = Field(default=5000, ge=1, le=200_000)
	name: str = Field(pattern=r'^[\w-][\w.-]{0,59}$')


class LmCorpusInput(BaseModel):
	"""말뭉치 만들기 (`heimdall-lm corpus`): 정리 → 토크나이저 → 토큰 데이터셋.

	같은 이름으로 어휘 크기만 바꿔 다시 하면 정리는 건너뛰어요 (lm/clean/<이름>.parquet).
	"""

	source: str = Field(min_length=1, max_length=300)
	name: str = Field(pattern=r'^[\w-][\w.-]{0,59}$')
	vocab_size: int = Field(default=32000, ge=1000, le=65536)
	dedupe: bool = True
	noise: bool = True
	korean: bool = True
	min_chars: int = Field(default=50, ge=0, le=2000)


class LmPairsInput(BaseModel):
	"""선호 쌍 후보 만들기 (`heimdall-lm pairs`): 대화 파일의 질문에 로컬 모델 둘이 답해요.

	후보는 lm/pairs/<작업 id>.jsonl 이고, 끝나면 워커가 lm_pair_draft 에 넣어요.
	"""

	source: str = Field(min_length=1, max_length=300, pattern=r'\.jsonl$')
	models: list[str] = Field(min_length=2, max_length=2)
	limit: int = Field(default=50, ge=1, le=500)
	tokens: int = Field(default=256, ge=16, le=1024)


class LmBenchEvalInput(BaseModel):
	"""공개 모델을 이 PC 에서 평가 대화로 재요 (`heimdall-lm eval`, 답은 안 써요).

	끝나면 워커가 bits per byte 를 lm_bench_score 에 이 PC 에서 잰 점수로 넣어요.
	"""

	model: str = Field(pattern=HUB_MODEL.pattern, max_length=200)
	data: str = Field(min_length=1, max_length=300, pattern=r'\.jsonl$')


def lm_pairs_file(job: int) -> Path:
	"""선호 쌍 후보 파일이에요 (데이터 폴더 lm/pairs/NNNN.jsonl)."""
	return data_path('lm/pairs') / f'{job:04d}.jsonl'


class LmRecipeInput(BaseModel):
	"""데이터 레시피 초안 만들기 (`heimdall-lm recipe`). 설정은 lm_recipe 줄에 있어요."""

	recipe: int


class LmExportInput(BaseModel):
	"""LM 내보내기 (`heimdall-lm export`). 끝난 SFT run 의 final/ 을 lm/exports/<이름> 으로.

	checkpoint 를 정하면 final 대신 그 스텝의 체크포인트를 내보내요.
	"""

	experiment: int
	seed: int = Field(default=1, ge=1)
	checkpoint: int | None = Field(default=None, ge=1)
	format: Literal['adapter', 'merged', 'gguf'] = 'gguf'
	quant: Literal['Q4_K_M', 'Q5_K_M', 'Q8_0', 'F16'] = 'Q4_K_M'
	name: str = Field(pattern=r'^[\w-][\w.-]{0,59}$')


LM_EXPORTS: Final = 'lm/exports'
"""LM 내보내기 결과 폴더 (데이터 폴더 기준)."""


ExportName = Annotated[str, Field(pattern=r'^\w[\w.-]{0,59}$')]
"""lm/exports 아래 내보낸 것 하나의 이름이에요."""


class LmServeInput(BaseModel):
	"""GPU 로 띄우기 (`heimdall-studio serve-gpu`). 병합 모델 · 어댑터를 vLLM 으로.

	also 는 같이 띄울 어댑터예요 (name 과 같은 베이스, vLLM 한 벌에 LoRA 여러 개).
	"""

	name: ExportName
	gpu_memory: float = Field(default=0.6, ge=0.2, le=0.95)
	also: list[ExportName] = Field(default=[], max_length=3)


class LmUploadInput(BaseModel):
	"""내보낸 것을 Hugging Face 모델 저장소에 올려요 (`heimdall-studio hf-upload`).

	토큰은 설정의 HF_TOKEN (쓰기 권한) 이에요. 명령줄에 넣지 않고 CLI 가 키 파일에서 읽어요.
	"""

	name: ExportName
	repo: str = Field(pattern=r'^[\w-][\w.-]{0,95}/[\w-][\w.-]{0,95}$')
	private: bool = True


def lm_recipe_dir(recipe: int) -> Path:
	"""데이터 레시피 폴더예요 (데이터 폴더 lm/recipes/NNN, 초안 drafts.jsonl 이 생겨요)."""
	return data_path('lm/recipes') / f'{recipe:03d}'


def lm_experiment_dir(experiment: int) -> Path:
	"""LM 실험 폴더예요 (데이터 폴더 lm/experiments/NNN). run 은 그 아래 runs/seed-N 에 생겨요."""
	return data_path('lm/experiments') / f'{experiment:03d}'


class EvaluateInput(BaseModel):
	"""모델 하나를 평가셋 split 하나로 채점 (`heimdall eval`).

	test split 은 /api/evalsets/{이름}/open-test 로만 열어요.
	"""

	model: str
	evalset: Name
	split: Literal['dev', 'test', 'general', 'longform'] = 'dev'
	rulebook: Name
	model_version: int | None = None


class MergeInput(BaseModel):
	"""LoRA 모델을 베이스에 합치기 (`heimdall merge`)."""

	model_version: int


class ConvertInput(BaseModel):
	"""CT2 로 변환 (`heimdall convert`). evalset · rulebook 을 주면 이어서 dev 를 채점해요."""

	model_version: int
	quantization: Literal['int8', 'float16', 'int8_float16'] = 'int8'
	evalset: Name | None = None
	rulebook: Name | None = None


class CloudPackInput(BaseModel):
	"""실험을 클라우드 학습 패키지 zip 으로 묶기 (`heimdall-studio pack`)."""

	experiment: int
	audio: bool = True


class LmCloudPackInput(BaseModel):
	"""LM 실험 하나를 시드 하나로 클라우드 학습 패키지 zip 에 묶기 (`heimdall-studio pack-lm`)."""

	experiment: int = 0
	seed: int = Field(default=1, ge=0)


class CloudResultInput(BaseModel):
	"""클라우드에서 받은 result.tgz 가져오기 (`heimdall-studio unpack`). uploads/ 안만 받아요."""

	file: str


class PublishInput(BaseModel):
	"""모델 버전을 공개 패키지 zip 으로 묶기 (`heimdall-studio publish`)."""

	model_version: int


def _model_path(conn: psycopg.Connection[DictRow], model_version: int) -> str:
	"""모델 버전의 폴더를 찾아요.

	Args:
		conn: 열린 연결.
		model_version: 모델 버전 id.

	Returns:
		모델 폴더 경로.

	Raises:
		LookupError: 모델 버전이 없을 때.
	"""
	row = conn.execute('SELECT path FROM model_version WHERE id = %s', (model_version,)).fetchone()
	if row is None:
		raise LookupError(
			t(f'모델 버전 {model_version} 이 없어요', f'No model version {model_version}')
		)
	return row['path']


def model_languages(conn: psycopg.Connection[DictRow]) -> dict[int, str]:
	"""모델 버전마다 학습한 실험의 언어예요. 합치기 · 변환한 모델은 parent 를 따라가요.

	Args:
		conn: 열린 연결.

	Returns:
		모델 버전 id → 언어 코드. 실험에서 나오지 않은 모델(원본 등)은 없어요.
	"""
	rows = conn.execute(
		"SELECT m.id, m.parent, e.config->>'language' AS language FROM model_version m"
		' LEFT JOIN run r ON r.id = m.run LEFT JOIN experiment e ON e.id = r.experiment'
	).fetchall()
	found = {row['id']: row['language'] for row in rows if row['language']}
	parents = {row['id']: row['parent'] for row in rows}
	for model in parents:
		chain: list[int] = []
		at: int | None = model
		while at is not None and at not in found and at not in chain:
			chain.append(at)
			at = parents.get(at)
		language = found.get(at) if at is not None else None
		if language:
			found.update(dict.fromkeys(chain, language))
	return found


def _import_argv(job: dict) -> list[str]:
	"""녹음 가져오기 명령을 만들어요."""
	i = ImportInput.model_validate(job['input'])
	argv = [*DATA, 'import', i.folder, '--source', i.source, '--speaker', i.speaker]
	return [*argv, '--env', i.env, *(['--consent'] if i.consent else [])]


def _import_hf_argv(job: dict) -> list[str]:
	"""공개 데이터셋 가져오기 명령을 만들어요."""
	i = ImportHfInput.model_validate(job['input'])
	return [
		*DATA,
		'import-hf',
		i.repo,
		*('--split', i.split, '--source', i.source, '--env', i.env),
		*('--language', studio_language()),
		*('--text-column', i.text_column, '--speaker-column', i.speaker_column),
		*('--max-files', str(i.max_files)),
	]


def _draft_argv(job: dict) -> list[str]:
	"""AI 초안 명령을 만들어요."""
	i = DraftInput.model_validate(job['input'])
	argv = [*DATA, 'draft', '--batch-size', str(i.batch_size), '--language', studio_language()]
	return [*argv, '--model', i.model] if i.model else argv


def _evalset_argv(job: dict) -> list[str]:
	"""평가셋 명령을 만들어요."""
	i = EvalsetInput.model_validate(job['input'])
	argv = [*DATA, 'evalset', i.name, '--test', str(i.test), '--dev', str(i.dev)]
	argv += ['--seed', str(i.seed), '--longform-minutes', str(i.longform_minutes)]
	return argv + [arg for source in i.general for arg in ('--general', source)]


def _dataset_argv(job: dict) -> list[str]:
	"""데이터셋 명령을 만들어요."""
	i = DatasetInput.model_validate(job['input'])
	return [*DATA, 'dataset', i.name, '--evalset', i.evalset]


def _bench_argv(job: dict) -> list[str]:
	"""예상 시간 재기 명령을 만들어요."""
	i = BenchInput.model_validate(job['input'])
	return [
		*CORE,
		'bench',
		str(experiment_dir(i.experiment) / 'config.yaml'),
		'--seed',
		str(i.seed),
	]


def _train_config(i: TrainInput | LmTrainInput, folder: Path) -> str:
	"""학습에 쓸 config.yaml 경로를 돌려줘요. 배치를 줄여 다시 돌 때는 줄인 설정을 따로 써요.

	run 폴더가 config 폴더 아래에 생기므로 줄인 설정도 같은 실험 폴더에 둬요.

	Args:
		i: 학습 입력.
		folder: 실험 폴더.

	Returns:
		config 파일 경로.
	"""
	if i.batch_size is None:
		return str(folder / 'config.yaml')
	config = yaml.safe_load((folder / 'config.yaml').read_text(encoding='utf-8'))
	config.update(batch_size=i.batch_size, grad_accum=i.grad_accum or config['grad_accum'])
	path = folder / f'config-batch{i.batch_size}.yaml'
	path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
	return str(path)


def _train_argv(job: dict) -> list[str]:
	"""학습 명령을 만들어요. 다시 꺼낸 작업이고 체크포인트가 있으면 이어서 해요."""
	i = TrainInput.model_validate(job['input'])
	checkpoints = experiment_dir(i.experiment) / 'runs' / f'seed-{i.seed}' / 'checkpoints'
	resume = (i.resume or job['attempts'] > 1) and any(checkpoints.glob('checkpoint-*'))
	argv = [*CORE, 'train', _train_config(i, experiment_dir(i.experiment)), '--seed', str(i.seed)]
	return argv + ['--resume'] * resume


def _lm_argv(command: str) -> Callable[[dict], list[str]]:
	"""LM 학습 명령을 만드는 함수예요. 다시 꺼낸 작업이고 체크포인트가 있으면 이어서 해요."""

	def argv(job: dict) -> list[str]:
		i = LmTrainInput.model_validate(job['input'])
		folder = lm_experiment_dir(i.experiment)
		checkpoints = folder / 'runs' / f'seed-{i.seed}' / 'checkpoints'
		resume = (i.resume or job['attempts'] > 1) and any(checkpoints.glob('step-*'))
		config = _train_config(i, folder)
		return [*LM, command, config, '--seed', str(i.seed), *['--resume'] * resume]

	return argv


def _lm_fetch_argv(job: dict) -> list[str]:
	"""Hugging Face 데이터셋 받기 명령을 만들어요."""
	i = LmFetchInput.model_validate(job['input'])
	subset = ['--subset', i.subset] if i.subset else []
	out = f'lm/sft/uploads/{i.name}.jsonl'
	return [*LM, 'fetch', i.repo, out, '--split', i.split, '--limit', str(i.limit), *subset]


def _lm_corpus_argv(job: dict) -> list[str]:
	"""말뭉치 만들기 명령을 만들어요."""
	i = LmCorpusInput.model_validate(job['input'])
	flags = [
		flag
		for flag, off in (
			('--keep-duplicates', not i.dedupe),
			('--keep-noise', not i.noise),
			('--any-language', not i.korean),
		)
		if off
	]
	sizes = ['--vocab-size', str(i.vocab_size), '--min-chars', str(i.min_chars)]
	return [*LM, 'corpus', i.source, '--name', i.name, *sizes, *flags]


def _lm_pairs_argv(job: dict) -> list[str]:
	"""선호 쌍 후보 명령을 만들어요."""
	i = LmPairsInput.model_validate(job['input'])
	out = str(lm_pairs_file(job['id']))
	sizes = ['--limit', str(i.limit), '--tokens', str(i.tokens)]
	return [*LM, 'pairs', i.source, '--models', *i.models, '--out', out, *sizes]


def _lm_bench_eval_argv(job: dict) -> list[str]:
	"""공개 모델 재기 명령을 만들어요 (답은 안 써서 빨라요)."""
	i = LmBenchEvalInput.model_validate(job['input'])
	return [*LM, 'eval', i.model, i.data, '--answers', '0']


def _lm_export_argv(job: dict) -> list[str]:
	"""LM 내보내기 명령을 만들어요. 내보낼 폴더는 run 기록에서 찾아요 (경로는 입력이 아니에요)."""
	i = LmExportInput.model_validate(job['input'])
	with connect() as conn:
		row = conn.execute(
			'SELECT final FROM lm_run WHERE experiment = %s AND seed = %s', (i.experiment, i.seed)
		).fetchone()
	if row is None or not row['final']:
		raise LookupError(
			t(
				f'실험 {i.experiment} 시드 {i.seed} 의 끝난 모델이 없어요',
				f'Experiment {i.experiment} seed {i.seed} has no finished model',
			)
		)
	source = lm_export_source(row['final'], i.checkpoint)
	out = f'{LM_EXPORTS}/{i.name}'
	return [*LM, 'export', str(source), out, '--format', i.format, '--quant', i.quant]


def lm_export_source(final: str, checkpoint: int | None) -> Path:
	"""내보낼 폴더예요: run 의 final/ 이나, checkpoint 를 정하면 그 스텝의 체크포인트.

	Raises:
		LookupError: 그 스텝의 체크포인트가 없을 때 (오래된 것은 keep 개만 남아요).
	"""
	source = data_path(final)
	if checkpoint is None:
		return source
	source = source.parent / 'checkpoints' / f'step-{checkpoint}'
	if not source.is_dir():
		raise LookupError(
			t(f'체크포인트 step {checkpoint} 이 없어요', f'No checkpoint at step {checkpoint}')
		)
	return source


def _lm_recipe_argv(job: dict) -> list[str]:
	"""데이터 레시피 초안 명령을 만들어요."""
	i = LmRecipeInput.model_validate(job['input'])
	with connect() as conn:
		row = conn.execute('SELECT * FROM lm_recipe WHERE id = %s', (i.recipe,)).fetchone()
	if row is None:
		raise LookupError(t(f'데이터 레시피 {i.recipe} 이 없어요', f'No data recipe {i.recipe}'))
	out = lm_recipe_dir(i.recipe) / 'drafts.jsonl'
	return [
		*(*LM, 'recipe', *row['docs'], '--out', str(out), '--model', row['model']),
		*(
			'--chunk',
			str(row['chunk']),
			'--per-chunk',
			str(row['per_chunk']),
			'--lang',
			row['lang'],
		),
	]


def _evaluate_argv(job: dict) -> list[str]:
	"""채점 명령을 만들어요."""
	i = EvaluateInput.model_validate(job['input'])
	manifest = f'evalsets/{i.evalset}/{i.split}.jsonl'
	language = None
	if i.model_version is not None:
		with connect() as conn:
			language = model_languages(conn).get(i.model_version)
	return [
		*CORE,
		'eval',
		i.model,
		'--manifest',
		manifest,
		'--rulebook',
		f'rulebooks/{i.rulebook}.yaml',
		'--language',
		language or studio_language(),
	]


def _merge_argv(job: dict) -> list[str]:
	"""LoRA 합치기 명령을 만들어요. 결과는 models/job-<id>-merged 에 생겨요."""
	i = MergeInput.model_validate(job['input'])
	with connect() as conn:
		adapter = _model_path(conn, i.model_version)
	return [*CORE, 'merge', adapter, str(data_path('models') / f'job-{job["id"]}-merged')]


def _convert_argv(job: dict) -> list[str]:
	"""CT2 변환 명령을 만들어요. 결과는 models/job-<id>-ct2-<양자화> 에 생겨요."""
	i = ConvertInput.model_validate(job['input'])
	with connect() as conn:
		model = _model_path(conn, i.model_version)
	out = data_path('models') / f'job-{job["id"]}-ct2-{i.quantization}'
	return [*CORE, 'convert', model, str(out), '--quantization', i.quantization]


def _cloud_pack_argv(job: dict) -> list[str]:
	"""패키지 묶기 명령을 만들어요. 결과는 exports/cloud-exp-NNN-job-<id>.zip 이에요."""
	i = CloudPackInput.model_validate(job['input'])
	out = data_path('exports') / f'cloud-exp-{i.experiment:03d}-job-{job["id"]}.zip'
	return [*STUDIO, 'pack', str(i.experiment), str(out), *(['--audio'] if i.audio else [])]


def _lm_cloud_pack_argv(job: dict) -> list[str]:
	"""LM 패키지 묶기 명령을 만들어요. 결과는 exports/cloud-lm-NNN-seed-S-job-<id>.zip 이에요."""
	i = LmCloudPackInput.model_validate(job['input'])
	name = f'cloud-lm-{i.experiment:03d}-seed-{i.seed}-job-{job["id"]}.zip'
	out = data_path('exports') / name
	return [*STUDIO, 'pack-lm', str(i.experiment), str(out), '--seed', str(i.seed)]


def _lm_serve_argv(job: dict) -> list[str]:
	"""GPU 서빙 명령을 만들어요. 끌 때까지 GPU 를 잡고 있어서 그동안 GPU 학습은 줄에서 기다려요."""
	i = LmServeInput.model_validate(job['input'])
	also = ['--also', *i.also] if i.also else []
	return [*STUDIO, 'serve-gpu', i.name, '--gpu-memory', str(i.gpu_memory), *also]


def _lm_upload_argv(job: dict) -> list[str]:
	"""Hugging Face 올리기 명령을 만들어요."""
	i = LmUploadInput.model_validate(job['input'])
	return [*STUDIO, 'hf-upload', i.name, i.repo, *(['--private'] if i.private else [])]


def _cloud_result_argv(job: dict) -> list[str]:
	"""결과 풀기 명령을 만들어요.

	Raises:
		ValueError: 파일이 uploads/ 밖에 있을 때.
	"""
	i = CloudResultInput.model_validate(job['input'])
	path = Path(i.file).resolve()
	if not path.is_relative_to(data_path('uploads').resolve()):
		raise ValueError(
			t(
				f'uploads/ 안의 파일만 가져와요: {i.file}',
				f'Only files inside uploads/ can be imported: {i.file}',
			)
		)
	return [*STUDIO, 'unpack', str(path)]


def _publish_argv(job: dict) -> list[str]:
	"""공개 패키지 묶기 명령을 만들어요. 결과는 exports/publish-model-<id>-job-<id>.zip 이에요."""
	i = PublishInput.model_validate(job['input'])
	out = data_path('exports') / f'publish-model-{i.model_version}-job-{job["id"]}.zip'
	return [*STUDIO, 'publish', str(i.model_version), str(out)]


class Kind(NamedTuple):
	"""작업 종류 하나.

	Attributes:
		input: 입력 모양.
		resource: 쓰는 자원.
		argv: 작업 줄 → 실행할 명령.
	"""

	input: type[BaseModel]
	resource: Resource
	argv: Callable[[dict], list[str]]


KINDS: Final[dict[str, Kind]] = {
	'import': Kind(ImportInput, 'cpu', _import_argv),
	'import_hf': Kind(ImportHfInput, 'cpu', _import_hf_argv),
	'draft': Kind(DraftInput, 'gpu', _draft_argv),
	'evalset': Kind(EvalsetInput, 'cpu', _evalset_argv),
	'dataset': Kind(DatasetInput, 'cpu', _dataset_argv),
	'bench': Kind(BenchInput, 'gpu', _bench_argv),
	'train': Kind(TrainInput, 'gpu', _train_argv),
	'evaluate': Kind(EvaluateInput, 'gpu', _evaluate_argv),
	'merge': Kind(MergeInput, 'cpu', _merge_argv),
	'convert': Kind(ConvertInput, 'cpu', _convert_argv),
	'cloud_pack': Kind(CloudPackInput, 'cpu', _cloud_pack_argv),
	'cloud_result': Kind(CloudResultInput, 'cpu', _cloud_result_argv),
	'lm_cloud_pack': Kind(LmCloudPackInput, 'cpu', _lm_cloud_pack_argv),
	'publish_pack': Kind(PublishInput, 'cpu', _publish_argv),
	'lm_pretrain': Kind(LmTrainInput, 'gpu', _lm_argv('pretrain')),
	'lm_sft': Kind(LmTrainInput, 'gpu', _lm_argv('sft')),
	'lm_fetch': Kind(LmFetchInput, 'cpu', _lm_fetch_argv),
	'lm_recipe': Kind(LmRecipeInput, 'gpu', _lm_recipe_argv),
	'lm_corpus': Kind(LmCorpusInput, 'cpu', _lm_corpus_argv),
	'lm_pairs': Kind(LmPairsInput, 'gpu', _lm_pairs_argv),
	'lm_export': Kind(LmExportInput, 'cpu', _lm_export_argv),
	'lm_serve_gpu': Kind(LmServeInput, 'gpu', _lm_serve_argv),
	'lm_bench_eval': Kind(LmBenchEvalInput, 'gpu', _lm_bench_eval_argv),
	'lm_upload': Kind(LmUploadInput, 'cpu', _lm_upload_argv),
}
"""작업 종류 이름 → 종류."""


def _inside(path: str, root: Path) -> bool:
	"""경로가 폴더 안인지예요 (.. 이나 링크로 밖을 가리키면 밖이에요)."""
	return Path(path).resolve().is_relative_to(root.resolve())


def _check_models(models: list[str], source: str) -> None:
	"""선호 쌍 후보의 모델 · 대화 파일이 허깅페이스 이름이나 데이터 폴더 안인지 봐요.

	Raises:
		PermissionError: 그 밖의 경로일 때.
	"""
	inside = [_inside(str(data_path(path)), data_path('.')) for path in (*models, source)]
	named = [bool(HUB_MODEL.match(model)) for model in models] + [False]
	if not all(a or b for a, b in zip(inside, named, strict=True)):
		raise PermissionError(
			t(
				'모델은 허깅페이스 이름이나 데이터 폴더 안 경로만 써요',
				'Models must be Hugging Face names or paths inside the data folder',
			)
		)


def check_paths(kind: str, data: dict) -> None:
	"""관리자가 아닌 사람이 작업에 서버의 아무 경로나 주지 못하게 해요.

	사용자(member)는 올린 녹음(uploads/)만 가져오고, 모델은 허깅페이스 이름이나 데이터 폴더
	안만 써요.

	Args:
		kind: 작업 종류 이름.
		data: 작업 입력.

	Raises:
		PermissionError: 그 밖의 경로일 때 (403).
	"""
	if kind == 'import' and not _inside(str(data.get('folder', '')), data_path('uploads')):
		raise PermissionError(
			t(
				'서버 폴더 가져오기는 관리자만 해요. 녹음 파일을 올려서 가져와요',
				'Only admins import server folders. Upload recordings instead',
			)
		)
	read = {'lm_corpus': 'source', 'lm_bench_eval': 'data'}.get(kind)
	if read and not _inside(str(data_path(str(data[read]))), data_path('.')):
		raise PermissionError(
			t(
				'데이터 폴더 안 파일만 읽어요',
				'Only files inside the data folder are read',
			)
		)
	if kind == 'lm_pairs':
		_check_models(data['models'], str(data['source']))
	model = data.get('model')
	if kind not in ('draft', 'evaluate') or not isinstance(model, str) or not model:
		return
	if not (HUB_MODEL.match(model) or _inside(model, data_path('.'))):
		raise PermissionError(
			t(
				'모델은 허깅페이스 이름이나 데이터 폴더 안 경로만 써요',
				'Models must be Hugging Face names or paths inside the data folder',
			)
		)


ADMIN_KINDS: Final = frozenset({'lm_upload'})
"""관리자만 줄 세우는 작업 (서버의 HF_TOKEN 으로 바깥에 올려요). 재시도도 같아요."""


def _mine(row: DictRow) -> None:
	"""관리자나 작업을 시작한 사람이 아니면 막아요.

	Raises:
		PermissionError: 관리자도 시작한 사람도 아닐 때.
	"""
	if not ADMIN.get() and row['created_by'] != ACTOR.get():
		raise PermissionError(
			t(
				'남의 작업은 관리자나 시작한 사람만 바꿔요',
				'Only an admin or whoever started the job can change it',
			)
		)


def enqueue(
	conn: psycopg.Connection[DictRow], kind: str, data: dict[str, object] | BaseModel
) -> int:
	"""작업을 줄 세워요. 학습이면 run 기록도 같은 트랜잭션으로 만들어요. 시작한 사람은 ACTOR 예요.

	Args:
		conn: 열린 연결. 호출한 쪽이 커밋해요.
		kind: 작업 종류 이름.
		data: 작업 입력. 종류의 입력 모양으로 검사해요.

	Returns:
		작업 id.

	Raises:
		KeyError: 없는 작업 종류일 때.
		pydantic.ValidationError: 입력이 모양에 맞지 않을 때.
		PermissionError: 관리자만 하는 작업을 관리자가 아닌 사람이 줄 세울 때.
	"""
	spec = KINDS[kind]
	if kind in ADMIN_KINDS and not ADMIN.get():
		raise PermissionError(t('관리자만 하는 작업이에요', 'Only an admin can run this job'))
	raw = data.model_dump() if isinstance(data, BaseModel) else data
	checked = spec.input.model_validate(raw).model_dump(mode='json')
	if not ADMIN.get():
		check_paths(kind, checked)
	if kind == 'train':
		conn.execute(
			'INSERT INTO run (experiment, seed) VALUES (%(experiment)s, %(seed)s)'
			" ON CONFLICT (experiment, seed) DO UPDATE SET status = 'queued'",
			checked,
		)
	if kind in ('lm_pretrain', 'lm_sft'):
		conn.execute(
			'INSERT INTO lm_run (experiment, seed) VALUES (%(experiment)s, %(seed)s)'
			" ON CONFLICT (experiment, seed) DO UPDATE SET status = 'queued'",
			checked,
		)
	row = conn.execute(
		'INSERT INTO job (kind, input, resource, created_by) VALUES (%s, %s, %s, %s) RETURNING id',
		(kind, Jsonb(checked), spec.resource, ACTOR.get()),
	).fetchone()
	assert row is not None
	note_job(row['id'], kind)
	return row['id']


def claim(resource: Resource) -> dict | None:
	"""자원에 맞는 작업을 하나 꺼내 running 으로 바꿔요.

	GPU 작업은 다른 GPU 작업이 살아 있으면 꺼내지 않아요. 여러 번 죽은 작업은 실패로 끝내요.

	Args:
		resource: 이 워커가 맡는 자원.

	Returns:
		꺼낸 작업 줄. 할 일이 없으면 None.
	"""
	args = {'resource': resource, 'stale': STALE, 'max': MAX_ATTEMPTS}
	with connect() as conn:
		# GPU 워커 둘이 동시에 꺼내 VRAM 을 넘치지 않게 GPU 쪽 꺼내기는 줄을 세워요
		if resource == 'gpu':
			conn.execute('SELECT pg_advisory_xact_lock(4243)')
		conn.execute(
			"UPDATE job SET status = 'failed', finished = now(),"
			" error = '워커가 여러 번 멈춰서 그만뒀어요'"
			" WHERE resource = %(resource)s AND status = 'running'"
			' AND heartbeat < now() - %(stale)s AND attempts >= %(max)s',
			args,
		)
		return conn.execute(
			"UPDATE job SET status = 'running', attempts = attempts + 1,"
			' started = now(), heartbeat = now()'
			' WHERE id = (SELECT id FROM job WHERE resource = %(resource)s'
			" AND (status = 'queued' OR (status = 'running' AND heartbeat < now() - %(stale)s))"
			" AND NOT (%(resource)s = 'gpu' AND EXISTS (SELECT 1 FROM job busy"
			" WHERE busy.resource = 'gpu' AND busy.status = 'running'"
			' AND busy.heartbeat >= now() - %(stale)s))'
			' ORDER BY COALESCE(queue_order, id), id FOR UPDATE SKIP LOCKED LIMIT 1) RETURNING *',
			args,
		).fetchone()


def beat(job_id: int, progress: dict | None) -> bool:
	"""작업이 살아 있다고 남기고, 새 진행률이 있으면 같이 적어요.

	Args:
		job_id: 작업 id.
		progress: 마지막 진행률 줄. None 이면 진행률은 그대로 둬요.

	Returns:
		계속 돌려도 되면 True. 취소됐으면 False.
	"""
	with connect() as conn:
		row = conn.execute(
			'UPDATE job SET heartbeat = now(), progress = COALESCE(%s, progress)'
			" WHERE id = %s AND status = 'running' RETURNING id",
			(Jsonb(progress) if progress else None, job_id),
		).fetchone()
	return row is not None


ENDED: Final = ('failed', 'canceled')
"""다시 하거나 기록을 지울 수 있는 상태예요 (완료된 작업은 결과가 남아 있어서 두어요)."""


def _ended(conn: psycopg.Connection[DictRow], job_id: int) -> DictRow:
	"""실패 · 중지된 작업 줄이에요.

	Args:
		conn: 열린 연결.
		job_id: 작업 id.

	Returns:
		작업 줄.

	Raises:
		LookupError: 없는 작업일 때.
		ValueError: 실패 · 중지가 아닐 때.
	"""
	row = conn.execute('SELECT * FROM job WHERE id = %s', (job_id,)).fetchone()
	if row is None:
		raise LookupError(t(f'작업 {job_id} 이 없어요', f'No job {job_id}'))
	if row['status'] not in ENDED:
		raise ValueError(
			t(
				'실패하거나 중지된 작업만 다시 하거나 지울 수 있어요',
				'Only failed or stopped jobs can be retried or cleared',
			)
		)
	return row


def retry(job_id: int) -> int:
	"""실패 · 중지된 작업을 같은 입력으로 새로 줄 세워요. 시작한 사람은 지금 누른 사람이에요.

	가져오기는 이미 받은 파일 · 녹음을 건너뛰고, AI 초안은 아직 new 인 클립만 해서 이어서 돼요.

	Args:
		job_id: 다시 할 작업 id.

	Returns:
		새 작업 id.

	Raises:
		LookupError: 없는 작업일 때.
		ValueError: 실패 · 중지가 아니거나, test split 채점일 때 (open-test 로만 열어요).
	"""
	with connect() as conn:
		row = _ended(conn, job_id)
		if row['kind'] == 'evaluate' and row['input'].get('split') == 'test':
			raise ValueError(
				t(
					'test split 채점은 평가셋 화면의 test 열기로만 다시 해요',
					'Test split scoring is redone only through "open test" on the evaluation '
					'screen',
				)
			)
		return enqueue(conn, row['kind'], row['input'])


def forget(job_id: int) -> None:
	"""실패 · 중지된 작업의 기록과 로그 파일을 지워요. 관리자이거나 시작한 사람만 지워요.

	가져온 녹음 · 클립은 지우지 않아요 (끝까지 들어간 파일은 데이터예요). 감사 기록은 남아요.

	Args:
		job_id: 지울 작업 id.

	Raises:
		LookupError: 없는 작업일 때.
		ValueError: 실패 · 중지가 아니거나, 이 작업이 남긴 점수가 있을 때.
		PermissionError: 관리자도 시작한 사람도 아닐 때.
	"""
	with connect() as conn:
		row = _ended(conn, job_id)
		_mine(row)
		try:
			conn.execute('DELETE FROM job WHERE id = %s', (job_id,))
		except psycopg.errors.ForeignKeyViolation as error:
			raise ValueError(
				t(
					'이 작업이 남긴 점수 기록이 있어서 지우지 않아요',
					'This job left score records, so it is kept',
				)
			) from error
	log = data_path(f'logs/jobs/{job_id}.log')
	log.unlink(missing_ok=True)
	note_job(job_id, row['kind'])


def cancel(job_id: int) -> bool:
	"""작업을 취소해요. 돌고 있으면 워커가 다음 heartbeat 때 프로세스를 멈춰요.

	Args:
		job_id: 작업 id.

	Returns:
		취소했으면 True. 이미 끝났거나 없는 작업이면 False.

	Raises:
		PermissionError: 관리자도 시작한 사람도 아닐 때.
	"""
	with connect() as conn:
		owner = conn.execute('SELECT created_by FROM job WHERE id = %s', (job_id,)).fetchone()
		if owner is None:
			return False
		_mine(owner)
		row = conn.execute(
			"UPDATE job SET status = 'canceled', finished = now()"
			" WHERE id = %s AND status IN ('queued', 'running') RETURNING id",
			(job_id,),
		).fetchone()
	return row is not None


def move(job_id: int, up: bool) -> bool:
	"""대기 중인 작업을 같은 자원(GPU · CPU) 줄에서 한 칸 앞이나 뒤로 옮겨요.

	Args:
		job_id: 옮길 작업 id.
		up: True 면 앞으로 (먼저 돌아요).

	Returns:
		옮겼으면 True. 이미 맨 앞 · 맨 뒤면 False.

	Raises:
		ValueError: 대기 중인 작업이 아닐 때.
		PermissionError: 관리자도 시작한 사람도 아닐 때.
	"""
	with connect() as conn:
		owner = conn.execute('SELECT created_by FROM job WHERE id = %s', (job_id,)).fetchone()
		if owner is not None:
			_mine(owner)
		rows = conn.execute(
			'SELECT id, COALESCE(queue_order, id) AS place FROM job'
			" WHERE status = 'queued' AND resource = (SELECT resource FROM job WHERE id = %s)"
			' ORDER BY place, id FOR UPDATE',
			(job_id,),
		).fetchall()
		at = next((index for index, row in enumerate(rows) if row['id'] == job_id), None)
		if at is None:
			raise ValueError(
				t('대기 중인 작업만 순서를 바꿔요', 'Only queued jobs can be reordered')
			)
		other = at - 1 if up else at + 1
		if not 0 <= other < len(rows):
			return False
		# 두 작업의 자리 값을 바꿔요. 자리 값은 처음에 id 라서 겹치지 않아요
		for row, place in ((rows[at], rows[other]['place']), (rows[other], rows[at]['place'])):
			conn.execute('UPDATE job SET queue_order = %s WHERE id = %s', (place, row['id']))
	return True
