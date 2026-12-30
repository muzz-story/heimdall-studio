"""스튜디오 API (/api): 화면 요청 처리 · 작업 등록 · 진행 상황(SSE).

화면은 이 API 만 불러요. 오래 걸리는 일은 작업으로 줄 세우고, 워커가 처리해요. 기본으로
127.0.0.1 에만 열고, HEIMDALL_TOKEN 이 있으면 모든 요청에 `Authorization: Bearer <토큰>` 을
요구해요. 토큰이 없을 때 개발 서버가 다른 PC 의 요청을 넘겨주면(X-Forwarded-For) 거절해요.
"""

import asyncio
import json
import logging
import os
import platform
import shutil
import subprocess
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from importlib import metadata
from pathlib import Path
from typing import Annotated, Final

import httpx2
import psutil
import psycopg
from fastapi import FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub.errors import HfHubHTTPError
from psycopg.rows import DictRow
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from heimdall.core.config import data_path
from heimdall.core.i18n import LANG, t
from heimdall.studio import __version__, audit, auth, reset
from heimdall.studio.assistant import ProviderError
from heimdall.studio.assistant import router as assistant_router
from heimdall.studio.cli_login import router as cli_login_router
from heimdall.studio.cloud import router as cloud_router
from heimdall.studio.data_routes import router as data_router
from heimdall.studio.db import ACTOR, ADMIN, AUDIT, connect, note
from heimdall.studio.experiments import ExperimentInput, create_experiment, diff
from heimdall.studio.jobs import (
	KINDS,
	ConvertInput,
	MergeInput,
	cancel,
	enqueue,
	forget,
	model_languages,
	move,
	retry,
)
from heimdall.studio.lm_bench import router as lm_bench_router
from heimdall.studio.lm_chat import router as lm_chat_router
from heimdall.studio.lm_cloud import router as lm_cloud_router
from heimdall.studio.lm_recipe import router as lm_recipe_router
from heimdall.studio.lm_routes import router as lm_router
from heimdall.studio.lm_serve import outside as lm_outside_router
from heimdall.studio.lm_serve import router as lm_serve_router
from heimdall.studio.lm_store import router as lm_store_router
from heimdall.studio.oauth import CALLBACK_PATH
from heimdall.studio.oauth import router as oauth_router
from heimdall.studio.publish import router as publish_router
from heimdall.studio.serving import router as serving_router
from heimdall.studio.settings import router as settings_router
from heimdall.studio.worker import json_object, log_path

ENDED: Final = frozenset({'done', 'failed', 'canceled'})
"""작업이 끝난 상태."""

PRESET_VRAM_GB: Final = {'light': 4.0, 'balanced': 5.5, 'max': 24.0}
"""프리셋(turbo 기준)을 돌릴 수 있는 빈 VRAM(GB)."""
# shortcut: 4060 8GB 에서 겪은 값으로 정했어요. bench 기록이 쌓이면 그 값으로 바꿔요

SECURITY_HEADERS: Final = {
	'Content-Security-Policy': (
		"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline';"
		" img-src 'self' data: blob:; media-src 'self' blob:; font-src 'self' data:;"
		" connect-src 'self'; worker-src 'self' blob:; frame-ancestors 'none'; base-uri 'none';"
		" form-action 'self'; object-src 'none'"
	),
	'X-Content-Type-Options': 'nosniff',
	'X-Frame-Options': 'DENY',
	'Referrer-Policy': 'no-referrer',
	'Permissions-Policy': 'camera=(), geolocation=(), microphone=(self)',
	'Cross-Origin-Opener-Policy': 'same-origin',
}
"""모든 답에 붙이는 보안 헤더예요. 이미 붙은 값(로그인 콜백의 더 좁은 CSP)은 그대로 둬요."""


def _hide_callback_query(record: logging.LogRecord) -> bool:
	"""접속 로그에서 로그인 콜백 주소의 code · state 를 지워요 (코드를 로그에 남기지 않아요)."""
	args = record.args
	if isinstance(args, tuple) and len(args) == 5 and str(args[2]).startswith(CALLBACK_PATH):
		record.args = (*args[:2], CALLBACK_PATH, *args[3:])
	return True


logging.getLogger('uvicorn.access').addFilter(_hide_callback_query)

# 인터넷에 열려도 API 모양을 로그인 없이 보여주지 않게 문서 주소(/docs · /openapi.json)는 꺼요
app = FastAPI(
	title='Heimdall 스튜디오 API',
	version=__version__,
	docs_url=None,
	redoc_url=None,
	openapi_url=None,
)
app.include_router(data_router)
app.include_router(lm_router)
app.include_router(lm_chat_router)
app.include_router(lm_store_router)
app.include_router(lm_serve_router)
app.include_router(lm_outside_router)
app.include_router(lm_bench_router)
app.include_router(lm_cloud_router)
app.include_router(lm_recipe_router)
app.include_router(settings_router)
app.include_router(serving_router)
app.include_router(cloud_router)
app.include_router(publish_router)
app.include_router(assistant_router)
app.include_router(oauth_router)
app.include_router(cli_login_router)
app.include_router(auth.router)
app.include_router(audit.router)
app.include_router(reset.router)

REQUESTS: Final = logging.getLogger('heimdall.studio.request')
"""운영 로그의 요청 줄."""

SLOW_MS: Final = 2000
"""이보다 오래 걸린 GET 은 운영 로그에 남겨요."""


class JobRequest(BaseModel):
	"""작업 등록 요청.

	Attributes:
		kind: 작업 종류 (import · import_hf · draft · evalset · dataset · bench · train ·
			evaluate · merge · convert · cloud_pack · cloud_result · publish_pack ·
			lm_pretrain · lm_sft).
		input: 종류마다 다른 입력.
	"""

	kind: str
	input: dict[str, object] = {}


def _error(status: int) -> Callable[[Request, Exception], Response]:
	"""예외를 {"error": 메시지} 와 상태 코드로 바꾸는 처리기를 만들어요.

	Args:
		status: 돌려줄 HTTP 상태 코드.

	Returns:
		FastAPI 예외 처리기.
	"""

	def handle(_request: Request, error: Exception) -> Response:
		return JSONResponse({'error': str(error)}, status_code=status)

	return handle


# 바깥에서 고칠 수 있는 실패는 400번대로 알려서 화면이 메시지를 그대로 보여줄 수 있게 해요
for error_type, status_code in [
	(FileNotFoundError, 404),
	(LookupError, 404),
	(FileExistsError, 409),
	(psycopg.errors.IntegrityError, 409),
	(ValueError, 400),
	(PermissionError, 403),  # 관리자만 할 수 있는 일이에요
	(ProviderError, 502),  # 도우미 공급자(키 · 요금 · 모델 이름) 문제예요
]:
	app.add_exception_handler(error_type, _error(status_code))


def _unreachable(_request: Request, error: Exception) -> Response:
	"""바깥 서비스(Hugging Face 등)에 닿지 못했을 때예요. 잠시 뒤 다시 하면 될 수 있어요."""
	message = t(
		f'바깥 서비스에 닿지 못했어요 (인터넷 · Hugging Face 상태를 봐 주세요): {error}',
		f'Could not reach an outside service (check the internet or Hugging Face): {error}',
	)
	return JSONResponse({'error': message}, status_code=503)


# 오프라인 · 시간 초과 · Hugging Face 5xx 가 500 으로 나가지 않게 해요
for error_type in (ConnectionError, TimeoutError, HfHubHTTPError, httpx2.TransportError):
	app.add_exception_handler(error_type, _unreachable)

FIELD_RULES: Final = {
	'name': (
		'아이디는 영어 소문자 · 숫자 · . _ - 로 2~32자예요 (예: minsu)',
		'User names are 2–32 lowercase letters, digits, . _ - (e.g. minsu)',
	),
	'password': ('비밀번호는 10~200자예요', 'Passwords are 10–200 characters'),
}
"""입력 모양이 틀렸을 때(422) 칸 이름 → 화면에 보일 규칙."""


def _invalid(request: Request, error: Exception) -> Response:
	"""입력 모양이 틀렸을 때(422) 무엇이 틀렸는지 한 줄로 알려줘요.

	FastAPI 기본 답과 달리 넣은 값(비밀번호 등)은 돌려주지 않아요.
	"""
	problems = error.errors() if isinstance(error, RequestValidationError) else []
	if not problems:
		return JSONResponse(
			{'error': t('입력 모양이 맞지 않아요', 'The input has the wrong shape')},
			status_code=422,
		)
	field = str(problems[0]['loc'][-1])
	problem = problems[0]['msg']
	# 아이디 · 비밀번호 규칙은 계정 화면에서만 맞아요 (내보내기 이름 등의 name 칸과 달라요)
	rule = FIELD_RULES.get(field) if request.url.path.startswith('/api/auth') else None
	message = (
		t(*rule)
		if rule
		else t(f'{field} 값이 맞지 않아요 ({problem})', f'{field} is not valid ({problem})')
	)
	return JSONResponse({'error': message}, status_code=422)


app.add_exception_handler(RequestValidationError, _invalid)


def _web_cache(path: str, response: Response) -> Response:
	"""화면 파일 캐시예요: 해시가 붙은 assets 는 오래, index.html 은 늘 새로 확인해요.

	헤더가 없으면 브라우저가 알아서 오래 들고 있어서, 다시 빌드해도 예전 화면이 보여요.
	"""
	cache = 'public, max-age=31536000, immutable' if path.startswith('/assets/') else 'no-cache'
	response.headers.setdefault('Cache-Control', cache)
	return response


@app.middleware('http')
async def check_token(
	request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
	"""/api 요청마다 누가 보냈는지 확인해요 (`heimdall.studio.auth.guard`). 화면 파일은 그대로예요.

	`<audio>` · EventSource 도 같은 세션 쿠키를 보내요.
	"""
	if not request.url.path.startswith('/api'):
		return _web_cache(request.url.path, _secured(await call_next(request)))
	# 화면 언어 쿠키를 따라 이 요청의 메시지 언어를 정해요 (로그인 확인 메시지부터)
	LANG.set(request.cookies.get('heimdall_lang', 'ko'))
	started = time.monotonic()
	blocked = await run_in_threadpool(auth.guard, request)
	if blocked is not None:
		_log_request(request, blocked.status_code, started)
		return _secured(blocked)
	ACTOR.set(auth.actor(request))
	ADMIN.set(await run_in_threadpool(auth.is_admin, request))
	detail: dict = {}
	AUDIT.set(detail)
	try:
		response = await call_next(request)
	except Exception:
		REQUESTS.exception('%s %s 처리하다 오류가 났어요', request.method, request.url.path)
		raise
	if audit.wanted(request):
		await run_in_threadpool(audit.record_request, request, response.status_code, detail)
	_log_request(request, response.status_code, started)
	return _secured(response)


def _log_request(request: Request, status: int, started: float) -> None:
	"""운영 로그에 요청 한 줄을 남겨요. 화면이 자주 묻는 GET 은 실패 · 느릴 때만 남겨요.

	주소의 query 와 본문은 남기지 않아요 (code · 토큰이 들어갈 수 있어요).
	"""
	ms = round((time.monotonic() - started) * 1000)
	if request.method == 'GET' and status < 400 and ms < SLOW_MS:
		return
	REQUESTS.log(
		logging.WARNING if status >= 400 else logging.INFO,
		'%s %s %d %dms user=%s ip=%s',
		request.method,
		request.url.path,
		status,
		ms,
		ACTOR.get() or '-',
		auth.client_address(request),
	)


def _secured(response: Response) -> Response:
	"""보안 헤더를 붙여요."""
	for name, value in SECURITY_HEADERS.items():
		response.headers.setdefault(name, value)
	return response


MPS_MEMORY_FACTOR: Final = 2.0
"""Apple GPU 에서 프리셋에 필요한 메모리 배수."""
# shortcut: Apple GPU 는 fp32 + 기본 AdamW 라 bf16 + 8비트 옵티마이저보다 약 2배로 봐요.
# 맥에서 bench 로 재면 그 값으로 바꿔요


def _apple_gpu() -> list[dict]:
	"""Apple silicon Mac 이면 GPU(mps)를 통합 메모리 기준으로 알려줘요. 아니면 빈 목록이에요."""
	if platform.system() != 'Darwin' or platform.machine() != 'arm64':
		return []
	try:
		name = subprocess.run(
			['sysctl', '-n', 'machdep.cpu.brand_string'],
			capture_output=True,
			text=True,
			check=True,
			timeout=10,
		).stdout.strip()
	except (OSError, subprocess.SubprocessError):
		name = ''
	memory = psutil.virtual_memory()
	free = memory.available / 1024**3
	return [
		{
			'name': f'{name or "Apple silicon"} {t("(통합 메모리)", "(unified memory)")}',
			'kind': 'mps',
			'vram_gb': round(memory.total / 1024**3, 1),
			'free_gb': round(free, 1),
			'driver': 'Metal',
			'memory_factor': MPS_MEMORY_FACTOR,
			'presets': [
				key for key, need in PRESET_VRAM_GB.items() if free >= need * MPS_MEMORY_FACTOR
			],
		}
	]


def _gpus() -> list[dict]:
	"""학습에 쓸 GPU 예요: NVIDIA(nvidia-smi) 먼저, 없으면 Apple GPU. 둘 다 없으면 빈 목록이에요."""
	return _nvidia() or _apple_gpu()


SMI_S: Final = 2.0
"""nvidia-smi 답을 기억하는 시간(초). 한 번에 40ms 넘게 걸리고 화면 여럿이 몇 초마다 불러요."""

_smi_seen: dict[str, tuple[float, list[list[str]]]] = {}


def _smi(fields: str) -> list[list[str]]:
	"""nvidia-smi 로 GPU 마다 필드 값을 읽어요 (SMI_S 동안 기억). NVIDIA GPU 가 없으면 빈 목록.

	Args:
		fields: --query-gpu 필드 (쉼표로 이어요).

	Returns:
		GPU 마다 값 목록 (단위 없이, 못 재면 "[N/A]").
	"""
	at, rows = _smi_seen.get(fields, (0.0, []))
	if time.monotonic() - at > SMI_S:
		rows = _smi_now(fields)
		_smi_seen[fields] = (time.monotonic(), rows)
	return rows


def _smi_now(fields: str) -> list[list[str]]:
	"""nvidia-smi 를 지금 실행해요."""
	try:
		out = subprocess.run(
			['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader,nounits'],
			capture_output=True,
			text=True,
			check=True,
			timeout=10,
		).stdout
	except (OSError, subprocess.SubprocessError):
		return []
	return [[part.strip() for part in line.split(',')] for line in out.strip().splitlines()]


def _nvidia() -> list[dict]:
	"""nvidia-smi 로 GPU 이름 · VRAM 을 읽어요. GPU 가 없으면 빈 목록이에요."""
	gpus = []
	for name, total, used, driver in _smi('name,memory.total,memory.used,driver_version'):
		free = (int(total) - int(used)) / 1024
		gpus.append(
			{
				'name': name,
				'kind': 'cuda',
				'memory_factor': 1.0,
				'vram_gb': round(int(total) / 1024, 1),
				'free_gb': round(free, 1),
				'driver': driver,
				'presets': [key for key, need in PRESET_VRAM_GB.items() if free >= need],
			}
		)
	return gpus


def _number(text: str) -> float | None:
	"""nvidia-smi 값을 숫자로 바꿔요. WSL 의 전력처럼 못 재는 값("[N/A]")은 None 이에요."""
	try:
		return float(text)
	except ValueError:
		return None


@app.get('/api/gpu')
def gpu_usage() -> list[dict]:
	"""NVIDIA GPU 의 지금 사용률(%) · 메모리(MB) · 온도(°C) · 전력(W)이에요. 학습 화면이 읽어요.

	학습이 잰 VRAM 최고치(torch)와 달리 다른 프로그램까지 GPU 전체가 쓰는 양이에요.
	NVIDIA GPU 가 없으면 빈 목록이에요.
	"""
	keys = ('util', 'memory_used_mb', 'memory_total_mb', 'temperature_c', 'power_w')
	fields = 'name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw'
	return [
		{'name': name} | dict(zip(keys, map(_number, values), strict=True))
		for name, *values in _smi(fields)
	]


def _version(package: str) -> str | None:
	"""설치된 패키지 버전을 읽어요. 없으면 None.

	Args:
		package: 패키지 이름.

	Returns:
		버전 문자열.
	"""
	try:
		return metadata.version(package)
	except metadata.PackageNotFoundError:
		return None


@app.get('/api/env')
def env() -> dict:
	"""환경 점검: GPU · VRAM · 디스크 · 라이브러리 버전과 돌릴 수 있는 프리셋."""
	root = data_path('')
	disk = shutil.disk_usage(root if root.exists() else root.parent)
	packages = [
		*('heimdall-core', 'heimdall-data', 'heimdall-studio'),
		*('torch', 'transformers', 'peft', 'bitsandbytes'),
	]
	return {
		'gpus': _gpus(),
		'data_root': str(root),
		'disk_free_gb': round(disk.free / 1024**3, 1),
		'python': platform.python_version(),
		'os': platform.system(),
		'wsl': 'microsoft' in platform.release().lower(),
		'packages': {package: _version(package) for package in packages},
		'preset_vram_gb': PRESET_VRAM_GB,
	}


@app.post('/api/jobs')
def add_job(body: JobRequest) -> dict:
	"""작업을 줄 세워요. test split 채점은 /api/evalsets/{이름}/open-test 로만 해요."""
	if body.kind not in KINDS:
		kinds = ', '.join(KINDS)
		raise ValueError(
			t(
				f'없는 작업 종류예요: {body.kind}. 가능한 종류: {kinds}',
				f'Unknown job kind: {body.kind}. Known kinds: {kinds}',
			)
		)
	if body.kind == 'evaluate' and body.input.get('split') == 'test':
		raise ValueError(
			t(
				'test split 은 /api/evalsets/{이름}/open-test 로 열어요',
				'Open the test split with /api/evalsets/{name}/open-test',
			)
		)
	with connect() as conn:
		return {'job': enqueue(conn, body.kind, body.input)}


@app.get('/api/jobs')
def list_jobs(
	status: str | None = None,
	limit: int = 50,
	kind: Annotated[list[str] | None, Query()] = None,
) -> list[dict]:
	"""최근 작업부터 돌려줘요. kind 를 여러 번 주면 그 종류들만이에요."""
	with connect() as conn:
		return conn.execute(
			'SELECT * FROM job WHERE (%(status)s::text IS NULL OR status = %(status)s)'
			' AND (%(kind)s::text[] IS NULL OR kind = ANY(%(kind)s))'
			' ORDER BY id DESC LIMIT %(limit)s',
			{'status': status, 'kind': kind, 'limit': min(max(limit, 1), 500)},
		).fetchall()


def _job(job_id: int) -> dict:
	"""작업 줄 하나를 읽어요.

	Args:
		job_id: 작업 id.

	Returns:
		작업 줄.

	Raises:
		LookupError: 없는 작업일 때.
	"""
	with connect() as conn:
		job = conn.execute('SELECT * FROM job WHERE id = %s', (job_id,)).fetchone()
	if job is None:
		raise LookupError(t(f'작업 {job_id} 이 없어요', f'No job {job_id}'))
	return job


@app.get('/api/jobs/{job_id}')
def get_job(job_id: int) -> dict:
	"""작업 하나의 상태 · 진행률 · 결과를 돌려줘요."""
	return _job(job_id)


@app.post('/api/jobs/{job_id}/cancel')
def cancel_job(job_id: int) -> dict:
	"""작업을 취소해요. 이미 끝난 작업은 그대로예요."""
	return {'job': job_id, 'canceled': cancel(job_id)}


class MoveRequest(BaseModel):
	"""대기 순서 바꾸기. up 이면 한 칸 앞으로, 아니면 한 칸 뒤로."""

	up: bool


@app.post('/api/jobs/{job_id}/move')
def move_job(job_id: int, body: MoveRequest) -> dict:
	"""대기 중인 작업을 같은 자원 줄에서 한 칸 옮겨요."""
	return {'job': job_id, 'moved': move(job_id, body.up)}


@app.get('/api/queue')
def queue() -> dict:
	"""두 스튜디오의 작업 큐예요: 도는 것 · 대기 순서대로 · 최근 하루 동안 끝난 것 (50개까지)."""
	with connect() as conn:
		working = conn.execute(
			"SELECT * FROM job WHERE status IN ('running', 'queued')"
			" ORDER BY status = 'queued', COALESCE(queue_order, id), id"
		).fetchall()
		finished = conn.execute(
			"SELECT * FROM job WHERE status IN ('done', 'failed', 'canceled')"
			" AND finished > now() - interval '1 day' ORDER BY finished DESC LIMIT 50"
		).fetchall()
	return {
		'running': [job for job in working if job['status'] == 'running'],
		'queued': [job for job in working if job['status'] == 'queued'],
		'finished': finished,
	}


@app.post('/api/jobs/{job_id}/retry')
def retry_job(job_id: int) -> dict:
	"""실패 · 중지된 작업을 같은 입력으로 새로 줄 세워요 (이미 한 부분은 건너뛰어요)."""
	return {'job': retry(job_id), 'from': job_id}


@app.delete('/api/jobs/{job_id}')
def delete_job(job_id: int) -> dict:
	"""실패 · 중지된 작업의 기록 · 로그를 지워요 (관리자나 시작한 사람). 가져온 데이터는 남아요."""
	forget(job_id)
	return {'deleted': job_id}


@app.get('/api/jobs/{job_id}/log')
def job_log(job_id: int, tail: int = 200) -> dict:
	"""작업 로그의 마지막 줄들을 돌려줘요."""
	path = log_path(job_id)
	lines = path.read_text(encoding='utf-8', errors='replace').splitlines() if path.exists() else []
	return {'job': job_id, 'lines': lines[-max(tail, 1) :]}


@app.get('/api/jobs/{job_id}/metrics')
def job_metrics(job_id: int) -> list[dict]:
	"""작업 로그에서 진행률 줄({"step": ...})만 골라 처음부터 돌려줘요. 학습 그래프용이에요."""
	path = log_path(job_id)
	if not path.exists():
		return []
	with path.open(encoding='utf-8', errors='replace') as log:
		rows = (json_object(line) for line in log if line.startswith('{"step"'))
		return [row for row in rows if row is not None]


class JobChanges:
	"""DB 알림(heimdall_job 채널)을 듣는 스레드 하나가 작업마다 바뀐 횟수를 세고 SSE 를 깨워요.

	보는 화면이 많아도 DB 연결은 이 하나예요. 알림을 놓쳐도 (연결이 끊기는 등) 기다림은
	FALLBACK_S 마다 풀려서 DB 를 다시 읽어요. 기다리는 쪽은 스레드를 잡지 않아요 (async).
	"""

	FALLBACK_S: Final = 5.0
	TICK_S: Final = 0.25

	def __init__(self) -> None:
		"""아직 듣지 않아요. 처음 기다릴 때 스레드를 띄워요."""
		self.start = threading.Lock()
		self.counts: dict[int, int] = {}
		self.thread: threading.Thread | None = None

	def seen(self, job_id: int) -> int:
		"""이 작업이 지금까지 바뀐 횟수예요 (DB 를 읽기 전에 불러요)."""
		with self.start:
			if self.thread is None:
				self.thread = threading.Thread(target=self._listen, daemon=True, name='job-changes')
				self.thread.start()
		return self.counts.get(job_id, 0)

	async def wait(self, job_id: int, seen: int, request: Request) -> bool:
		"""이 작업이 seen 뒤로 바뀌거나 FALLBACK_S 가 지날 때까지 기다려요.

		Returns:
			화면이 연결을 끊었으면 True (그만 보내요).
		"""
		# shortcut: 메모리 숫자를 TICK_S 마다 봐요 (DB 아님), 화면이 수천 개면 asyncio.Event 로
		deadline = time.monotonic() + self.FALLBACK_S
		while time.monotonic() < deadline and self.counts.get(job_id, 0) == seen:
			if await request.is_disconnected():
				return True
			await asyncio.sleep(self.TICK_S)
		return False

	def _listen(self) -> None:
		"""LISTEN 연결을 열어 두고 알림마다 세요. 끊기면 잠깐 쉬고 다시 열어요."""
		while True:
			try:
				with connect() as conn:
					conn.autocommit = True
					conn.execute('LISTEN heimdall_job')
					for notice in conn.notifies():
						key = int(notice.payload)
						self.counts[key] = self.counts.get(key, 0) + 1
			except (psycopg.Error, ValueError):
				logging.getLogger(__name__).warning('작업 알림이 끊겨서 다시 열어요', exc_info=True)
			time.sleep(self.FALLBACK_S)


_changes = JobChanges()


async def _events(job_id: int, request: Request) -> AsyncIterator[str]:
	"""작업 상태가 바뀔 때마다 SSE 이벤트를 내고, 작업이 끝나거나 화면이 닫히면 멈춰요.

	DB 알림으로 깨어나고, 기다리는 동안 API 스레드를 잡지 않아요 (닫힌 탭이 스레드를 붙들면
	API 전체가 멈춰요).

	Args:
		job_id: 작업 id.
		request: 연결이 끊겼는지 보는 요청.

	Yields:
		`data: {...}` 이벤트.
	"""
	last = None
	while True:
		seen = _changes.seen(job_id)
		job = await run_in_threadpool(_job, job_id)
		state = {key: job[key] for key in ('status', 'progress', 'result', 'error')}
		if state != last:
			yield f'data: {json.dumps(state, ensure_ascii=False, default=str)}\n\n'
			last = state
		if job['status'] in ENDED or await _changes.wait(job_id, seen, request):
			return


@app.get('/api/jobs/{job_id}/clips')
def job_clips(job_id: int) -> list[dict]:
	"""채점 작업의 클립별 정규화한 정답 · 인식 결과 · 오류 글자 수예요.

	클립별 기록을 남기기 전에 한 채점은 빈 목록이에요.
	"""
	with connect() as conn:
		return conn.execute(
			'SELECT clip, env, ref, hyp, errors, chars FROM eval_clip WHERE job = %s ORDER BY clip',
			(job_id,),
		).fetchall()


@app.get('/api/jobs/{job_id}/events')
def job_events(job_id: int, request: Request) -> StreamingResponse:
	"""작업 진행 상황을 SSE 로 보내요. 화면을 닫아도 작업은 계속 돌아요."""
	_job(job_id)
	return StreamingResponse(
		_events(job_id, request),
		media_type='text/event-stream',
		headers={'Cache-Control': 'no-cache'},
	)


@app.post('/api/experiments')
def add_experiment(body: ExperimentInput) -> dict:
	"""실험을 만들어요 (config.yaml · env.lock). 학습은 /api/experiments/{id}/train 으로 해요."""
	created = create_experiment(body)
	note(experiment=created['id'])
	return created


@app.get('/api/experiments')
def list_experiments() -> list[dict]:
	"""실험 목록을 최근 것부터 돌려줘요. run 상태도 같이 줘요."""
	with connect() as conn:
		return conn.execute(
			"SELECT e.*, COALESCE((SELECT json_agg(json_build_object('id', r.id, 'seed', r.seed,"
			" 'status', r.status) ORDER BY r.seed) FROM run r WHERE r.experiment = e.id), '[]')"
			' AS runs FROM experiment e ORDER BY e.id DESC'
		).fetchall()


def _experiment(conn: psycopg.Connection[DictRow], experiment_id: int) -> dict:
	"""실험 줄 하나를 읽어요.

	Args:
		conn: 열린 연결.
		experiment_id: 실험 id.

	Returns:
		실험 줄.

	Raises:
		LookupError: 없는 실험일 때.
	"""
	row = conn.execute('SELECT * FROM experiment WHERE id = %s', (experiment_id,)).fetchone()
	if row is None:
		raise LookupError(t(f'실험 {experiment_id} 이 없어요', f'No experiment {experiment_id}'))
	return row


@app.get('/api/experiments/{experiment_id}')
def get_experiment(experiment_id: int) -> dict:
	"""실험 하나와 run 들을 돌려줘요."""
	with connect() as conn:
		row = _experiment(conn, experiment_id)
		runs = conn.execute(
			'SELECT * FROM run WHERE experiment = %s ORDER BY seed', (experiment_id,)
		).fetchall()
	return {**row, 'runs': runs}


@app.get('/api/experiments/{a}/diff/{b}')
def diff_experiments(a: int, b: int) -> dict:
	"""두 실험의 config 에서 다른 값을 돌려줘요. 2개 이상이면 화면이 경고해요."""
	with connect() as conn:
		changes = diff(_experiment(conn, a)['config'], _experiment(conn, b)['config'])
	return {'a': a, 'b': b, 'changes': changes}


@app.post('/api/experiments/{experiment_id}/train')
def train_experiment(experiment_id: int) -> dict:
	"""실험의 시드마다 학습 작업을 줄 세워요. 이미 끝난 시드는 건너뛰어요."""
	with connect() as conn:
		row = _experiment(conn, experiment_id)
		done = {
			r['seed']
			for r in conn.execute(
				"SELECT seed FROM run WHERE experiment = %s AND status = 'done'", (experiment_id,)
			).fetchall()
		}
		jobs = [
			enqueue(conn, 'train', {'experiment': experiment_id, 'seed': seed})
			for seed in row['seeds']
			if seed not in done
		]
	return {'jobs': jobs}


@app.post('/api/experiments/{experiment_id}/bench')
def bench_experiment(experiment_id: int) -> dict:
	"""20스텝으로 예상 시간 · VRAM 을 재는 작업을 줄 세워요."""
	with connect() as conn:
		row = _experiment(conn, experiment_id)
		return {
			'job': enqueue(conn, 'bench', {'experiment': experiment_id, 'seed': row['seeds'][0]})
		}


@app.get('/api/models')
def list_models(experiment: int | None = None) -> list[dict]:
	"""모델 버전을 최근 것부터 돌려줘요.

	학습에서 바로 나온 모델은 실험 · 시드도 줘요. 합치기 · 변환한 모델은 parent 로 따라가요.
	language 는 학습한 실험의 언어예요 (실험에서 나오지 않은 모델은 None).
	"""
	with connect() as conn:
		rows = conn.execute(
			'SELECT m.*, r.experiment, r.seed FROM model_version m LEFT JOIN run r ON r.id = m.run'
			' WHERE %(experiment)s::bigint IS NULL OR r.experiment = %(experiment)s'
			' ORDER BY m.id DESC',
			{'experiment': experiment},
		).fetchall()
		languages = model_languages(conn)
	return [{**row, 'language': languages.get(row['id'])} for row in rows]


@app.post('/api/models/{model_id}/merge')
def merge_model(model_id: int) -> dict:
	"""LoRA 모델을 베이스에 합치는 작업을 줄 세워요."""
	with connect() as conn:
		return {'job': enqueue(conn, 'merge', MergeInput(model_version=model_id))}


class ConvertRequest(BaseModel):
	"""변환 요청. evalset · rulebook 을 주면 변환 뒤 dev 채점을 이어서 해요."""

	quantization: str = 'int8'
	evalset: str | None = None
	rulebook: str | None = None


@app.post('/api/models/{model_id}/convert')
def convert_model(model_id: int, body: ConvertRequest) -> dict:
	"""CT2 변환 작업을 줄 세워요."""
	request = ConvertInput.model_validate({'model_version': model_id, **body.model_dump()})
	with connect() as conn:
		return {'job': enqueue(conn, 'convert', request)}


@app.get('/api/scores')
def list_scores(
	model_version: int | None = None, evalset: str | None = None, split: str | None = None
) -> list[dict]:
	"""채점 결과를 최근 것부터 돌려줘요. env 가 빈 줄이 전체 CER 이에요."""
	with connect() as conn:
		return conn.execute(
			'SELECT * FROM score WHERE (%(mv)s::bigint IS NULL OR model_version = %(mv)s)'
			' AND (%(evalset)s::text IS NULL OR evalset = %(evalset)s)'
			' AND (%(split)s::text IS NULL OR split = %(split)s) ORDER BY id DESC LIMIT 500',
			{'mv': model_version, 'evalset': evalset, 'split': split},
		).fetchall()


WEB_ENV: Final = 'HEIMDALL_WEB'
"""빌드한 화면 폴더(web/dist)를 바꿀 때 쓰는 환경변수."""

# API 경로를 다 붙인 뒤에 걸어야 /api 가 화면 파일보다 먼저 맞아요
_web = Path(os.environ.get(WEB_ENV, Path(__file__).parents[5] / 'web' / 'dist'))
if _web.is_dir():
	app.mount('/', StaticFiles(directory=_web, html=True), name='web')
