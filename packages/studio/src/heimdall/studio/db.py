"""스튜디오 테이블(실험 · 학습 run · 모델 · 점수 · 작업 큐 · 용어 사전)과 DB 연결.

데이터 기록 테이블(출처 · 녹음 · 클립)은 `heimdall.data.db` 에 있고, 여기서는 그 뒤에 덧붙여요.
작업 큐는 pgmq 확장 없이 job 테이블 하나로 해요 (`heimdall.studio.jobs`).
"""

from contextvars import ContextVar
from typing import Final

import psycopg
from psycopg.rows import DictRow

from heimdall.data import db

SCHEMA: Final = (
	db.SCHEMA
	+ """
CREATE TABLE IF NOT EXISTS experiment (
	id bigserial PRIMARY KEY,
	parent bigint REFERENCES experiment (id),
	changes jsonb NOT NULL DEFAULT '[]',
	config jsonb NOT NULL,
	dataset text NOT NULL,
	evalset text NOT NULL,
	rulebook text NOT NULL,
	seeds jsonb NOT NULL,
	location text NOT NULL DEFAULT 'local' CHECK (location IN ('local', 'cloud')),
	note text NOT NULL DEFAULT '',
	created timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS run (
	id bigserial PRIMARY KEY,
	experiment bigint NOT NULL REFERENCES experiment (id),
	seed integer NOT NULL,
	status text NOT NULL DEFAULT 'queued',
	final text,
	UNIQUE (experiment, seed)
);
CREATE TABLE IF NOT EXISTS model_version (
	id bigserial PRIMARY KEY,
	run bigint REFERENCES run (id),
	parent bigint REFERENCES model_version (id),
	kind text NOT NULL,
	path text NOT NULL,
	created timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS job (
	id bigserial PRIMARY KEY,
	kind text NOT NULL,
	input jsonb NOT NULL,
	resource text NOT NULL CHECK (resource IN ('cpu', 'gpu')),
	status text NOT NULL DEFAULT 'queued'
		CHECK (status IN ('queued', 'running', 'done', 'failed', 'canceled')),
	progress jsonb,
	result jsonb,
	error text,
	attempts integer NOT NULL DEFAULT 0,
	created timestamptz NOT NULL DEFAULT now(),
	started timestamptz,
	heartbeat timestamptz,
	finished timestamptz
);
CREATE INDEX IF NOT EXISTS job_queue ON job (resource, status, id);
CREATE INDEX IF NOT EXISTS job_finished ON job (finished DESC)
	WHERE status IN ('done', 'failed', 'canceled');
CREATE TABLE IF NOT EXISTS score (
	id bigserial PRIMARY KEY,
	job bigint REFERENCES job (id),
	model text NOT NULL,
	model_version bigint REFERENCES model_version (id),
	evalset text NOT NULL,
	split text NOT NULL,
	env text NOT NULL DEFAULT '',
	engine text NOT NULL,
	cer double precision NOT NULL,
	low double precision NOT NULL,
	high double precision NOT NULL,
	clips integer NOT NULL,
	created timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS eval_clip (
	job bigint NOT NULL REFERENCES job (id),
	clip text NOT NULL,
	env text NOT NULL DEFAULT '',
	ref text NOT NULL,
	hyp text NOT NULL,
	errors integer NOT NULL,
	chars integer NOT NULL,
	PRIMARY KEY (job, clip)
);
CREATE TABLE IF NOT EXISTS term_list (
	term text PRIMARY KEY,
	created timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS setting (
	name text PRIMARY KEY,
	value jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS app_user (
	id bigserial PRIMARY KEY,
	name text NOT NULL UNIQUE,
	role text NOT NULL CHECK (role IN ('admin', 'member')),
	password jsonb NOT NULL,
	created timestamptz NOT NULL DEFAULT now(),
	last_login timestamptz
);
CREATE TABLE IF NOT EXISTS session (
	id text PRIMARY KEY,
	user_id bigint NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
	expires timestamptz NOT NULL,
	created timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE experiment ADD COLUMN IF NOT EXISTS created_by text;
ALTER TABLE job ADD COLUMN IF NOT EXISTS created_by text;
CREATE TABLE IF NOT EXISTS audit_log (
	id bigserial PRIMARY KEY,
	at timestamptz NOT NULL DEFAULT now(),
	actor text,
	ip text NOT NULL DEFAULT '',
	action text NOT NULL,
	target text NOT NULL DEFAULT '',
	status integer NOT NULL,
	detail jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS audit_log_at ON audit_log (at);
ALTER TABLE job ADD COLUMN IF NOT EXISTS queue_order bigint;
CREATE TABLE IF NOT EXISTS lm_experiment (
	id bigserial PRIMARY KEY,
	kind text NOT NULL CHECK (kind IN ('pretrain', 'sft')),
	config jsonb NOT NULL,
	note text NOT NULL DEFAULT '',
	created_by text,
	created timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS lm_run (
	id bigserial PRIMARY KEY,
	experiment bigint NOT NULL REFERENCES lm_experiment (id),
	seed integer NOT NULL,
	status text NOT NULL DEFAULT 'queued',
	final text,
	UNIQUE (experiment, seed)
);
CREATE TABLE IF NOT EXISTS lm_recipe (
	id bigserial PRIMARY KEY,
	name text NOT NULL,
	docs jsonb NOT NULL,
	model text NOT NULL,
	chunk integer NOT NULL,
	per_chunk integer NOT NULL,
	lang text NOT NULL,
	job bigint,
	saved text,
	created_by text,
	created timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS lm_draft (
	id bigserial PRIMARY KEY,
	recipe bigint NOT NULL REFERENCES lm_recipe (id),
	source text NOT NULL,
	chunk_no integer NOT NULL,
	chunk text NOT NULL,
	question text NOT NULL,
	answer text NOT NULL,
	prob real NOT NULL,
	state text NOT NULL DEFAULT 'draft' CHECK (state IN ('draft', 'ok', 'dropped')),
	edited boolean NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS lm_draft_recipe ON lm_draft (recipe, id);
CREATE TABLE IF NOT EXISTS lm_answer (
	id bigserial PRIMARY KEY,
	model text NOT NULL,
	messages jsonb NOT NULL,
	edited boolean NOT NULL DEFAULT false,
	exported text,
	created_by text,
	created timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS lm_vote (
	id bigserial PRIMARY KEY,
	messages jsonb NOT NULL,
	answers jsonb NOT NULL,
	picked integer NOT NULL,
	exported text,
	created_by text,
	created timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE lm_vote ALTER COLUMN picked DROP NOT NULL;
ALTER TABLE lm_run ADD COLUMN IF NOT EXISTS expert_names jsonb NOT NULL DEFAULT '{}';
ALTER TABLE lm_vote ADD COLUMN IF NOT EXISTS outcome text NOT NULL DEFAULT 'pick';

CREATE TABLE IF NOT EXISTS lm_pair_draft (
	id bigserial PRIMARY KEY,
	job bigint NOT NULL REFERENCES job(id) ON DELETE CASCADE,
	messages jsonb NOT NULL,
	answers jsonb NOT NULL,
	vote bigint REFERENCES lm_vote(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS lm_bench_model (
	name text PRIMARY KEY,
	created timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS lm_bench_alias (
	name text PRIMARY KEY,
	canonical text NOT NULL
);
CREATE OR REPLACE FUNCTION job_changed() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
	PERFORM pg_notify('heimdall_job', NEW.id::text);
	RETURN NULL;
END
$$;
CREATE OR REPLACE TRIGGER job_changed AFTER UPDATE ON job FOR EACH ROW
WHEN (
	OLD.status IS DISTINCT FROM NEW.status OR OLD.progress IS DISTINCT FROM NEW.progress
	OR OLD.result IS DISTINCT FROM NEW.result OR OLD.error IS DISTINCT FROM NEW.error
)
EXECUTE FUNCTION job_changed();
CREATE TABLE IF NOT EXISTS lm_bench_score (
	id bigserial PRIMARY KEY,
	model text NOT NULL,
	benchmark text NOT NULL,
	score double precision NOT NULL,
	source text NOT NULL,
	note text NOT NULL DEFAULT '',
	created_by text,
	created timestamptz NOT NULL DEFAULT now()
);
"""
)
"""데이터 기록 테이블 + 스튜디오 테이블.

score 의 env 가 빈 줄은 전체 CER 이에요. eval_clip 은 채점 작업 하나의 클립별 정답 · 인식 결과예요.
term_list 는 바로 테스트 때 hotwords 로 넘기는 용어 사전이에요. setting 은 비밀이 아닌 화면 설정
(도우미 공급자 · 모델)이에요. 키는 DB 에 두지 않아요. app_user 는 로그인 계정(이름 · 역할 ·
scrypt 비밀번호 해시)이고, session 은 쿠키 토큰의 SHA-256 만 남겨요 (`heimdall.studio.auth`).
experiment · job 의 created_by 는 만든 사람 이름이에요 (계정 없는 모드면 비어요). audit_log 는
누가 무엇을 바꿨는지 남기는 감사 기록이에요 (`heimdall.studio.audit`, 90일).
job 의 queue_order 는 대기 순서예요 (비면 id 순서, 화면의 ↑↓ 가 바꿔요). lm_experiment · lm_run 은
LM Studio 의 학습 레시피 · 시드별 학습이에요. STT 실험과 모양이 달라서 따로 둬요
(docs/lm-studio.md). lm_run 의 expert_names 는 사람이 붙인 MoE 전문가 역할 이름
{"레이어:전문가": 이름} 이에요. lm_answer 는 채팅해 보기에서 저장한 답(대화째)이고,
exported 는 학습 데이터로 내보낸 파일이에요.
lm_recipe 는 데이터 레시피(문서 · 초안을 쓸 로컬 모델 · 나누기)이고, lm_draft 는
그 초안(질문 · 답 · 답 확률)과 검수 상태예요. saved 는 승인한 초안으로 만든 학습 데이터예요.
lm_vote 는 블라인드 투표 하나(질문까지의 대화 · 모델마다 답 · 고른 답 번호)이고, exported 는
DPO 선호 쌍으로 내보낸 파일이에요. outcome 이 tie(비슷해요) · bad(다 별로예요)면 picked 가 비고 쌍이
안 돼요. lm_pair_draft 는 선호 쌍 레시피(lm_pairs 작업)가 쓴 후보(질문까지 대화 · 모델마다 답)이고,
사람이 고르면 lm_vote 에 투표로 남기고 vote 에 그 번호를 적어요.
lm_bench_model 은 모델 비교 화면에 더한 공개 모델(Hugging Face 이름)이고, lm_bench_score 는 사람이
모델 카드 · 리더보드에서 옮겨 적은 공개 벤치마크 점수와 출처 주소예요 (이 PC 에서 잰
bits per byte 는 출처가 heimdall:job/<작업 id>). lm_bench_alias 는 사람이 같은 벤치마크로 묶은
이름(견줄 열쇠 → 대표 이름)이에요.
job 의 상태 · 진행률 · 결과 · 오류가 바뀌면 트리거가 heimdall_job 채널로 작업 id 를 알려요
(API 의 SSE 가 DB 를 1초마다 다시 읽지 않고 기다려요).
"""

ACTOR: Final[ContextVar[str | None]] = ContextVar('actor', default=None)
"""지금 요청한 사람 이름이에요. API 미들웨어 · 워커가 정하고, 작업 · 실험의 created_by 로 남겨요."""

ADMIN: Final[ContextVar[bool]] = ContextVar('admin', default=True)
"""지금 요청이 관리자 일을 해도 되는지예요. API 미들웨어가 정해요 (워커 · CLI 는 그대로 True)."""

AUDIT: Final[ContextVar[dict | None]] = ContextVar('audit', default=None)
"""이번 요청의 감사 기록에 덧붙일 값이에요. 미들웨어가 빈 dict 를 두고 처리기가 채워요."""


def note(**values: object) -> None:
	"""이번 요청의 감사 기록에 값을 덧붙여요 (비밀은 넣지 않아요). 요청 밖이면 아무것도 안 해요."""
	detail = AUDIT.get()
	if detail is not None:
		detail.update(values)


def note_job(job: int, kind: str) -> None:
	"""이번 요청이 줄 세운 작업을 감사 기록에 덧붙여요 (한 요청에 여러 개일 수 있어요)."""
	detail = AUDIT.get()
	if detail is not None:
		detail.setdefault('jobs', []).append({'id': job, 'kind': kind})


def connect() -> psycopg.Connection[DictRow]:
	"""DB 에 연결해요. 처음이면 데이터 · 스튜디오 테이블을 모두 만들어요.

	Returns:
		줄을 dict 로 돌려주는 연결.
	"""
	return db.connect(SCHEMA)
