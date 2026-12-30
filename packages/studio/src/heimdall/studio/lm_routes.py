"""스튜디오 API 의 LM Studio 쪽: LM 실험 · 학습 줄 세우기 · run 기록 · GRPO 문제 · 기법 카드.

실험은 config.yaml 한 파일이에요 (lm/experiments/NNN/config.yaml). 학습 코어(heimdall-lm)가 쓰는
설정 모양으로 검사한 뒤 저장해서, 학습 프로세스가 같은 파일을 그대로 읽어요. run 기록(진행 줄 ·
체크포인트마다 쓴 글)은 학습 코어가 run 폴더에 남긴 파일을 그대로 읽어요.
"""

import base64
import json
import random
import re
import struct
import urllib.request
import zlib
from pathlib import Path
from typing import Final, Literal
from xml.etree import ElementTree

import yaml
from fastapi import APIRouter, Query
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field, ValidationError

from heimdall.core.config import data_path
from heimdall.core.i18n import t
from heimdall.lm.config import PretrainConfig, SftConfig
from heimdall.lm.reward import Reward, correct, final_answer, gold_answer, read_problems, score
from heimdall.lm.techniques import Technique, techniques
from heimdall.studio.assistant import ask_text
from heimdall.studio.db import ACTOR, ADMIN, connect
from heimdall.studio.jobs import HUB_MODEL, LmTrainInput, enqueue, lm_experiment_dir

router = APIRouter(prefix='/api/lm')
"""LM Studio 엔드포인트 묶음."""

CONFIGS = {'pretrain': PretrainConfig, 'sft': SftConfig}
"""실험 종류 → 학습 코어의 설정 모양."""

PATHS = {'pretrain': ('dataset',), 'sft': ('train', 'eval', 'adapter')}
"""실험 종류마다 데이터 폴더 기준 경로인 설정 칸."""


class LmExperimentInput(BaseModel):
	"""새 LM 실험.

	Attributes:
		kind: pretrain = 처음부터 학습, sft = 공개 모델 다듬기.
		config: config.yaml 내용 (학습 코어의 설정 모양).
		note: 무엇을 해 보는지 한 줄.
	"""

	kind: Literal['pretrain', 'sft']
	config: dict
	note: str = Field(default='', max_length=500)


class LmTrainRequest(BaseModel):
	"""학습 줄 세우기."""

	seed: int = Field(1, ge=0)
	resume: bool = False


def _inside_data(path: str) -> bool:
	"""데이터 폴더 안 경로인지예요 (.. 이나 링크로 밖을 가리키면 밖이에요)."""
	return data_path(path).resolve().is_relative_to(data_path('.').resolve())


def _check_paths(kind: str, config: PretrainConfig | SftConfig) -> None:
	"""관리자가 아닌 사람이 서버의 아무 파일이나 학습에 넣지 못하게 해요.

	Raises:
		PermissionError: 데이터 폴더 밖 경로 · 허깅페이스 이름이 아닌 베이스일 때 (403).
	"""
	values = config.model_dump()
	paths = [values[name] for name in PATHS[kind] if values.get(name)]
	base = values.get('base')
	outside = [path for path in paths if not _inside_data(path)]
	if base and not (HUB_MODEL.match(base) or _inside_data(base)):
		outside.append(base)
	if outside:
		raise PermissionError(
			t(
				f'데이터 폴더 밖 경로는 관리자만 써요: {", ".join(outside)}',
				f'Only admins use paths outside the data folder: {", ".join(outside)}',
			)
		)


@router.post('/experiments')
def add_experiment(body: LmExperimentInput) -> dict:
	"""LM 실험을 만들어요: 설정을 검사하고 config.yaml 을 써요 (안 적은 값은 기본값으로)."""
	config = CONFIGS[body.kind].model_validate(body.config)
	if not ADMIN.get():
		_check_paths(body.kind, config)
	values = config.model_dump(mode='json')
	with connect() as conn:
		row = conn.execute(
			'INSERT INTO lm_experiment (kind, config, note, created_by) VALUES (%s, %s, %s, %s)'
			' RETURNING id',
			(body.kind, Jsonb(values), body.note, ACTOR.get()),
		).fetchone()
		assert row is not None
		folder = lm_experiment_dir(row['id'])
		folder.mkdir(parents=True, exist_ok=True)
		text = yaml.safe_dump(values, allow_unicode=True, sort_keys=False)
		(folder / 'config.yaml').write_text(text, encoding='utf-8')
	return {'id': row['id']}


@router.get('/experiments')
def list_experiments() -> list[dict]:
	"""LM 실험을 최근 것부터 돌려줘요. 시드별 run 과 가장 최근 학습 작업도 같이요.

	run 의 cloud 는 이 PC 학습 작업 없이 들어온 run (클라우드 결과 가져오기) 이에요.
	"""
	with connect() as conn:
		return conn.execute(
			'SELECT e.*,'
			" COALESCE((SELECT jsonb_agg(to_jsonb(r) || jsonb_build_object('cloud', NOT EXISTS ("
			" SELECT 1 FROM job j WHERE j.kind IN ('lm_pretrain', 'lm_sft')"
			" AND (j.input->>'experiment')::bigint = r.experiment"
			" AND (j.input->>'seed')::int = r.seed)) ORDER BY r.seed) FROM lm_run r"
			' WHERE r.experiment = e.id),'
			" '[]') AS runs,"
			" (SELECT jsonb_build_object('id', j.id, 'status', j.status, 'seed', j.input->'seed')"
			" FROM job j WHERE j.kind IN ('lm_pretrain', 'lm_sft')"
			" AND (j.input->>'experiment')::bigint = e.id"
			' ORDER BY j.id DESC LIMIT 1) AS last_job'
			' FROM lm_experiment e ORDER BY e.id DESC'
		).fetchall()


def _experiment_kind(experiment: int) -> str:
	"""실험 종류예요.

	Raises:
		LookupError: 없는 실험일 때.
	"""
	with connect() as conn:
		row = conn.execute('SELECT kind FROM lm_experiment WHERE id = %s', (experiment,)).fetchone()
	if row is None:
		raise LookupError(t(f'LM 실험 {experiment} 이 없어요', f'No LM experiment {experiment}'))
	return row['kind']


@router.post('/experiments/{experiment}/train')
def train(experiment: int, body: LmTrainRequest) -> dict:
	"""실험을 시드 하나로 학습하게 줄 세워요. GPU 가 비면 시작해요."""
	kind = _experiment_kind(experiment)
	request = LmTrainInput(experiment=experiment, seed=body.seed, resume=body.resume)
	with connect() as conn:
		return {'job': enqueue(conn, f'lm_{kind}', request)}


def _rows(path: Path) -> list[dict]:
	"""jsonl 파일의 줄들이에요. 없으면 빈 목록이에요 (학습이 아직 시작 전)."""
	if not path.exists():
		return []
	lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
	return [json.loads(line) for line in lines if line.strip()]


@router.get('/experiments/{experiment}/runs/{seed}')
def run_record(experiment: int, seed: int) -> dict:
	"""run 폴더의 기록이에요: 실행 환경(env.json) · 체크포인트마다 평가 손실과 쓴 글.

	MoE 면 마지막 진행 줄의 레이어별 전문가 사용률(experts)도 줘요. 다른 run 과 나란히 보려고요.
	"""
	_experiment_kind(experiment)
	folder = lm_experiment_dir(experiment) / 'runs' / f'seed-{seed}'
	env = folder / 'env.json'
	usage = [row['experts'] for row in _rows(folder / 'metrics.jsonl') if 'experts' in row]
	with connect() as conn:
		names = conn.execute(
			'SELECT expert_names FROM lm_run WHERE experiment = %s AND seed = %s',
			(experiment, seed),
		).fetchone()
	return {
		'env': json.loads(env.read_text(encoding='utf-8')) if env.exists() else None,
		'samples': _rows(folder / 'samples.jsonl'),
		'experts': usage[-1] if usage else None,
		'expert_names': names['expert_names'] if names else {},
	}


class ExpertName(BaseModel):
	"""전문가 하나의 역할 이름 (예: 조사 · 숫자). 비우면 지워요."""

	name: str = Field(max_length=40)


@router.put('/experiments/{experiment}/runs/{seed}/experts/{layer}/{expert}')
def name_expert(experiment: int, seed: int, layer: int, expert: int, body: ExpertName) -> dict:
	"""MoE 전문가에 사람이 본 역할 이름을 붙여요 (레이어마다 따로, 번호는 0 부터).

	Raises:
		LookupError: 그런 run 이 없을 때.
	"""
	key, name = f'{layer}:{expert}', body.name.strip()
	change = (
		'expert_names || jsonb_build_object(%s::text, %s::text)' if name else 'expert_names - %s'
	)
	values = (key, name) if name else (key,)
	with connect() as conn:
		row = conn.execute(
			f'UPDATE lm_run SET expert_names = {change}'
			' WHERE experiment = %s AND seed = %s RETURNING expert_names',
			(*values, experiment, seed),
		).fetchone()
	if row is None:
		raise LookupError(
			t(f'#{experiment} 시드 {seed} run 이 없어요', f'No run #{experiment} seed {seed}')
		)
	return row['expert_names']


MY_CARDS: Final = 'lm/techniques'
"""내가 더한 논문 카드 폴더 (데이터 폴더 기준). 스위치는 코드에만 있어서 설명만 있어요."""

CARD_ID: Final = r'^[a-z0-9][a-z0-9-]{0,59}$'
"""카드 id (파일 이름) 모양."""

ARXIV: Final = re.compile(r'arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})')
"""arXiv 주소에서 논문 번호를 찾아요."""

ATOM: Final = '{http://www.w3.org/2005/Atom}'

CARD_GUIDE: Final = """논문 정보를 읽고 기법 카드 초안을 JSON 객체 하나로만 답해요
(설명 · 코드 블록 없이).
키: name (기법 이름, 짧게), group (arch = 모델 구조 · moe · train = 학습 · post = 사후학습 중 하나),
paper (저자 · 논문 또는 회사 · 연도),
fits ("ok" = 8GB GPU 에서 작은 모델로 해 볼 수 있음, "small" = 0.6B 안팎까지만),
title · idea · metric ({"ko": 한국어 해요체, "en": English}), cautions ([{"ko", "en"}] 0 ~ 3개).
idea 는 핵심을 두세 문장으로, metric 은 켜고 끈 학습을 무엇으로 비교할지 한 줄로 써요.
논문에 없는 숫자를 지어내지 않아요."""
"""도우미에게 카드 초안을 받을 때 쓰는 안내."""


def _my_cards() -> list[dict]:
	"""내가 더한 카드예요 (mine 표시)."""
	cards = []
	for path in sorted(data_path(MY_CARDS).glob('*.yaml')):
		values = yaml.safe_load(path.read_text(encoding='utf-8'))
		cards.append(
			{**Technique.model_validate({**values, 'id': path.stem}).model_dump(), 'mine': True}
		)
	return cards


@router.get('/techniques')
def technique_cards() -> list[dict]:
	"""기법 라이브러리 카드예요 (두 언어를 같이 줘요). 내가 더한 카드는 뒤에 와요."""
	return [card.model_dump() for card in techniques()] + _my_cards()


class CardDraftRequest(BaseModel):
	"""논문 카드 초안 요청.

	Attributes:
		url: 논문 주소.
		text: 초록 · 본문 일부. 비우면 arXiv 주소에서 초록을 받아요.
	"""

	url: str = Field(min_length=8, max_length=500, pattern=r'^https?://')
	text: str = Field('', max_length=20000)


def _arxiv_abstract(url: str) -> str:
	"""arXiv 논문의 제목 · 초록이에요 (arXiv 주소가 아니면 빈 글)."""
	found = ARXIV.search(url)
	if not found:
		return ''
	query = f'https://export.arxiv.org/api/query?id_list={found.group(1)}'
	with urllib.request.urlopen(query, timeout=15) as reply:
		entry = ElementTree.fromstring(reply.read()).find(f'{ATOM}entry')
	if entry is None:
		return ''
	return '\n\n'.join(entry.findtext(f'{ATOM}{key}', '').strip() for key in ('title', 'summary'))


def _card_values(reply: str) -> dict:
	"""도우미 답에서 JSON 객체를 꺼내요.

	Raises:
		ValueError: JSON 객체가 없거나 깨졌을 때.
	"""
	start, end = reply.find('{'), reply.rfind('}')
	try:
		values = json.loads(reply[start : end + 1]) if 0 <= start < end else None
	except json.JSONDecodeError:
		values = None
	if not isinstance(values, dict):
		raise ValueError(
			t('도우미 답에서 카드를 못 찾았어요. 다시 해 주세요', 'No card in the reply; try again')
		)
	return values


def _card_id(name: str) -> str:
	"""이름에서 카드 id 를 만들어요 (한글뿐이면 paper)."""
	slug = re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')[:60]
	return slug or 'paper'


@router.post('/techniques/draft')
def draft_card(body: CardDraftRequest) -> dict:
	"""도우미가 논문 카드 초안을 만들어요. 저장하지 않아요 (사람이 고친 뒤 저장해요).

	Raises:
		ValueError: 초록이 없거나 도우미 답이 카드 모양이 아닐 때.
	"""
	text = body.text.strip() or _arxiv_abstract(body.url)
	if not text:
		raise ValueError(
			t(
				'논문 초록을 붙여 넣어 주세요 (arXiv 주소면 자동으로 받아요)',
				'Paste the abstract (fetched automatically for arXiv links)',
			)
		)
	values = _card_values(ask_text(CARD_GUIDE, f'주소: {body.url}\n\n{text}'))
	values.update(url=body.url, switch=None, preset=None, id=_card_id(str(values.get('name', ''))))
	try:
		return Technique.model_validate(values).model_dump()
	except ValidationError as e:
		raise ValueError(
			t(
				f'카드 모양이 아니에요: {e.errors()[0]["loc"]}',
				f'Not a card: {e.errors()[0]["loc"]}',
			)
		) from e


@router.post('/techniques')
def save_card(card: Technique) -> dict:
	"""고친 카드 초안을 저장해요. 스위치 · 프리셋은 비워요 (켜고 끄려면 코드가 필요해요).

	Raises:
		ValueError: id 모양이 틀렸을 때.
		FileExistsError: 같은 id 의 카드가 있을 때.
	"""
	if not re.match(CARD_ID, card.id):
		raise ValueError(
			t(
				'id 는 영어 소문자 · 숫자 · - 로 60자까지예요',
				'id: lowercase letters, digits and -, up to 60',
			)
		)
	if (
		card.id in {one.id for one in techniques()}
		or (data_path(MY_CARDS) / f'{card.id}.yaml').exists()
	):
		raise FileExistsError(t(f'{card.id} 카드가 이미 있어요', f'Card {card.id} already exists'))
	values = card.model_dump(exclude={'id', 'switch', 'preset'})
	folder = data_path(MY_CARDS)
	folder.mkdir(parents=True, exist_ok=True)
	(folder / f'{card.id}.yaml').write_text(
		yaml.safe_dump(values, allow_unicode=True, sort_keys=False), encoding='utf-8'
	)
	return {**card.model_dump(), 'switch': None, 'preset': None, 'mine': True}


@router.delete('/techniques/{card_id}')
def delete_card(card_id: str) -> dict:
	"""내가 더한 카드를 지워요 (코드에 있는 카드는 못 지워요).

	Raises:
		FileNotFoundError: 내가 더한 카드가 아닐 때.
	"""
	path = data_path(MY_CARDS) / f'{card_id}.yaml'
	if not re.match(CARD_ID, card_id) or not path.exists():
		raise FileNotFoundError(
			t(f'내가 더한 카드 {card_id} 가 없어요', f'No added card {card_id}')
		)
	path.unlink()
	return {'deleted': card_id}


def _jsonl(folder: str) -> list[str]:
	"""lm/<folder> 아래 jsonl 파일들이에요 (데이터 폴더 기준 경로)."""
	root = data_path('lm') / folder
	return sorted(str(path.relative_to(data_path('.'))) for path in root.rglob('*.jsonl'))


@router.get('/sources')
def sources() -> dict:
	"""고를 데이터예요: 토큰 데이터셋 · 토크나이저 · 대화(SFT) · 선호 쌍(DPO) · 문제(GRPO)."""
	datasets = sorted(
		str(path.parent.relative_to(data_path('.')))
		for path in (data_path('lm') / 'datasets').glob('*/info.json')
	)
	tokenizers = sorted(
		str(path.relative_to(data_path('.')))
		for path in (data_path('lm') / 'tokenizers').glob('*.json')
	)
	return {
		'datasets': datasets,
		'tokenizers': tokenizers,
		'chats': _jsonl('sft'),
		'pairs': _jsonl('dpo'),
		'problems': _jsonl('grpo'),
	}


ARITHMETIC = 'lm/grpo/arithmetic'
"""예시 문제 폴더 (train.jsonl 400 · eval.jsonl 40)."""


def _arithmetic(pick: random.Random) -> dict:
	"""두 자리 수끼리 곱하고 더하거나 빼는 문제 하나예요. 마지막 줄에 숫자만 쓰게 해요.

	한 자리 수를 곱하면 0.6B 도 거의 다 맞혀서, 답끼리 견줄 게 없어 GRPO 가 배우지 못해요.
	"""
	a, b, c = pick.randint(11, 99), pick.randint(11, 99), pick.randint(1, 50)
	op, value = pick.choice([('+', a * b + c), ('−', a * b - c)])
	return {
		'question': f'{a} × {b} {op} {c} 는 얼마예요? 풀이 뒤 마지막 줄에 숫자만 써 주세요.',
		'answer': str(value),
	}


@router.post('/grpo/sample')
def grpo_sample() -> dict:
	"""예시 GRPO 문제(두 자리 수 곱셈 + 덧셈 · 뺄셈)를 만들어요. 시드가 같아 늘 같아요."""
	pick = random.Random(0)
	rows = [_arithmetic(pick) for _ in range(440)]
	folder = data_path(ARITHMETIC)
	folder.mkdir(parents=True, exist_ok=True)
	for name, part in (('train', rows[:400]), ('eval', rows[400:])):
		lines = [json.dumps(row, ensure_ascii=False) for row in part]
		(folder / f'{name}.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
	return {'train': f'{ARITHMETIC}/train.jsonl', 'eval': f'{ARITHMETIC}/eval.jsonl'}


COLORS: Final = {
	'빨강': (220, 38, 38),
	'파랑': (37, 99, 235),
	'초록': (22, 163, 74),
	'노랑': (250, 204, 21),
	'검정': (17, 17, 17),
	'하양': (250, 250, 250),
	'주황': (249, 115, 22),
	'보라': (147, 51, 234),
}
"""이미지 예시 문제의 색 이름과 RGB 예요."""

PICTURES = 'lm/grpo/colors'
"""이미지 예시 문제 폴더 (images/ · train.jsonl · eval.jsonl)."""


def two_colors_png(left: tuple[int, int, int], right: tuple[int, int, int]) -> bytes:
	"""왼쪽 · 오른쪽 절반이 다른 색인 96×64 PNG 예요 (Pillow 없이 표준 라이브러리로)."""
	width, height = 96, 64
	row = b'\x00' + bytes(left) * (width // 2) + bytes(right) * (width // 2)
	pixels = zlib.compress(row * height)

	def chunk(kind: bytes, data: bytes) -> bytes:
		body = kind + data
		return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body))

	header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
	return (
		b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', pixels) + chunk(b'IEND', b'')
	)


def _color_problem(image: str, side: str, color: str) -> dict:
	"""그림 한쪽 절반의 색을 묻는 문제예요. 색 이름 목록을 줘서 정답 글이 하나로 정해져요."""
	names = ' · '.join(COLORS)
	question = (
		f'그림의 {side} 절반은 무슨 색이에요? {names} 중 하나만 <answer></answer> 안에 써 주세요.'
	)
	return {'prompt': [{'role': 'user', 'content': question, 'image': image}], 'answer': color}


@router.post('/grpo/sample-images')
def grpo_sample_images() -> dict:
	"""이미지 예시 GRPO 문제예요: 두 색 그림 56장 · 왼쪽 / 오른쪽 색 묻기 112문제 (평가 16).

	이미지 학습(VLM) 모델로 GRPO 를 해 볼 때 써요. 시드가 같아 늘 같아요.
	"""
	folder = data_path(PICTURES)
	(folder / 'images').mkdir(parents=True, exist_ok=True)
	rows = []
	for left, right in ((a, b) for a in COLORS for b in COLORS if a != b):
		image = f'{PICTURES}/images/{list(COLORS).index(left)}{list(COLORS).index(right)}.png'
		data_path(image).write_bytes(two_colors_png(COLORS[left], COLORS[right]))
		rows += [_color_problem(image, '왼쪽', left), _color_problem(image, '오른쪽', right)]
	random.Random(0).shuffle(rows)
	for name, part in (('train', rows[16:]), ('eval', rows[:16])):
		lines = [json.dumps(row, ensure_ascii=False) for row in part]
		(folder / f'{name}.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
	return {'train': f'{PICTURES}/train.jsonl', 'eval': f'{PICTURES}/eval.jsonl'}


PREVIEW_BYTES: Final = 512 * 1024
"""미리보기로 보낼 이미지 파일 크기 끝이에요. 넘으면 이미지 경로만 보여요."""


def _picture(path: str | None) -> str | None:
	"""문제 이미지를 data URL 이에요 (데이터 폴더 밖 · 없는 · 큰 파일은 None)."""
	if not path or not _inside_data(path):
		return None
	file = data_path(path)
	if not file.is_file() or file.stat().st_size > PREVIEW_BYTES:
		return None
	kind = 'jpeg' if file.suffix.lower() in {'.jpg', '.jpeg'} else file.suffix.lower().lstrip('.')
	return f'data:image/{kind};base64,' + base64.b64encode(file.read_bytes()).decode()


@router.get('/grpo/problems')
def grpo_problems(path: str, limit: int = Query(3, ge=1, le=20)) -> dict:
	"""문제 파일의 문제 수(total)와 앞쪽 문제예요 (스텝 추정 · 시험 채점용).

	Raises:
		ValueError: 데이터 폴더 밖 경로이거나 문제 모양이 틀렸을 때.
	"""
	if not _inside_data(path):
		raise ValueError(t('데이터 폴더 안 경로만 돼요', 'Only paths inside the data folder'))
	problems = read_problems(data_path(path))
	first = [
		{
			'prompt': problem.prompt,
			'answer': problem.answer,
			'picture': _picture(problem.prompt[-1].get('image')),
		}
		for problem in problems[:limit]
	]
	return {'total': len(problems), 'problems': first}


class ScoreItem(BaseModel):
	"""채점할 답 하나."""

	answer: str = Field(max_length=20000)
	gold: str = Field(max_length=2000)


class ScoreRequest(BaseModel):
	"""시험 채점: 학습과 같은 검증기로 답을 채점해요."""

	rewards: list[Reward] = Field(min_length=1)
	items: list[ScoreItem] = Field(min_length=1, max_length=20)


@router.post('/grpo/score')
def grpo_score(request: ScoreRequest) -> list[dict]:
	"""답마다 채점한 부분(final) · 비교한 정답(gold) · 점수 · 정답 여부예요."""
	return [
		{
			'final': final_answer(item.answer),
			'gold': gold_answer(item.gold),
			'score': score(item.answer, item.gold, request.rewards),
			'solved': correct(item.answer, item.gold),
		}
		for item in request.items
	]
