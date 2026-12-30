"""공개 모델 비교 API 테스트 (Hugging Face 는 가짜로 바꿔요)."""

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from fastapi.testclient import TestClient
from huggingface_hub.errors import OfflineModeIsEnabled, RepositoryNotFoundError

from heimdall.studio import lm_bench
from heimdall.studio.api import app
from heimdall.studio.jobs import KINDS, claim
from heimdall.studio.worker import finish

client = TestClient(app, base_url='http://127.0.0.1:8400', client=('127.0.0.1', 50000))
"""테스트용 API 클라이언트."""

VLM = {
	'model_type': 'muse_glimmer',
	'vision_config': {},
	'text_config': {
		'num_hidden_layers': 52,
		'hidden_size': 6656,
		'num_attention_heads': 32,
		'num_key_value_heads': 2,
		'max_position_embeddings': 1048576,
		'vocab_size': 202048,
	},
}


class FakeHub:
	"""model_info 만 흉내 내요. 없는 이름이면 Hugging Face 처럼 RepositoryNotFoundError 예요."""

	def model_info(self, name: str, **_: object) -> SimpleNamespace:
		"""모델 정보예요."""
		if name.startswith('no/'):
			request = httpx2.Request('GET', 'https://huggingface.co/api/models/' + name)
			raise RepositoryNotFoundError('missing', response=httpx2.Response(404, request=request))
		files = [SimpleNamespace(rfilename=f'model-{i}.safetensors', size=10) for i in range(3)]
		return SimpleNamespace(
			card_data=SimpleNamespace(to_dict=lambda: {'license': 'apache-2.0'}),
			siblings=[*files, SimpleNamespace(rfilename='README.md', size=5)],
			gated=False,
			pipeline_tag='image-text-to-text',
			downloads=7,
			safetensors=SimpleNamespace(total=29_776_626_688),
			author='meta-models',
			created_at=datetime(2026, 12, 1, tzinfo=UTC),
		)


@pytest.fixture(autouse=True)
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> None:
	"""네트워크 없이 돌게 Hugging Face 부르기를 바꿔요."""
	lm_bench._spec.cache_clear()
	monkeypatch.setattr(lm_bench, 'HfApi', FakeHub)
	monkeypatch.setattr(lm_bench, '_config', lambda name, token: VLM)


def test_spec_reads_text_config_size_and_license() -> None:
	"""VLM 은 text_config 에서 구조를 읽고, 가중치 크기는 safetensors 파일만 더해요."""
	spec = client.get(
		'/api/lm/bench/spec', params={'name': 'meta-models/Muse-Glimmer-1.5-30B'}
	).json()
	assert (spec['layers'], spec['kv_heads'], spec['vocab']) == (52, 2, 202048)
	assert (spec['vision'], spec['bytes'], spec['license']) == (True, 30, 'apache-2.0')
	assert spec['experts'] is None
	assert (spec['author'], spec['created'][:10]) == ('meta-models', '2026-12-01')
	assert client.get('/api/lm/bench/spec', params={'name': 'no/such'}).status_code == 404
	assert client.get('/api/lm/bench/spec', params={'name': '../x'}).status_code == 400
	# 이름 칸이 틀려도 로그인 아이디 규칙을 보여 주지 않아요
	assert '아이디' not in client.get('/api/lm/bench/spec', params={'name': '../x'}).text


@pytest.mark.parametrize(
	'error',
	[OfflineModeIsEnabled('offline'), httpx2.ConnectTimeout('slow')],
	ids=['offline', 'timeout'],
)
def test_unreachable_hub_is_503(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
	"""Hugging Face 에 닿지 못하면 500 이 아니라 503 과 알아볼 메시지예요."""

	def down(*args: object, **kwargs: object) -> None:
		raise error

	monkeypatch.setattr(FakeHub, 'model_info', down)
	reply = client.get('/api/lm/bench/spec', params={'name': 'a/b'})
	assert reply.status_code == 503
	assert 'Hugging Face' in reply.json()['error']


def test_models_and_scores_round_trip() -> None:
	"""더한 모델 · 출처 있는 점수가 목록에 나오고, 출처가 https 가 아니면 거절해요."""
	assert client.post('/api/lm/bench/models', json={'name': 'org/model'}).status_code == 200
	assert client.post('/api/lm/bench/models', json={'name': 'org/model'}).status_code == 200
	assert client.post('/api/lm/bench/models', json={'name': 'no/such'}).status_code == 404
	score = {
		'model': 'org/model',
		'benchmark': 'KMMLU',
		'score': 41.5,
		'source': 'https://huggingface.co/org/model',
	}
	made = client.post('/api/lm/bench/scores', json=score).json()['id']
	plain = client.post('/api/lm/bench/scores', json={**score, 'source': 'http://x.y/z'})
	assert plain.status_code == 422
	listed = client.get('/api/lm/bench').json()
	assert listed['models'] == ['org/model']
	assert [(row['benchmark'], row['score']) for row in listed['scores']] == [('KMMLU', 41.5)]
	assert listed['ram_gb'] > 0
	assert client.delete(f'/api/lm/bench/scores/{made}').status_code == 200
	assert client.delete(f'/api/lm/bench/scores/{made}').status_code == 404
	client.delete('/api/lm/bench/models', params={'name': 'org/model'})
	assert client.get('/api/lm/bench').json()['models'] == []


CARD = """
## Instruction Model

| Metric | SmolLM2-360M-Instruct | Qwen2.5-0.5B-Instruct |
|:-------|:---:|:---:|
| [IFEval][ifeval] (Average) | **41.0** | 31.6 |
| MMLU \\| cloze | 32.8 | N/A |

| not a table |
| still not |
"""


def test_card_tables_strip_markdown() -> None:
	"""--- 구분 줄이 있는 것만 표로 보고, 링크 · 굵게 · 역슬래시를 걷어요."""
	tables = lm_bench.card_tables(CARD)
	assert len(tables) == 1
	assert tables[0]['title'] == 'Instruction Model'
	assert tables[0]['headers'] == ['Metric', 'SmolLM2-360M-Instruct', 'Qwen2.5-0.5B-Instruct']
	assert tables[0]['rows'] == [
		['IFEval (Average)', '41.0', '31.6'],
		['MMLU | cloze', '32.8', 'N/A'],
	]


def test_scores_batch_is_all_or_nothing() -> None:
	"""묶음은 한 번에 적고, 하나라도 틀리면 하나도 안 적어요."""
	score = {
		'model': 'org/m',
		'benchmark': 'MMLU',
		'score': 1.0,
		'source': 'https://huggingface.co/org/m',
	}
	assert client.post('/api/lm/bench/scores/batch', json={'scores': [score, score]}).json() == {
		'added': 2
	}
	bad = client.post(
		'/api/lm/bench/scores/batch', json={'scores': [score, {**score, 'source': 'x'}]}
	)
	assert bad.status_code == 422
	assert len(client.get('/api/lm/bench').json()['scores']) == 2


def test_aliases_merge_benchmark_names() -> None:
	"""이름을 묶으면 견줄 열쇠(소문자 · 띄어쓰기 하나)로 남고, 자기 자신과는 못 묶어요."""
	alias = {'name': 'MMLU  (5-shot)', 'canonical': 'MMLU'}
	assert client.post('/api/lm/bench/aliases', json=alias).json() == {'name': 'mmlu (5-shot)'}
	again = {'name': 'mmlu (5-shot)', 'canonical': 'MMLU-Redux'}
	assert client.post('/api/lm/bench/aliases', json=again).status_code == 200
	assert client.get('/api/lm/bench').json()['aliases'] == {'mmlu (5-shot)': 'MMLU-Redux'}
	same = client.post('/api/lm/bench/aliases', json={'name': 'MMLU', 'canonical': 'mmlu'})
	assert same.status_code == 400
	gone = client.delete('/api/lm/bench/aliases', params={'name': 'MMLU (5-shot)'})
	assert gone.json() == {'removed': 1}
	assert client.get('/api/lm/bench').json()['aliases'] == {}


def test_measure_queues_eval_and_records_bits_per_byte(data_root: Path) -> None:
	"""이 PC 에서 재기는 GPU 작업이고, 끝나면 bits per byte 가 출처 heimdall:job 점수로 남아요."""
	chats = data_root / 'lm/sft/mine/eval.jsonl'
	chats.parent.mkdir(parents=True)
	chats.write_text('{"messages": []}\n', encoding='utf-8')
	body = {'model': 'Qwen/Qwen3-0.6B', 'data': 'lm/sft/mine/eval.jsonl'}
	assert (
		client.post('/api/lm/bench/measure', json={**body, 'data': '../x.jsonl'}).status_code == 403
	)
	assert (
		client.post('/api/lm/bench/measure', json={**body, 'data': 'no.jsonl'}).status_code == 404
	)
	made = client.post('/api/lm/bench/measure', json=body).json()['job']
	job = claim('gpu')
	assert job is not None and job['id'] == made
	assert KINDS['lm_bench_eval'].argv(job)[-4:] == [
		'Qwen/Qwen3-0.6B',
		body['data'],
		'--answers',
		'0',
	]
	result = {'examples': 41, 'bytes': 9000, 'bits_per_byte': 1.234, 'perplexity': 9.1}
	assert finish(job, 0, result) == 'done'
	listed = client.get('/api/lm/bench').json()
	assert [(s['model'], s['benchmark'], s['score'], s['source']) for s in listed['scores']] == [
		('Qwen/Qwen3-0.6B', 'Bits per byte (mine/eval)', 1.234, f'heimdall:job/{made}')
	]
	assert [(j['id'], j['status']) for j in listed['jobs']] == [(made, 'done')]
