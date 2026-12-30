"""LM Studio 쪽 API · 작업 큐 테스트.

실험 만들기 → 학습 줄 세우기 → 결과 · 메모리 부족 다시 하기, 큐 순서.
"""

import base64
import io
import json
import sys
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from heimdall.studio.api import app
from heimdall.studio.db import ADMIN, connect
from heimdall.studio.jobs import KINDS, claim, enqueue
from heimdall.studio.lm_routes import LmExperimentInput, add_experiment
from heimdall.studio.worker import finish

client = TestClient(app, base_url='http://127.0.0.1:8400', client=('127.0.0.1', 50000))
"""테스트용 API 클라이언트."""

SFT = {'train': 'lm/sft/a/train.jsonl', 'eval': 'lm/sft/a/eval.jsonl', 'epochs': 1}


def _sft_experiment() -> int:
	"""SFT 실험 하나를 만들어요."""
	reply = client.post(
		'/api/lm/experiments', json={'kind': 'sft', 'config': SFT, 'note': '첫 시도'}
	)
	assert reply.status_code == 200, reply.text
	return reply.json()['id']


def test_experiment_writes_full_config_and_queues_training(data_root: Path) -> None:
	"""실험은 기본값까지 채운 config.yaml 로 남고, 학습은 heimdall-lm 명령 작업으로 줄 서요."""
	experiment = _sft_experiment()
	folder = data_root / 'lm' / 'experiments' / f'{experiment:03d}'
	config = yaml.safe_load((folder / 'config.yaml').read_text(encoding='utf-8'))
	assert (config['base'], config['method'], config['epochs']) == ('Qwen/Qwen3-0.6B', 'qlora', 1)

	job = client.post(f'/api/lm/experiments/{experiment}/train', json={'seed': 2}).json()['job']
	row = client.get(f'/api/jobs/{job}').json()
	assert (row['kind'], row['resource'], row['input']['seed']) == ('lm_sft', 'gpu', 2)
	argv = KINDS['lm_sft'].argv(row)
	assert argv[1:] == ['-m', 'heimdall.lm', 'sft', str(folder / 'config.yaml'), '--seed', '2']

	listed = client.get('/api/lm/experiments').json()
	assert [(e['id'], e['note'], e['last_job']['id']) for e in listed] == [
		(experiment, '첫 시도', job)
	]
	assert [(run['seed'], run['status']) for run in listed[0]['runs']] == [(2, 'queued')]


def test_wrong_config_and_outside_paths_are_refused(data_root: Path) -> None:
	"""모르는 설정 칸은 400, 관리자가 아니면 데이터 폴더 밖 경로 · 아무 베이스나 못 써요."""
	bad = client.post(
		'/api/lm/experiments', json={'kind': 'pretrain', 'config': {'dataset': 'd', 'lr': 1}}
	)
	assert bad.status_code == 400
	token = ADMIN.set(False)
	try:
		for config in (
			{**SFT, 'train': '../../etc/passwd'},
			{**SFT, 'base': '/root/model'},
			{**SFT, 'adapter': '/root/adapter'},
		):
			with pytest.raises(PermissionError):
				add_experiment(LmExperimentInput(kind='sft', config=config))
		assert add_experiment(LmExperimentInput(kind='sft', config=SFT))['id']
	finally:
		ADMIN.reset(token)
	assert (data_root / 'lm' / 'experiments').exists()


def test_done_run_is_recorded_and_oom_retries_with_half_batch(data_root: Path) -> None:
	"""끝나면 run 에 모델 폴더를 적고, GPU 메모리가 모자라면 배치를 반으로 이어서 다시 해요."""
	experiment = _sft_experiment()
	client.post(f'/api/lm/experiments/{experiment}/train', json={})
	job = claim('gpu')
	assert job is not None
	assert finish(job, 1, {'error': 'OutOfMemoryError: CUDA out of memory'}) == 'failed'
	again = claim('gpu')
	assert again is not None
	assert (again['input']['batch_size'], again['input']['grad_accum']) == (1, 8)
	assert again['input']['resume']
	folder = data_root / 'lm' / 'experiments' / f'{experiment:03d}'
	assert KINDS['lm_sft'].argv(again)[4] == str(folder / 'config-batch1.yaml')

	assert finish(again, 0, {'done': 'lm/experiments/001/runs/seed-1/final'}) == 'done'
	with connect() as conn:
		run = conn.execute('SELECT * FROM lm_run').fetchone()
	assert run is not None
	assert (run['status'], run['final']) == ('done', 'lm/experiments/001/runs/seed-1/final')


def test_run_record_reads_env_and_samples(data_root: Path) -> None:
	"""run 폴더의 env.json · samples.jsonl 을 그대로 돌려줘요. 시작 전이면 비어 있어요."""
	experiment = _sft_experiment()
	path = f'/api/lm/experiments/{experiment}/runs/1'
	assert client.get(path).json() == {
		'env': None,
		'samples': [],
		'experts': None,
		'expert_names': {},
	}
	run = data_root / 'lm' / 'experiments' / f'{experiment:03d}' / 'runs' / 'seed-1'
	run.mkdir(parents=True)
	(run / 'env.json').write_text('{"device": "cuda"}', encoding='utf-8')
	row = {'step': 0, 'val_loss': 2.7, 'samples': [{'prompt': '안녕', 'text': '하세요'}]}
	(run / 'samples.jsonl').write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
	metrics = [{'step': 10, 'experts': [[0.6, 0.4]]}, {'step': 20, 'experts': [[0.5, 0.5]]}]
	(run / 'metrics.jsonl').write_text(
		'\n'.join(json.dumps(row) for row in metrics), encoding='utf-8'
	)
	assert client.get(path).json() == {
		'env': {'device': 'cuda'},
		'samples': [row],
		'experts': [[0.5, 0.5]],
		'expert_names': {},
	}
	assert client.get('/api/lm/experiments/99/runs/1').status_code == 404
	with connect() as conn:
		conn.execute('INSERT INTO lm_run (experiment, seed) VALUES (%s, 1)', (experiment,))
	named = f'{path}/experts/0/1'
	assert client.put(named, json={'name': ' 조사 '}).json() == {'0:1': '조사'}
	assert client.put(f'{path}/experts/1/0', json={'name': '숫자'}).json() == {
		'0:1': '조사',
		'1:0': '숫자',
	}
	assert client.put(named, json={'name': ''}).json() == {'1:0': '숫자'}
	assert client.get(path).json()['expert_names'] == {'1:0': '숫자'}
	missing = '/api/lm/experiments/99/runs/1/experts/0/0'
	assert client.put(missing, json={'name': 'x'}).status_code == 404
	cards = client.get('/api/lm/techniques').json()
	assert {'rope', 'moe', 'muon'} <= {card['id'] for card in cards}
	assert cards[0]['title'].keys() == {'ko', 'en'}


def test_sources_list_datasets_and_chats(data_root: Path) -> None:
	"""고를 수 있는 토큰 데이터셋 폴더 · 대화 파일을 데이터 폴더 기준 경로로 알려줘요."""
	(data_root / 'lm/datasets/kowiki').mkdir(parents=True)
	(data_root / 'lm/datasets/kowiki/info.json').write_text('{}', encoding='utf-8')
	(data_root / 'lm/datasets/half').mkdir()
	(data_root / 'lm/sft/aya').mkdir(parents=True)
	(data_root / 'lm/sft/aya/train.jsonl').touch()
	assert client.get('/api/lm/sources').json() == {
		'datasets': ['lm/datasets/kowiki'],
		'tokenizers': [],
		'chats': ['lm/sft/aya/train.jsonl'],
		'pairs': [],
		'problems': [],
	}


def test_grpo_sample_problems_and_trial_scoring(data_root: Path) -> None:
	"""예시 문제를 만들면 고를 데이터에 나오고, 시험 채점은 학습과 같은 검증기로 채점해요."""
	made = client.post('/api/lm/grpo/sample').json()
	assert made == {
		'train': 'lm/grpo/arithmetic/train.jsonl',
		'eval': 'lm/grpo/arithmetic/eval.jsonl',
	}
	assert client.get('/api/lm/sources').json()['problems'] == [made['eval'], made['train']]
	lines = (data_root / made['train']).read_text(encoding='utf-8').splitlines()
	assert len(lines) == 400
	listed = client.get('/api/lm/grpo/problems', params={'path': made['train']}).json()
	first = listed['problems']
	assert listed['total'] == 400 and len(first) == 3 and first[0]['prompt'][0]['role'] == 'user'
	assert client.get('/api/lm/grpo/problems', params={'path': '../x'}).status_code == 400
	items = [
		{'answer': f'풀이\n{first[0]["answer"]}', 'gold': first[0]['answer']},
		{'answer': '<answer>모름</answer>', 'gold': '12'},
	]
	scored = client.post(
		'/api/lm/grpo/score', json={'rewards': ['answer', 'format'], 'items': items}
	)
	assert [(row['solved'], row['score']) for row in scored.json()] == [(True, 1.0), (False, 0.2)]
	assert scored.json()[1]['final'] == '모름'


def test_grpo_image_sample_problems(data_root: Path) -> None:
	"""이미지 예시 문제는 진짜 PNG 를 쓰고, 미리보기에 이미지(data URL)가 같이 와요."""
	made = client.post('/api/lm/grpo/sample-images').json()
	assert made == {'train': 'lm/grpo/colors/train.jsonl', 'eval': 'lm/grpo/colors/eval.jsonl'}
	rows = [
		json.loads(line) for line in (data_root / made['train']).read_text('utf-8').splitlines()
	]
	assert len(rows) == 96 and rows[0]['answer'] in {
		'빨강',
		'파랑',
		'초록',
		'노랑',
		'검정',
		'하양',
		'주황',
		'보라',
	}
	image = data_root / rows[0]['prompt'][0]['image']
	assert image.read_bytes().startswith(b'\x89PNG')
	listed = client.get('/api/lm/grpo/problems', params={'path': made['eval']}).json()
	assert listed['total'] == 16 and listed['problems'][0]['picture'].startswith(
		'data:image/png;base64,'
	)


def test_grpo_problems_with_image_column(data_root: Path) -> None:
	"""이미지 열을 고르면 user 줄에 image 를 넣고 (목록 열은 첫 장), 없거나 폴더 밖이면 빼요."""
	upload = data_root / 'lm/sft/uploads/vqa.jsonl'
	(upload.parent / 'vqa-images').mkdir(parents=True)
	(upload.parent / 'vqa-images/0.png').write_bytes(b'png')
	rows = [
		{'q': '무슨 색?', 'a': '빨강', 'img': 'lm/sft/uploads/vqa-images/0.png'},
		{'q': '무슨 색?', 'a': '파랑', 'img': 'lm/sft/uploads/vqa-images/none.png'},
		{'q': '무슨 색?', 'a': '초록', 'img': '../../etc/passwd'},
		{'q': '무슨 색?', 'a': '노랑', 'img': ['lm/sft/uploads/vqa-images/0.png']},
	]
	upload.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows), 'utf-8')
	body = {'path': 'lm/sft/uploads/vqa.jsonl', 'question': 'q', 'answer': 'a', 'image': 'img'}
	made = client.post('/api/lm/grpo/import', json={**body, 'name': 'vqa', 'eval_share': 0}).json()
	assert (made['train_count'], made['skipped']) == (2, 2)
	written = (data_root / made['train']).read_text('utf-8').splitlines()
	lines = [json.loads(line) for line in written]
	assert [line['prompt'][0]['image'] for line in lines] == [rows[0]['img']] * 2
	assert lines[0]['prompt'] == [{'role': 'user', 'content': '무슨 색?', 'image': rows[0]['img']}]


def test_grpo_problems_from_fetched_rows(data_root: Path) -> None:
	"""받은 줄(GSM8K 모양)에서 질문 · 정답 열을 골라 GRPO 문제 파일을 만들어요. 빈 칸 줄은 빼요."""
	rows = [
		{'question': f'{i} + 1 은?', 'answer': f'풀이 … #### {i + 1}', 'id': i} for i in range(20)
	]
	rows.append({'question': '정답 없음', 'answer': '', 'id': 99})
	upload = data_root / 'lm/sft/uploads/gsm.jsonl'
	upload.parent.mkdir(parents=True)
	upload.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows), 'utf-8')
	seen = client.get('/api/lm/data/columns', params={'path': 'lm/sft/uploads/gsm.jsonl'}).json()
	assert (seen['count'], seen['keys']) == (21, ['question', 'answer', 'id'])
	body = {'path': 'lm/sft/uploads/gsm.jsonl', 'question': 'question', 'answer': 'answer'}
	made = client.post('/api/lm/grpo/import', json={**body, 'name': 'gsm'}).json()
	assert (made['train_count'], made['eval_count'], made['skipped']) == (18, 2, 1)
	listed = client.get('/api/lm/grpo/problems', params={'path': made['train']}).json()
	assert listed['total'] == 18 and listed['problems'][0]['answer'].startswith('풀이')
	assert client.post('/api/lm/grpo/import', json={**body, 'name': 'gsm'}).status_code == 400
	empty = {**body, 'answer': 'missing', 'name': 'none'}
	assert client.post('/api/lm/grpo/import', json=empty).status_code == 400
	outside = client.get('/api/lm/data/columns', params={'path': '../etc/passwd'})
	assert outside.status_code in (400, 403)


@pytest.mark.usefixtures('data_root')
def test_queue_order_can_be_changed_per_resource() -> None:
	"""대기 작업은 같은 자원 줄 안에서 ↑↓ 로 옮기고, 워커는 바뀐 순서대로 꺼내요."""
	with connect() as conn:
		first, second, third = (enqueue(conn, 'draft', {}) for _ in range(3))
		cpu = enqueue(conn, 'dataset', {'name': 'd', 'evalset': 'e'})
	assert client.post(f'/api/jobs/{third}/move', json={'up': True}).json()['moved']
	assert not client.post(f'/api/jobs/{first}/move', json={'up': True}).json()['moved']
	assert client.post(f'/api/jobs/{cpu}/move', json={'up': True}).json()['moved'] is False
	queue = client.get('/api/queue').json()
	assert [job['id'] for job in queue['queued']] == [first, third, second, cpu]

	taken = claim('gpu')
	assert taken is not None
	assert taken['id'] == first
	assert client.post(f'/api/jobs/{first}/move', json={'up': False}).status_code == 400
	queue = client.get('/api/queue').json()
	assert [job['id'] for job in queue['running']] == [first]
	assert [job['id'] for job in queue['queued']] == [third, second, cpu]
	finish(taken, 0, {'done': 'x'})
	assert [job['id'] for job in client.get('/api/queue').json()['finished']] == [first]
	following = claim('gpu')
	assert following is not None
	assert following['id'] == third


FAKE_CHAT = (
	'import json, os, sys\n'
	"held = sys.argv[1] == 'chat-serve'\n"
	"print(json.dumps({'ready': True}), flush=True) if held else None\n"
	'for line in sys.stdin if held else [sys.stdin.read()]:\n'
	'    request = json.loads(line)\n'
	"    print('라이브러리 경고 한 줄')\n"
	"    print(json.dumps({'token': request['messages'][-1]['content'], 'p': 0.5, 'top': []}))\n"
	"    print(json.dumps({'text': 'x', 'device': sys.argv[4], 'pid': os.getpid()}), flush=True)\n"
)
"""heimdall-lm chat · chat-serve 대신 받은 질문을 그대로 돌려주는 프로그램이에요."""


def test_chat_models_and_streamed_answer(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""끝난 run · SFT 베이스만 답할 수 있고, 답은 줄마다 흘려 보내요. 학습 중이면 CPU 로 써요."""
	experiment = _sft_experiment()
	final = str(data_root / 'lm/experiments/001/runs/seed-1/final')
	with connect() as conn:
		conn.execute(
			"INSERT INTO lm_run (experiment, seed, status, final) VALUES (%s, 1, 'done', %s)",
			(experiment, final),
		)
	models = client.get('/api/lm/chat/models').json()
	assert [(m['id'], m['kind']) for m in models] == [(final, 'sft'), ('Qwen/Qwen3-0.6B', 'base')]

	monkeypatch.setattr('heimdall.studio.lm_chat.LM', (sys.executable, '-c', FAKE_CHAT))
	body = {'model': final, 'messages': [{'role': 'user', 'content': '안녕'}], 'max_tokens': 4}
	lines = [json.loads(line) for line in client.post('/api/lm/chat', json=body).iter_lines()]
	assert lines[:2] == [{'cpu': False}, {'token': '안녕', 'p': 0.5, 'top': []}]
	assert (lines[2]['text'], lines[2]['device']) == ('x', 'auto')
	# 불러 둔 프로세스가 다음 질문에도 답해요 (모델을 다시 안 불러요)
	again = [json.loads(line) for line in client.post('/api/lm/chat', json=body).iter_lines()]
	assert again[-1]['pid'] == lines[2]['pid']
	with connect() as conn:
		enqueue(conn, 'draft', {})
	assert claim('gpu') is not None
	lines = [json.loads(line) for line in client.post('/api/lm/chat', json=body).iter_lines()]
	assert (lines[0], lines[-1]['device']) == ({'cpu': True}, 'cpu')
	# GPU 작업이 돌면 GPU 로 불러 둔 것은 끝내고, 안 쓴 지 오래된 것도 끝내요
	from heimdall.studio import lm_chat

	assert set(lm_chat._held) == {(final, 'auto'), (final, 'cpu')}
	lm_chat.reap(time.monotonic())
	assert set(lm_chat._held) == {(final, 'cpu')}
	lm_chat.reap(time.monotonic() + lm_chat.IDLE_S['cpu'] + 1)
	assert lm_chat._held == {}

	other = client.post('/api/lm/chat', json={**body, 'model': '/etc'})
	assert other.status_code == 404


def test_blind_votes_are_tallied_and_become_dpo_pairs(data_root: Path) -> None:
	"""투표를 세고, 내보내면 고른 답 × 나머지 답마다 선호 쌍이 돼요 (같은 글 빼고 · 이미지 따로)."""
	from heimdall.lm.dpo import read_pairs

	question = [{'role': 'user', 'content': '수도는?'}]
	answers = [{'model': 'a', 'text': '서울'}, {'model': 'b', 'text': '부산'}]
	for picked, extra in ((0, {'model': 'c', 'text': '서울'}), (1, None)):
		body = {'messages': question, 'answers': answers + ([extra] if extra else [])}
		reply = client.post('/api/lm/votes', json={**body, 'picked': picked})
		assert reply.status_code == 200, reply.text
	twice = {'messages': question, 'answers': [answers[0]] * 2, 'picked': 0}
	assert client.post('/api/lm/votes', json=twice).status_code == 400
	far = {'messages': question, 'answers': answers, 'picked': 2}
	assert client.post('/api/lm/votes', json=far).status_code == 400
	for outcome in ('tie', 'bad'):
		even = {'messages': question, 'answers': answers, 'outcome': outcome}
		assert client.post('/api/lm/votes', json=even).status_code == 200
	both = {'messages': question, 'answers': answers, 'picked': 0, 'outcome': 'tie'}
	assert client.post('/api/lm/votes', json=both).status_code == 400
	tally = client.get('/api/lm/votes').json()
	assert (tally['votes'], tally['pending']) == (4, 3)
	assert [(m['model'], m['wins'], m['ties'], m['bad'], m['shown']) for m in tally['models']] == [
		('a', 1, 1, 1, 4),
		('b', 1, 1, 1, 4),
		('c', 0, 0, 0, 1),
	]

	png = base64.b64encode(b'\x89PNG\r\n\x1a\n').decode()
	asked = [*question[:-1], {**question[-1], 'image': png}]
	pictured = {'messages': asked, 'answers': answers, 'picked': 0}
	assert client.post('/api/lm/votes', json=pictured).status_code == 200

	exported = client.post('/api/lm/votes/export').json()
	images, text = exported['paths']
	assert exported['count'] == 3 and text.startswith('lm/dpo/votes-')
	pairs = read_pairs(data_root / text)
	assert [(chosen, rejected) for _, chosen, rejected in pairs] == [
		('서울', '부산'),
		('부산', '서울'),
	]
	[pair] = [json.loads(line) for line in (data_root / images).open(encoding='utf-8')]
	assert (data_root / pair['prompt'][-1]['image']).is_file()
	assert {text, images} <= set(client.get('/api/lm/sources').json()['pairs'])
	assert client.get('/api/lm/votes').json()['pending'] == 0
	assert client.post('/api/lm/votes/export').status_code == 400


@pytest.mark.usefixtures('data_root')
def test_saved_answers_become_sft_data(data_root: Path) -> None:
	"""좋은 답 · 고친 답을 세고, 내보내면 SFT 대화 jsonl (이미지는 따로) 이 되고 목록에서 빠져요."""
	chat = [{'role': 'user', 'content': '안녕?'}, {'role': 'assistant', 'content': '안녕하세요!'}]
	for edited in (False, False, True):
		reply = client.post(
			'/api/lm/answers', json={'model': 'm', 'messages': chat, 'edited': edited}
		)
		assert reply.status_code == 200
	bad = client.post('/api/lm/answers', json={'model': 'm', 'messages': chat[::-1]})
	assert bad.status_code == 400
	saved = client.get('/api/lm/answers').json()
	assert (saved['good'], saved['edited'], len(saved['recent'])) == (2, 1, 3)

	png = base64.b64encode(b'\x89PNG\r\n\x1a\n' + bytes(8)).decode()
	again = {'role': 'user', 'content': '이건?', 'image': png}
	two = [{**chat[0], 'image': png}, chat[1], again, {'role': 'assistant', 'content': '같아요'}]
	assert client.post('/api/lm/answers', json={'model': 'm', 'messages': two}).status_code == 200
	text_image = [{**chat[0], 'image': base64.b64encode(b'hello').decode()}, chat[1]]
	wrong = client.post('/api/lm/answers', json={'model': 'm', 'messages': text_image})
	assert wrong.status_code == 400
	five = [*[{**chat[0], 'image': png}, chat[1]] * 5]
	assert client.post('/api/lm/answers', json={'model': 'm', 'messages': five}).status_code == 422

	exported = client.post('/api/lm/answers/export').json()
	images, text = exported['paths']  # '-images' 가 '.jsonl' 보다 앞에 정렬돼요
	assert exported['count'] == 4 and text.startswith('lm/sft/saved/answers-')
	lines = (data_root / text).read_text(encoding='utf-8').splitlines()
	assert [json.loads(line) for line in lines] == [{'messages': chat}] * 3
	[vlm] = [json.loads(line)['messages'] for line in (data_root / images).open(encoding='utf-8')]
	assert images.endswith('-images.jsonl') and vlm[0]['image'].endswith('.png')
	assert vlm[0]['image'] != vlm[2]['image'] and 'image' not in vlm[1]
	assert (data_root / vlm[2]['image']).read_bytes() == base64.b64decode(png)
	assert {text, images} <= set(client.get('/api/lm/sources').json()['chats'])
	assert client.get('/api/lm/answers').json() == {'good': 0, 'edited': 0, 'recent': []}
	assert client.post('/api/lm/answers/export').status_code == 400


def test_uploaded_pair_files_are_checked_and_listed(data_root: Path) -> None:
	"""선호 쌍 파일을 올리면 쌍 수를 세고 DPO 데이터 목록에 보여요. 틀린 파일은 남기지 않아요."""
	pair = {
		'prompt': [{'role': 'user', 'content': '수도는?'}],
		'chosen': [{'role': 'assistant', 'content': '서울'}],
		'rejected': '부산',
	}
	body = (json.dumps(pair, ensure_ascii=False) + '\n') * 3
	sent = client.post('/api/lm/data/pairs', files={'file': ('pairs.jsonl', body.encode())})
	assert sent.json() == {'path': 'lm/dpo/uploads/pairs.jsonl', 'count': 3}
	assert 'lm/dpo/uploads/pairs.jsonl' in client.get('/api/lm/sources').json()['pairs']
	for name, bad in (('same.jsonl', {**pair, 'rejected': '서울'}), ('text.jsonl', 'hi')):
		line = json.dumps(bad, ensure_ascii=False).encode()
		reply = client.post('/api/lm/data/pairs', files={'file': (name, line)})
		assert reply.status_code == 400
		assert not (data_root / 'lm/dpo/uploads' / name).exists()
	empty = client.post('/api/lm/data/pairs', files={'file': ('empty.jsonl', b'\n')})
	assert empty.status_code == 400


@pytest.mark.usefixtures('data_root')
def test_upload_and_prepare_chat_data(data_root: Path) -> None:
	"""올린 Alpaca 파일을 대화로 바꾸고 평가용 10% 를 떼어 써요. 같은 이름 · 밖 경로는 막아요."""
	rows = [{'instruction': f'질문 {i}', 'output': f'답 {i}'} for i in range(20)]
	body = '\n'.join(json.dumps(row, ensure_ascii=False) for row in rows)
	sent = client.post('/api/lm/data/upload', files={'file': ('상담.jsonl', body.encode())})
	assert sent.json() == {'path': 'lm/sft/uploads/상담.jsonl'}
	again = client.post('/api/lm/data/upload', files={'file': ('상담.jsonl', b'{}')})
	assert again.status_code == 400
	assert 'lm/sft/uploads/상담.jsonl' in client.get('/api/lm/data/files').json()

	request = {'path': 'lm/sft/uploads/상담.jsonl', 'format': 'alpaca', 'name': '상담-v1'}
	made = client.post('/api/lm/data/prepare', json=request).json()
	assert (made['train_count'], made['eval_count'], made['skipped']) == (18, 2, 0)
	first = json.loads((data_root / made['train']).read_text(encoding='utf-8').splitlines()[0])
	assert first['messages'][-1]['role'] == 'assistant'
	assert client.post('/api/lm/data/prepare', json=request).status_code == 400
	outside = client.post('/api/lm/data/prepare', json={**request, 'path': '../x', 'name': 'b'})
	assert outside.status_code == 403
	bad = client.post('/api/lm/data/prepare', json={**request, 'name': '../c'})
	assert bad.status_code == 400


def test_runs_metrics_and_models(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""run 마다 마지막 손실, 손실 줄은 줄여서, 모델은 내가 만든 것 · 받아 둔 베이스로 보여요."""
	experiment = _sft_experiment()
	run = data_root / 'lm/experiments/001/runs/seed-1'
	(run / 'final').mkdir(parents=True)
	(run / 'final' / 'adapter.bin').write_bytes(b'x' * 10)
	rows = [
		{'step': s, 'of': 1000, 'loss': 3 - s / 1000, 'tokens_per_s': s} for s in range(1, 1001)
	]
	(run / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
	(run / 'samples.jsonl').write_text('{"step": 0, "val_loss": 2.5}\n', encoding='utf-8')
	with connect() as conn:
		conn.execute(
			"INSERT INTO lm_run (experiment, seed, status, final) VALUES (%s, 1, 'done', %s)",
			(experiment, str(run / 'final')),
		)
	listed = client.get('/api/lm/runs').json()
	assert [
		(r['experiment'], r['loss'], r['steps'], r['val_loss'], r['tokens_per_s']) for r in listed
	] == [(experiment, 2.0, 1000, 2.5, 501)]
	points = client.get(f'/api/lm/experiments/{experiment}/runs/1/metrics').json()
	assert len(points) <= 401 and points[0]['step'] == 1 and points[-1]['step'] == 1000

	monkeypatch.setattr(
		'heimdall.studio.lm_store._bases',
		lambda: [{'name': 'Qwen/Qwen3-0.6B', 'bytes': 5, 'last_used': 0}],
	)
	store = client.get('/api/lm/models').json()
	assert [(m['experiment'], m['bytes'], m['base']) for m in store['mine']] == [
		(experiment, 10, 'Qwen/Qwen3-0.6B')
	]
	assert store['bases'] == [{'name': 'Qwen/Qwen3-0.6B', 'bytes': 5, 'last_used': 0, 'used_by': 1}]


@pytest.mark.usefixtures('data_root')
def test_check_runs_the_lm_command(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""살펴보기는 heimdall-lm check 결과를 그대로 주고, 실패 이유는 400 으로 알려줘요."""
	(data_root / 'lm/sft').mkdir(parents=True)
	(data_root / 'lm/sft/a.jsonl').write_text('{}', encoding='utf-8')
	script = 'import json, sys\nprint(json.dumps({"argv": sys.argv[1:]}))'
	monkeypatch.setattr('heimdall.studio.lm_store.LM', (sys.executable, '-c', script))
	body = {'path': 'lm/sft/a.jsonl', 'context': 64}
	argv = client.post('/api/lm/data/check', json=body).json()['argv']
	assert argv[0] == 'check' and argv[-4:] == ['--base', 'Qwen/Qwen3-0.6B', '--context', '64']
	failing = 'import json\nprint(json.dumps({"error": "형식을 모르겠어요"}))'
	monkeypatch.setattr('heimdall.studio.lm_store.LM', (sys.executable, '-c', failing))
	reply = client.post('/api/lm/data/check', json=body)
	assert (reply.status_code, reply.json()['error']) == (400, '형식을 모르겠어요')
	assert client.post('/api/lm/data/check', json={**body, 'path': 'nope.jsonl'}).status_code == 404


def test_tokenize_passes_text_on_stdin(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""글은 표준 입력으로 넘겨서 - 로 시작해도 돼요. 밖의 파일 · 모르는 이름은 막아요."""
	(data_root / 'lm/tokenizers').mkdir(parents=True)
	(data_root / 'lm/tokenizers/k.json').write_text('{}', encoding='utf-8')
	script = (
		'import json, sys\nprint(json.dumps([{"argv": sys.argv[1:], "text": sys.stdin.read()}]))'
	)
	monkeypatch.setattr('heimdall.studio.lm_store.LM', (sys.executable, '-c', script))
	body = {'text': '-옛날', 'tokenizers': ['lm/tokenizers/k.json', 'Qwen/Qwen3-0.6B']}
	echoed = client.post('/api/lm/tokenize', json=body).json()[0]
	assert echoed == {'argv': ['pieces', *body['tokenizers']], 'text': '-옛날'}
	assert client.get('/api/lm/sources').json()['tokenizers'] == ['lm/tokenizers/k.json']
	for name in ('../../etc/x.json', 'not a name'):
		reply = client.post('/api/lm/tokenize', json={**body, 'tokenizers': [name]})
		assert reply.status_code in (400, 403, 404)


def _cached(cache: Path, name: str, architecture: str) -> Path:
	"""가짜 Hugging Face 캐시에 모델 하나를 둬요 (snapshot 의 config.json 만)."""
	repo = cache / f'models--{name.replace("/", "--")}'
	snapshot = repo / 'snapshots' / ('0' * 40)
	snapshot.mkdir(parents=True)
	(snapshot / 'config.json').write_text(json.dumps({'architectures': [architecture]}))
	(repo / 'refs').mkdir()
	(repo / 'refs' / 'main').write_text('0' * 40)
	return repo


def test_store_lists_and_deletes_only_language_models(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""STT 의 Whisper 는 같은 캐시에 있어도 LM 저장소에 안 보이고 지울 수도 없어요."""
	from huggingface_hub import scan_cache_dir

	qwen = _cached(tmp_path, 'Qwen/Qwen3-0.6B', 'Qwen3ForCausalLM')
	whisper = _cached(tmp_path, 'openai/whisper-small', 'WhisperForConditionalGeneration')
	monkeypatch.setattr('heimdall.studio.lm_store.scan_cache_dir', lambda: scan_cache_dir(tmp_path))
	bases = client.get('/api/lm/models').json()['bases']
	assert [base['name'] for base in bases] == ['Qwen/Qwen3-0.6B']
	refused = client.delete('/api/lm/models/base', params={'name': 'openai/whisper-small'})
	assert refused.status_code == 404 and whisper.exists()
	assert (
		client.delete('/api/lm/models/base', params={'name': 'Qwen/Qwen3-0.6B'}).status_code == 200
	)
	assert not qwen.exists()


def test_recipe_drafts_are_reviewed_and_saved_as_chats(data_root: Path) -> None:
	"""문서를 올려 레시피를 줄 세우고, 끝난 초안을 검수해서 승인한 것만 학습 데이터로 써요."""
	sent = client.post(
		'/api/lm/recipe/docs', files={'file': ('안내.md', '요금은 월 만 원이에요.'.encode())}
	)
	assert sent.json() == {'path': 'lm/recipe/docs/안내.md'}
	assert client.post('/api/lm/recipe/docs', files={'file': ('a.exe', b'x')}).status_code == 400
	assert client.get('/api/lm/recipe/docs').json() == [
		{'path': 'lm/recipe/docs/안내.md', 'bytes': 31}
	]
	body = {'name': '요금 FAQ', 'docs': ['lm/recipe/docs/안내.md'], 'model': 'Qwen/Qwen3-0.6B'}
	assert client.post('/api/lm/recipes', json={**body, 'docs': ['../x.md']}).status_code == 403
	assert client.post('/api/lm/recipes', json={**body, 'model': '/root/m'}).status_code == 403
	made = client.post('/api/lm/recipes', json=body).json()
	job = claim('gpu')
	assert job is not None and job['kind'] == 'lm_recipe'
	argv = KINDS['lm_recipe'].argv(job)
	assert argv[3:5] == ['recipe', 'lm/recipe/docs/안내.md'] and argv[-2:] == ['--lang', 'ko']

	out = data_root / 'lm/recipes/001/drafts.jsonl'
	out.parent.mkdir(parents=True)
	rows = [
		{
			'source': '안내.md',
			'chunk_no': 1,
			'chunk': '요금…',
			'question': f'질문 {i}',
			'answer': f'답 {i}',
			'prob': 0.9,
		}
		for i in range(3)
	]
	out.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
	assert finish(job, 0, {'done': str(out), 'drafts': 3}) == 'done'
	listed = client.get('/api/lm/recipes').json()
	assert [(r['id'], r['status'], r['drafts'], r['ok']) for r in listed] == [
		(made['id'], 'done', 3, 0)
	]
	drafts = client.get(f'/api/lm/recipes/{made["id"]}/drafts').json()
	assert [d['state'] for d in drafts] == ['draft'] * 3

	assert (
		client.post(f'/api/lm/recipes/{made["id"]}/save', json={'name': 'faq'}).status_code == 400
	)
	fixed = client.patch(
		f'/api/lm/drafts/{drafts[0]["id"]}', json={'answer': '월 만 원이에요'}
	).json()
	assert (fixed['state'], fixed['edited'], fixed['answer']) == ('ok', True, '월 만 원이에요')
	client.patch(f'/api/lm/drafts/{drafts[1]["id"]}', json={'state': 'ok'})
	client.patch(f'/api/lm/drafts/{drafts[2]["id"]}', json={'state': 'dropped'})
	assert client.patch('/api/lm/drafts/999', json={'state': 'ok'}).status_code == 404
	saved = client.post(
		f'/api/lm/recipes/{made["id"]}/save', json={'name': 'faq', 'eval_share': 0}
	).json()
	assert saved == {'train': 'lm/sft/faq/train.jsonl', 'train_count': 2}
	chats = [
		json.loads(line)
		for line in (data_root / saved['train']).read_text(encoding='utf-8').splitlines()
	]
	assert chats[0]['messages'][1] == {'role': 'assistant', 'content': '월 만 원이에요'}
	assert client.get('/api/lm/recipes').json()[0]['saved'] == 'lm/sft/faq/train.jsonl'
	experiment = client.post(
		'/api/lm/experiments', json={'kind': 'sft', 'config': {'train': saved['train']}}
	).json()['id']
	with connect() as conn:
		conn.execute(
			"INSERT INTO lm_run (experiment, seed, status, final) VALUES (%s, 1, 'done', 'x')",
			(experiment,),
		)
	assert client.get('/api/lm/models').json()['mine'][0]['recipe'] == '요금 FAQ'

	# 검수를 시작한 레시피는 다시 돌려도 초안을 덮지 않아요
	assert finish({**job, 'id': job['id']}, 0, {'done': str(out)}) in ('done', 'canceled')
	assert len(client.get(f'/api/lm/recipes/{made["id"]}/drafts').json()) == 3


def test_fetch_queues_a_hub_download_and_csv_columns_are_mapped(data_root: Path) -> None:
	"""허깅페이스 데이터셋 받기는 CPU 작업으로 줄 서고, 올린 csv 는 고른 열로 학습 데이터가 돼요."""
	body = {'repo': 'nlpai-lab/kullm-v2', 'name': 'kullm', 'limit': 100}
	queued = client.post('/api/lm/data/fetch', json=body).json()
	assert queued['path'] == 'lm/sft/uploads/kullm.jsonl'
	job = claim('cpu')
	assert job is not None and job['kind'] == 'lm_fetch'
	assert KINDS['lm_fetch'].argv(job)[3:] == [
		'fetch',
		'nlpai-lab/kullm-v2',
		'lm/sft/uploads/kullm.jsonl',
		'--split',
		'train',
		'--limit',
		'100',
	]
	assert client.post('/api/lm/data/fetch', json={**body, 'repo': '../x'}).status_code == 422

	csv = '질문,답변\n요금은?,만 원\n해지는?,전화로 해요\n'
	client.post('/api/lm/data/upload', files={'file': ('faq.csv', csv.encode())})
	assert 'lm/sft/uploads/faq.csv' in client.get('/api/lm/data/files').json()
	request = {
		'path': 'lm/sft/uploads/faq.csv',
		'format': 'columns',
		'columns': {'question': '질문', 'answer': '답변'},
		'name': 'faq',
		'eval_share': 0,
	}
	made = client.post('/api/lm/data/prepare', json=request).json()
	assert (made['train_count'], made['skipped']) == (2, 0)
	missing = client.post('/api/lm/data/prepare', json={**request, 'columns': None, 'name': 'faq2'})
	assert missing.status_code == 400


def test_export_queues_the_lm_command_and_lists_results(data_root: Path) -> None:
	"""끝난 SFT 만 내보내기 작업으로 줄 서고, 내보낸 폴더는 형식 · 크기 · 라이선스와 같이 보여요."""
	experiment = _sft_experiment()
	final = data_root / 'lm' / 'experiments' / 'x' / 'final'
	with connect() as conn:
		conn.execute(
			"INSERT INTO lm_run (experiment, seed, status, final) VALUES (%s, 1, 'done', %s)",
			(experiment, str(final)),
		)
	body = {'experiment': experiment, 'format': 'gguf', 'quant': 'Q8_0', 'name': 'qwen-q8'}
	job = client.post('/api/lm/exports', json=body).json()['job']
	row = client.get(f'/api/jobs/{job}').json()
	assert (row['kind'], row['resource']) == ('lm_export', 'cpu')
	argv = KINDS['lm_export'].argv(row)
	out = 'lm/exports/qwen-q8'
	assert argv[3:] == ['export', str(final), out, '--format', 'gguf', '--quant', 'Q8_0']
	assert client.post('/api/lm/exports', json={**body, 'experiment': 999}).status_code == 400
	assert client.post('/api/lm/exports', json={**body, 'name': '../x'}).status_code == 422

	folder = data_root / out
	folder.mkdir(parents=True)
	(folder / 'model-Q8_0.gguf').write_bytes(b'x' * 10)
	(folder / 'LICENSE').write_text('Apache', encoding='utf-8')
	adapter = data_root / 'lm' / 'exports' / 'by-hand'
	adapter.mkdir()
	(adapter / 'adapter_config.json').write_text('{}', encoding='utf-8')
	listed = {row['name']: row for row in client.get('/api/lm/exports').json()}
	assert listed['qwen-q8']['format'] == 'gguf'
	assert (listed['qwen-q8']['quant'], listed['qwen-q8']['size']) == ('Q8_0', 16)
	assert listed['qwen-q8']['licenses'] == ['LICENSE']
	assert (listed['by-hand']['format'], listed['by-hand']['state']) == ('adapter', 'done')
	assert client.post('/api/lm/exports', json=body).status_code == 409

	(final.parent / 'checkpoints' / 'step-20').mkdir(parents=True)
	steps = {row['seed']: row['checkpoints'] for row in client.get('/api/lm/models').json()['mine']}
	assert steps == {1: [20]}
	early = {**body, 'name': 'early', 'checkpoint': 20}
	queued = client.get(f'/api/jobs/{client.post("/api/lm/exports", json=early).json()["job"]}')
	early_folder = final.parent / 'checkpoints' / 'step-20'
	assert KINDS['lm_export'].argv(queued.json())[4] == str(early_folder)
	gone = client.post('/api/lm/exports', json={**early, 'name': 'gone', 'checkpoint': 30})
	assert gone.status_code == 404


def test_export_takes_a_from_scratch_gpt_but_not_as_adapter(data_root: Path) -> None:
	"""처음부터 학습한 GPT 도 병합 모델 · GGUF 로 줄 서고, 어댑터로는 안 돼요."""
	made = client.post('/api/lm/experiments', json={'kind': 'pretrain', 'config': {'dataset': 'd'}})
	experiment = made.json()['id']
	final = data_root / 'lm' / 'experiments' / 'gpt' / 'final'
	with connect() as conn:
		conn.execute(
			"INSERT INTO lm_run (experiment, seed, status, final) VALUES (%s, 1, 'done', %s)",
			(experiment, str(final)),
		)
	body = {'experiment': experiment, 'format': 'gguf', 'name': 'gpt-q4'}
	assert client.post('/api/lm/exports', json=body).status_code == 200
	adapter = client.post('/api/lm/exports', json={**body, 'format': 'adapter', 'name': 'gpt-a'})
	assert adapter.status_code == 400
	assert '어댑터' in adapter.text


def test_serve_needs_a_gguf_export_and_llama_server(
	data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""GGUF 가 없거나 llama-server 가 없으면 띄우지 않고 이유를 알려줘요."""
	monkeypatch.setenv('HEIMDALL_LLAMA_CPP', str(data_root / 'no-llama'))
	monkeypatch.setenv('PATH', str(data_root))
	assert client.get('/api/lm/serve').json()['state'] == 'stopped'
	missing = client.post('/api/lm/serve/start', json={'name': 'nothing'})
	assert missing.status_code == 404
	folder = data_root / 'lm' / 'exports' / 'tiny'
	folder.mkdir(parents=True)
	(folder / 'model-Q8_0.gguf').write_bytes(b'x')
	unbuilt = client.post('/api/lm/serve/start', json={'name': 'tiny'})
	assert unbuilt.status_code == 404
	assert 'llama-server' in unbuilt.json()['error']
	assert client.post('/api/lm/serve/test', json={'prompt': '안녕'}).status_code == 404


def test_gpu_serve_is_a_gpu_job_that_holds_the_gpu(
	data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""GPU 서빙은 병합 모델을 vLLM 으로 띄우는 GPU 작업이라, 떠 있는 동안 GPU 학습은 기다려요."""
	from heimdall.studio.lm_serve import vllm_argv
	from heimdall.studio.worker import log_path

	monkeypatch.setenv('PATH', str(data_root))
	monkeypatch.delenv('HEIMDALL_VLLM', raising=False)
	gpu = {'name': 'merged-1', 'engine': 'gpu'}
	unset = client.post('/api/lm/serve/start', json=gpu)
	assert unset.status_code == 404
	folder = data_root / 'lm' / 'exports' / 'merged-1'
	folder.mkdir(parents=True)
	(folder / 'config.json').write_text('{}', encoding='utf-8')
	assert 'vLLM' in client.post('/api/lm/serve/start', json=gpu).json()['error']

	monkeypatch.setenv('HEIMDALL_VLLM', '/opt/vllm')
	status = client.post('/api/lm/serve/start', json=gpu).json()
	assert (status['engine'], status['state'], status['name']) == ('gpu', 'queued', 'merged-1')
	assert client.post('/api/lm/serve/start', json={'name': 'other'}).status_code == 409
	job = claim('gpu')
	assert job is not None and job['kind'] == 'lm_serve_gpu'
	assert KINDS['lm_serve_gpu'].argv(job)[3:] == ['serve-gpu', 'merged-1', '--gpu-memory', '0.6']
	argv = vllm_argv('merged-1', 0.8)
	assert argv[:3] == ['/opt/vllm', 'serve', str(folder)]
	assert argv[argv.index('--port') + 1] == '8501'
	assert argv[argv.index('--gpu-memory-utilization') + 1] == '0.8'
	assert argv[argv.index('--max-model-len') + 1] == '4096'
	(folder / 'config.json').write_text('{"vision_config": {}}', encoding='utf-8')
	seeing = vllm_argv('merged-1', 0.85)
	assert seeing[seeing.index('--max-model-len') + 1] == '2048'
	assert '--limit-mm-per-prompt' in seeing
	(folder / 'config.json').write_text('{}', encoding='utf-8')
	log = log_path(job['id'])
	log.parent.mkdir(parents=True, exist_ok=True)
	log.write_text('Loading weights took 3.1 seconds\n', encoding='utf-8')
	starting = client.get('/api/lm/serve').json()
	assert (starting['state'], starting['detail'][:7]) == ('starting', 'Loading')
	with connect() as conn:
		conn.execute("INSERT INTO job (kind, input, resource) VALUES ('lm_sft', '{}', 'gpu')")
	assert claim('gpu') is None

	assert client.post('/api/lm/serve/stop').json()['state'] == 'stopped'
	assert client.get(f'/api/jobs/{job["id"]}').json()['status'] == 'canceled'

	assert client.post('/api/lm/serve/start', json=gpu).json()['state'] == 'queued'
	with connect() as conn:
		row = conn.execute(
			"UPDATE job SET status = 'failed' WHERE kind = 'lm_serve_gpu' AND status = 'queued'"
			' RETURNING id'
		).fetchone()
	assert row is not None
	log = log_path(row['id'])
	log.parent.mkdir(parents=True, exist_ok=True)
	log.write_text('loading\nValueError: not enough KV cache\n', encoding='utf-8')
	failed = client.get('/api/lm/serve').json()
	assert (failed['state'], failed['error']) == ('failed', 'ValueError: not enough KV cache')


def test_vllm_serves_an_adapter_on_its_base_and_logs_requests(
	data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""어댑터는 베이스에 LoRA 로 붙여요 (rank 는 vLLM 이 받는 값으로). 로그에서 요청만 골라요."""
	from heimdall.studio.lm_serve import _requests, vllm_argv

	monkeypatch.setenv('HEIMDALL_VLLM', '/opt/vllm')
	folder = data_root / 'lm' / 'exports' / 'lora-1'
	folder.mkdir(parents=True)
	adapter = {'r': 24, 'base_model_name_or_path': 'Qwen/Qwen3-0.6B'}
	(folder / 'adapter_config.json').write_text(json.dumps(adapter), encoding='utf-8')
	argv = vllm_argv('lora-1')
	assert argv[2:5] == ['Qwen/Qwen3-0.6B', '--enable-lora', '--lora-modules']
	assert argv[5] == f'lora-1={folder}'
	assert argv[argv.index('--max-lora-rank') + 1] == '32'
	base = data_root / 'vl-base'
	base.mkdir()
	(base / 'config.json').write_text('{"vision_config": {}}', encoding='utf-8')
	adapter['base_model_name_or_path'] = str(base)
	(folder / 'adapter_config.json').write_text(json.dumps(adapter), encoding='utf-8')
	seeing = vllm_argv('lora-1')
	assert seeing[seeing.index('--max-model-len') + 1] == '2048'

	log = data_root / 'serve.log'
	lines = [
		'INFO:     127.0.0.1:5000 - "POST /v1/chat/completions HTTP/1.1" 200 OK',
		'I slot print_timing: id  0 | task 0 |       total time =   19711.70 ms /  1309 tokens',
		'load_tensors: loading model',
	]
	log.write_text('\n'.join(lines), encoding='utf-8')
	assert _requests(log) == lines[1::-1]


def test_serving_several_models_at_one_address(
	data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""GPU 는 같은 베이스 어댑터 여럿을 vLLM 한 벌에, CPU 는 라우터로 GGUF 여럿을 한 주소에."""
	from heimdall.studio.lm_serve import _cpu_argv, vllm_argv

	monkeypatch.setenv('HEIMDALL_VLLM', '/opt/vllm')
	exports = data_root / 'lm' / 'exports'
	for name, rank in (('lora-1', 8), ('lora-2', 48)):
		(exports / name).mkdir(parents=True)
		adapter = {'r': rank, 'base_model_name_or_path': 'Qwen/Qwen3-0.6B'}
		(exports / name / 'adapter_config.json').write_text(json.dumps(adapter), encoding='utf-8')
	argv = vllm_argv('lora-1', 0.6, ['lora-2'])
	start = argv.index('--lora-modules') + 1
	assert argv[start : start + 2] == [
		f'lora-1={exports / "lora-1"}',
		f'lora-2={exports / "lora-2"}',
	]
	assert argv[argv.index('--max-loras') + 1] == '2'
	assert argv[argv.index('--max-lora-rank') + 1] == '64'
	other = {'r': 8, 'base_model_name_or_path': 'Qwen/Qwen3-1.7B'}
	(exports / 'lora-3').mkdir()
	(exports / 'lora-3' / 'adapter_config.json').write_text(json.dumps(other), encoding='utf-8')
	with pytest.raises(ValueError, match='베이스'):
		vllm_argv('lora-1', 0.6, ['lora-3'])
	(exports / 'merged').mkdir()
	(exports / 'merged' / 'config.json').write_text('{}', encoding='utf-8')
	with pytest.raises(ValueError, match='어댑터'):
		vllm_argv('merged', 0.6, ['lora-1'])
	gpu = {'name': 'lora-1', 'engine': 'gpu', 'also': ['lora-2', 'lora-1']}
	status = client.post('/api/lm/serve/start', json=gpu).json()
	assert status['names'] == ['lora-1', 'lora-2']
	job = claim('gpu')
	assert job is not None and KINDS['lm_serve_gpu'].argv(job)[-2:] == ['--also', 'lora-2']
	client.post('/api/lm/serve/stop')

	built = data_root / 'llama' / 'build' / 'bin' / 'llama-server'
	built.parent.mkdir(parents=True)
	built.write_text('', encoding='utf-8')
	monkeypatch.setenv('HEIMDALL_LLAMA_CPP', str(data_root / 'llama'))
	for name in ('small', 'big'):
		(exports / name).mkdir()
		(exports / name / 'model-Q4_K_M.gguf').write_bytes(b'x')
	single = _cpu_argv('small', ())
	assert single[1:5] == ['-m', str(exports / 'small' / 'model-Q4_K_M.gguf'), '--alias', 'small']
	routed = _cpu_argv('small', ('big',))
	room = Path(routed[routed.index('--models-dir') + 1])
	assert sorted(path.name for path in room.iterdir()) == ['big', 'small']
	assert (room / 'big').resolve() == (exports / 'big').resolve()
	assert routed[routed.index('--models-max') + 1] == '2'
	with pytest.raises(LookupError):
		_cpu_argv('small', ('lora-1',))


def test_outside_calls_need_the_serving_key(monkeypatch: pytest.MonkeyPatch) -> None:
	"""/lm/v1 은 로그인 없이 서빙 키로만 불러요. 키가 없으면 막고, 맞으면 서빙으로 넘겨요."""
	import httpx

	from heimdall.studio import lm_serve

	seen: list[httpx.Request] = []

	def answer(request: httpx.Request) -> httpx.Response:
		seen.append(request)
		return httpx.Response(200, json={'object': 'list', 'data': [{'id': 'small'}]})

	outside = TestClient(app, base_url='http://127.0.0.1:8400', client=('203.0.113.9', 1))
	monkeypatch.setattr(lm_serve, '_key', lambda: None)
	assert outside.get('/lm/v1/models').status_code == 403
	monkeypatch.setattr(lm_serve, '_key', lambda: 'k-123')
	assert outside.get('/lm/v1/models', headers={'Authorization': 'Bearer no'}).status_code == 401
	monkeypatch.setattr(
		lm_serve, '_client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer))
	)
	good = {'Authorization': 'Bearer k-123'}
	assert outside.get('/lm/v1/../health', headers=good).status_code == 404
	reply = outside.get('/lm/v1/models', headers=good)
	assert reply.status_code == 200 and reply.json()['data'] == [{'id': 'small'}]
	assert str(seen[0].url) == 'http://127.0.0.1:8501/v1/models'
	assert seen[0].headers['authorization'] == 'Bearer k-123'


def test_vision_runs_take_images_in_chat_and_export_with_mmproj(data_root: Path) -> None:
	"""VLM run · 베이스만 채팅에 이미지를 붙이고, GGUF 는 비전 파일(mmproj)과 같이 보여요."""
	config = {**SFT, 'base': 'Qwen/Qwen3-VL-2B-Instruct', 'vision': True}
	reply = client.post('/api/lm/experiments', json={'kind': 'sft', 'config': config})
	assert reply.status_code == 200, reply.text
	experiment = reply.json()['id']
	with connect() as conn:
		conn.execute(
			"INSERT INTO lm_run (experiment, seed, status, final) VALUES (%s, 1, 'done', 'f')",
			(experiment,),
		)
	models = client.get('/api/lm/chat/models').json()
	assert [(m['id'], m['vision']) for m in models] == [
		('f', True),
		('Qwen/Qwen3-VL-2B-Instruct', True),
	]
	_sft_experiment()
	question = {'messages': [{'role': 'user', 'content': '뭐가 보여요?', 'image': 'aGk='}]}
	text_only = client.post('/api/lm/chat', json={**question, 'model': 'Qwen/Qwen3-0.6B'})
	assert text_only.status_code == 400
	body = {'experiment': experiment, 'format': 'gguf', 'name': 'vlm'}
	assert client.post('/api/lm/exports', json=body).status_code == 200

	folder = data_root / 'lm' / 'exports' / 'vlm-done'
	folder.mkdir(parents=True)
	(folder / 'mmproj-F16.gguf').write_bytes(b'v')
	(folder / 'model-Q4_K_M.gguf').write_bytes(b'm')
	listed = {row['name']: row for row in client.get('/api/lm/exports').json()}
	assert listed['vlm-done']['gguf'].endswith('model-Q4_K_M.gguf')
	assert listed['vlm-done']['vision'] is True


ATOM_REPLY = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<title>Gated Attention</title><summary>A sigmoid gate after SDPA.</summary></entry></feed>"""

CARD_REPLY = """Here it is:
```json
{"name": "Gated Attention v2", "group": "arch", "paper": "Qiu et al. 2025", "fits": "ok",
 "title": {"ko": "게이트", "en": "Gate"}, "idea": {"ko": "아이디어", "en": "Idea"},
 "metric": {"ko": "손실", "en": "Loss"}, "cautions": [], "switch": "model.rope"}
```"""


def test_paper_card_draft_save_and_delete(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""arXiv 초록으로 도우미가 초안을 만들고, 저장한 카드는 스위치 없이 라이브러리 뒤에 붙어요."""
	asked: list[str] = []
	monkeypatch.setattr(
		'heimdall.studio.lm_routes.ask_text', lambda system, text: asked.append(text) or CARD_REPLY
	)
	monkeypatch.setattr('urllib.request.urlopen', lambda url, timeout: io.BytesIO(ATOM_REPLY))
	no_text = client.post('/api/lm/techniques/draft', json={'url': 'https://example.com/paper'})
	assert no_text.status_code == 400
	draft = client.post(
		'/api/lm/techniques/draft', json={'url': 'https://arxiv.org/abs/2505.06708'}
	).json()
	assert 'A sigmoid gate after SDPA.' in asked[0]
	assert (draft['id'], draft['switch'], draft['url']) == (
		'gated-attention-v2',
		None,
		'https://arxiv.org/abs/2505.06708',
	)
	assert client.post('/api/lm/techniques', json=draft).status_code == 200
	assert (data_root / 'lm/techniques/gated-attention-v2.yaml').exists()
	mine = client.get('/api/lm/techniques').json()[-1]
	assert (mine['id'], mine['mine'], mine['switch']) == ('gated-attention-v2', True, None)
	assert client.post('/api/lm/techniques', json=draft).status_code == 409
	assert client.post('/api/lm/techniques', json={**draft, 'id': 'rope'}).status_code == 409
	assert client.post('/api/lm/techniques', json={**draft, 'id': '../x'}).status_code == 400
	assert client.delete('/api/lm/techniques/rope').status_code == 404
	assert client.delete('/api/lm/techniques/gated-attention-v2').status_code == 200
	assert client.get('/api/lm/techniques').json()[-1].get('mine') is None


def test_corpus_upload_build_and_compare(data_root: Path) -> None:
	"""말뭉치 파일을 올려 CPU 작업으로 줄 세우고, 데이터셋마다 글자당 토큰을 견줘요."""
	sent = client.post(
		'/api/lm/corpora/wiki/files', files={'file': ('a.txt', '옛날 옛적에'.encode())}
	)
	assert sent.json() == {'path': 'lm/corpora/wiki/a.txt'}
	assert (
		client.post('/api/lm/corpora/wiki/files', files={'file': ('a.csv', b'x')}).status_code
		== 400
	)
	hidden = client.post('/api/lm/corpora/.x/files', files={'file': ('b.txt', b'x')})
	assert hidden.status_code == 400
	body = {'source': 'lm/corpora/wiki', 'name': 'wiki', 'vocab_size': 8000, 'korean': False}
	assert client.post('/api/lm/corpora/build', json={**body, 'source': '/etc'}).status_code == 403
	assert client.post('/api/lm/corpora/build', json={**body, 'source': 'lm/x'}).status_code == 404
	made = client.post('/api/lm/corpora/build', json=body).json()
	assert made['reuses_clean'] is False
	job = claim('cpu')
	assert job is not None and job['kind'] == 'lm_corpus'
	argv = KINDS['lm_corpus'].argv(job)
	assert argv[3:] == [
		'corpus',
		'lm/corpora/wiki',
		'--name',
		'wiki',
		'--vocab-size',
		'8000',
		'--min-chars',
		'50',
		'--any-language',
	]
	folder = data_root / 'lm/datasets/wiki-8k'
	folder.mkdir(parents=True)
	info = {'corpus': str(data_root / 'lm/clean/wiki.parquet'), 'vocab_size': 8000}
	info |= {'documents': 10, 'characters': 1000, 'train_tokens': 600, 'val_tokens': 110}
	(folder / 'info.json').write_text(json.dumps(info), encoding='utf-8')
	assert client.post('/api/lm/corpora/build', json=body).status_code == 409
	listed = client.get('/api/lm/corpora').json()
	assert listed['sources'] == [{'path': 'lm/corpora/wiki', 'files': 1, 'bytes': 16}]
	assert listed['datasets'] == [
		{
			'path': 'lm/datasets/wiki-8k',
			'tokenizer': 'lm/datasets/wiki-8k/tokenizer.json',
			'corpus': 'lm/clean/wiki.parquet',
			'vocab_size': 8000,
			'documents': 10,
			'characters': 1000,
			'tokens_per_char': 0.7,
		}
	]
	assert listed['jobs'][0]['status'] == 'running'


def test_pair_recipe_candidates_become_blind_votes(data_root: Path) -> None:
	"""질문마다 모델 둘의 답 후보를 GPU 작업으로 쓰고, 고른 후보는 투표로 남아 선호 쌍이 돼요."""
	chats = data_root / 'lm/sft/a/train.jsonl'
	chats.parent.mkdir(parents=True)
	chats.write_text('{"messages": []}\n', encoding='utf-8')
	(data_root / 'lm/m').mkdir()
	body = {'source': 'lm/sft/a/train.jsonl', 'models': ['Qwen/Qwen3-0.6B', 'lm/m'], 'limit': 2}
	assert (
		client.post('/api/lm/pairs', json={**body, 'models': ['lm/m', 'lm/m']}).status_code == 400
	)
	assert (
		client.post('/api/lm/pairs', json={**body, 'models': ['/etc', 'lm/m']}).status_code == 403
	)
	assert client.post('/api/lm/pairs', json={**body, 'source': 'lm/x.jsonl'}).status_code == 404
	made = client.post('/api/lm/pairs', json=body).json()
	job = claim('gpu')
	assert job is not None and job['id'] == made['job']
	argv = KINDS['lm_pairs'].argv(job)
	assert argv[3:9] == [
		'pairs',
		'lm/sft/a/train.jsonl',
		'--models',
		'Qwen/Qwen3-0.6B',
		'lm/m',
		'--out',
	]
	ask = [{'role': 'user', 'content': '사과 색은?'}]
	rows = [
		{
			'prompt': ask,
			'answers': [{'model': 'a', 'text': '빨개요'}, {'model': 'b', 'text': '파래요'}],
		},
		{'prompt': ask, 'answers': [{'model': 'a', 'text': ' '}, {'model': 'b', 'text': '파래요'}]},
	]
	out = Path(argv[9])
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), 'utf-8')
	assert finish(job, 0, {'done': str(out), 'questions': 2}) == 'done'
	assert client.get('/api/lm/pairs').json()[0] | {'input': None, 'progress': None} == {
		'id': job['id'],
		'status': 'done',
		'input': None,
		'progress': None,
		'error': None,
		'drafts': 1,
		'voted': 0,
	}
	[draft] = client.get(f'/api/lm/pairs/{job["id"]}/drafts').json()
	picked = client.post(f'/api/lm/pair-drafts/{draft["id"]}/vote', json={'picked': 0})
	assert picked.status_code == 200
	assert (
		client.post(f'/api/lm/pair-drafts/{draft["id"]}/vote', json={'picked': 0}).status_code
		== 404
	)
	assert client.get(f'/api/lm/pairs/{job["id"]}/drafts').json() == []
	exported = client.post('/api/lm/votes/export').json()
	assert exported['count'] == 1
	pair = json.loads((data_root / exported['paths'][0]).read_text(encoding='utf-8'))
	assert (pair['chosen'][0]['content'], pair['rejected'][0]['content']) == ('빨개요', '파래요')


def test_lm_env_reports_packages_tools_and_queue(monkeypatch: pytest.MonkeyPatch) -> None:
	"""LM 환경 점검: 패키지 버전 · CUDA 빌드 · 모델 캐시 · 도구 · 작업 큐 · 토큰 · 도우미예요."""
	monkeypatch.setattr(
		'heimdall.studio.lm_serve._version',
		lambda name: '2.15.0+cu130' if name == 'torch' else '1.0',
	)
	monkeypatch.setenv('HF_TOKEN', 'x')
	with connect() as conn:
		enqueue(conn, 'lm_corpus', {'source': 'lm/corpora/a', 'name': 'a'})
	env = client.get('/api/lm/env').json()
	assert env['packages']['torch'] == '2.15.0+cu130' and env['cuda'] == '13.0'
	assert env['queue'] == {'ok': True, 'queued': 1, 'running': 0}
	assert env['hf_token'] is True and isinstance(env['assistant'], bool)
	assert set(env['cache']) == {'path', 'models', 'bytes', 'free_gb'}
	assert isinstance(env['llama_cpp'], bool) and isinstance(env['vllm'], bool)
	# PyPI 기본 torch 는 버전 꼬리가 없어서 CUDA 런타임 패키지 버전을 읽어요
	runtime = {'torch': '2.15.0', 'nvidia-cuda-runtime': '13.2.86'}
	monkeypatch.setattr('heimdall.studio.lm_serve._version', runtime.get)
	assert client.get('/api/lm/env').json()['cuda'] == '13.2'
	monkeypatch.setattr('heimdall.studio.lm_serve._version', {'torch': '2.15.0+cpu'}.get)
	assert client.get('/api/lm/env').json()['cuda'] is None


def test_upload_export_to_hugging_face(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""다 내보낸 것만 HF 토큰이 있으면 올리기 작업으로 줄 서고, 카드가 없으면 짧은 카드도 올려요."""
	from heimdall.studio import lm_serve

	folder = data_root / 'lm' / 'exports' / 'lora-1'
	folder.mkdir(parents=True)
	adapter = {'r': 8, 'base_model_name_or_path': 'Qwen/Qwen3-0.6B'}
	(folder / 'adapter_config.json').write_text(json.dumps(adapter), encoding='utf-8')
	body = {'repo': 'me/lora-1'}
	assert client.post('/api/lm/exports/none/upload', json=body).status_code == 404
	monkeypatch.setattr(lm_serve, 'key_env', dict)
	assert client.post('/api/lm/exports/lora-1/upload', json=body).status_code == 403
	monkeypatch.setattr(lm_serve, 'key_env', lambda: {'HF_TOKEN': 'hf_x'})
	made = client.post('/api/lm/exports/lora-1/upload', json=body).json()['job']
	job = claim('cpu')
	assert job is not None and job['id'] == made
	assert KINDS['lm_upload'].argv(job)[3:] == ['hf-upload', 'lora-1', 'me/lora-1', '--private']
	calls: list[tuple] = []

	class Hub:
		def __init__(self, token: str) -> None:
			calls.append(('token', token))

		def create_repo(self, repo: str, private: bool, exist_ok: bool) -> str:
			calls.append(('repo', repo, private))
			return f'https://huggingface.co/{repo}'

		def upload_file(self, path_or_fileobj: bytes, path_in_repo: str, repo_id: str) -> None:
			calls.append(('file', path_in_repo, path_or_fileobj.decode()))

		def upload_folder(self, folder_path: str, repo_id: str, commit_message: str) -> None:
			calls.append(('folder', folder_path))

	monkeypatch.setattr(lm_serve, 'HfApi', Hub)
	assert lm_serve.upload_export('lora-1', 'me/lora-1', True) == {
		'done': 'https://huggingface.co/me/lora-1'
	}
	assert calls[:2] == [('token', 'hf_x'), ('repo', 'me/lora-1', True)]
	assert calls[2][:2] == ('file', 'README.md') and 'base_model: Qwen/Qwen3-0.6B' in calls[2][2]
	assert calls[3] == ('folder', str(folder))
	finish(job, 0, {'done': 'https://huggingface.co/me/lora-1'})
	row = next(row for row in client.get('/api/lm/exports').json() if row['name'] == 'lora-1')
	assert row['upload'] == {
		'repo': 'me/lora-1',
		'state': 'done',
		'url': 'https://huggingface.co/me/lora-1',
		'error': None,
	}
