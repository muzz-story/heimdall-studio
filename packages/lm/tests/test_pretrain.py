"""토크나이저 → 데이터셋 → 사전학습을 heimdall-lm 명령 그대로 끝까지 돌려요."""

import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from tokenizers import Tokenizer

from heimdall.lm.cli import main
from heimdall.lm.corpus import build_dataset, korean_share, strip_noise
from heimdall.lm.model import load_model

SMALL = {'layers': 2, 'd_model': 64, 'heads': 4, 'context': 32}
"""CPU 에서 몇 초면 도는 크기."""


@pytest.fixture
def lm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> 'Lm':
	"""작은 말뭉치가 든 데이터 폴더와 명령 실행기예요. CPU 만 써요."""
	monkeypatch.setattr('heimdall.core.config.DATA_ROOT', tmp_path)
	monkeypatch.setattr('heimdall.lm.pretrain.accelerator', lambda: 'cpu')
	(tmp_path / 'corpus').mkdir()
	animals = ['토끼', '거북이', '여우', '곰', '호랑이']
	places = ['숲', '강가', '마을', '산', '바다']
	texts = [
		f'옛날 옛적에 {animals[i % 5]}가 {places[i // 5 % 5]}에 살았습니다. '
		f'{animals[i % 5]}는 매일 {places[i // 5 % 5]}에서 놀았습니다.'
		for i in range(300)
	]
	pq.write_table(pa.table({'text': [*texts, '', None]}), tmp_path / 'corpus' / 'a.parquet')
	(tmp_path / 'corpus' / 'b.txt').write_text('줄이\n\n여러 개인 글 하나', encoding='utf-8')
	return Lm(tmp_path, monkeypatch, capsys)


class Lm:
	"""heimdall-lm 명령을 실행하고 결과 JSON 을 돌려줘요."""

	def __init__(
		self, root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
	) -> None:
		"""데이터 폴더와 pytest 도구를 기억해요."""
		self.root = root
		self.monkeypatch = monkeypatch
		self.capsys = capsys

	def __call__(self, *args: str) -> dict:
		"""명령을 실행하고 표준 출력 마지막 줄을 읽어요."""
		self.monkeypatch.setattr('sys.argv', ['heimdall-lm', *args])
		main()
		return json.loads(self.capsys.readouterr().out.splitlines()[-1])

	def prepare(self) -> dict:
		"""토크나이저와 데이터셋을 만들어요."""
		self('tokenizer', 'corpus', 'tok/tokenizer.json', '--vocab-size', '400')
		return self('dataset', 'corpus', 'tok/tokenizer.json', 'data')

	def config(self, name: str, **values: object) -> Path:
		"""실험 폴더에 config.yaml 을 써요."""
		path = self.root / name / 'config.yaml'
		path.parent.mkdir(exist_ok=True)
		config = {
			'dataset': 'data',
			'model': SMALL,
			'learning_rate': 3e-3,
			'warmup_steps': 5,
			'steps': 40,
			'batch_size': 8,
			'grad_accum': 2,
			'save_every': 10,
			'keep': 2,
			'prompts': ['옛날 옛적에'],
			'sample_tokens': 8,
			**values,
		}
		path.write_text(yaml.safe_dump(config), encoding='utf-8')
		return path


def _rows(file: Path) -> list[dict]:
	"""JSON 줄 파일을 읽어요."""
	return [json.loads(line) for line in file.read_text(encoding='utf-8').splitlines()]


def test_dataset_keeps_every_document_once(lm: Lm) -> None:
	"""글이 빠지거나 겹치지 않게 학습 · 검증으로 나뉘고, 토큰을 풀면 원래 글이에요."""
	info = lm.prepare()
	assert info['documents'] == 301
	tokenizer = Tokenizer.from_file(str(lm.root / 'data' / 'tokenizer.json'))
	texts = []
	for name in ('train', 'val'):
		ids = np.fromfile(lm.root / 'data' / f'{name}.bin', dtype=np.uint16)
		assert len(ids) == info[f'{name}_tokens']
		decoded = tokenizer.decode(ids.tolist(), skip_special_tokens=False)
		texts.append(decoded.split('<|endoftext|>')[:-1])
	train, val = texts
	assert (len(train), len(val)) == (297, 4)
	assert '줄이\n\n여러 개인 글 하나' in train + val
	# 말뭉치에 없던 글자도 잃지 않아요
	assert tokenizer.decode(tokenizer.encode('뷁 🦊 ok').ids) == '뷁 🦊 ok'

	with pytest.raises(FileExistsError):
		build_dataset(lm.root / 'corpus', lm.root / 'tok/tokenizer.json', lm.root / 'data')
	# .txt 하나는 글 하나라 다 검증으로 가요. 빈 학습 파일을 만들지 않고 알려요
	one = lm.root / 'one.txt'
	one.write_text('글 하나뿐이에요. ' * 50, encoding='utf-8')
	with pytest.raises(ValueError, match='학습에 남는 토큰이 없어요'):
		build_dataset(one, lm.root / 'tok/tokenizer.json', lm.root / 'one-data')
	assert not (lm.root / 'one-data').exists()
	assert not (lm.root / 'one-data.tmp').exists()


def test_noise_and_language_rules() -> None:
	"""위키 틀 · 각주 · 분류 · 태그를 지우고 링크는 글만 남겨요. 한글 몫은 글자만 세요."""
	raw = '{{정보 {{안쪽}}}}서울<ref>각주</ref>은 [[한강|큰 강]]과 [[산]]이 있다.'
	raw += '<br/>\n\n\n[[분류:도시]]'
	assert strip_noise(raw) == '서울은 큰 강과 산이 있다.'
	assert korean_share('한글 abc 123') == pytest.approx(2 / 5)
	assert korean_share('123 !!') == 0.0


def test_corpus_cleans_once_and_builds_each_vocab_size(lm: Lm) -> None:
	"""정리는 이름마다 한 번이고, 어휘 크기를 바꿔 부르면 토크나이저 · 데이터셋만 새로 만들어요."""
	raw = lm.root / 'raw'
	raw.mkdir()
	towns = [
		f'{{{{틀:도시}}}}마을 {i} 번지에는 [[강|맑은 강]]이 흐르고 사람들이 모여 삽니다.'
		for i in range(200)
	]
	copies = [town.replace(' ', '  ') for town in towns[:20]]
	english = ['This paragraph is written entirely in English and should be dropped.'] * 5
	pq.write_table(
		pa.table({'text': [*towns, *copies, *english, '짧은 글', None]}), raw / 'w.parquet'
	)
	(raw / 'book.md').write_text(
		'첫 문단은 충분히 길게 쓴 한국어 문장이라서 정리한 뒤에도 남아요. 그렇지요.',
		encoding='utf-8',
	)

	made = lm('corpus', 'raw', '--name', 'mini', '--vocab-size', '400', '--min-chars', '20')
	clean = made['clean']
	assert (clean['documents'], clean['kept']) == (227, 201)
	assert (clean['duplicate'], clean['language'], clean['short']) == (20, 5, 1)
	assert (made['done'], made['tokenizer']) == (
		'lm/datasets/mini-400',
		'lm/tokenizers/mini-400.json',
	)
	assert made['documents'] == 201
	texts = pq.read_table(lm.root / 'lm/clean/mini.parquet').column('text').to_pylist()
	assert not any('{{' in text or '[[' in text for text in texts)
	report = json.loads((lm.root / 'lm/clean/mini.json').read_text(encoding='utf-8'))
	assert report['samples']['dropped'][0]['reason'] == 'duplicate'

	(raw / 'w.parquet').unlink()  # 정리한 글을 다시 쓰면 원본이 없어도 돼요
	again = lm('corpus', 'raw', '--name', 'mini', '--vocab-size', '500')
	assert (again['done'], again['clean']['kept']) == ('lm/datasets/mini-500', 201)
	with pytest.raises(SystemExit):
		lm('corpus', 'raw', '--name', 'mini', '--vocab-size', '500')


@pytest.mark.parametrize('preset', ['gpt2', 'modern'])
def test_pretraining_learns_and_leaves_its_records(lm: Lm, preset: str) -> None:
	"""손실이 내려가고, 진행 줄 · 쓴 글 · 최근 체크포인트 · final 이 남아요."""
	lm.prepare()
	config = lm.config('exp', preset=preset)
	final = Path(lm('pretrain', str(config))['done'])
	run = config.parent / 'runs' / 'seed-1'
	assert final == run / 'final'

	metrics = _rows(run / 'metrics.jsonl')
	assert [row['step'] for row in metrics] == [10, 20, 30, 40]
	assert metrics[-1]['of'] == 40
	assert metrics[-1]['loss'] < metrics[0]['loss'] / 2

	looks = _rows(run / 'samples.jsonl')
	assert [row['step'] for row in looks] == [0, 10, 20, 30, 40]
	assert looks[-1]['val_loss'] < looks[0]['val_loss'] / 2
	sample = looks[-1]['samples'][0]
	assert sample['prompt'] == '옛날 옛적에'
	assert len(sample['next']) == 5
	assert sample['next'][0][1] >= sample['next'][1][1]

	assert sorted(path.name for path in (run / 'checkpoints').iterdir()) == ['step-30', 'step-40']
	assert sorted(path.name for path in final.iterdir()) == [
		'config.json',
		'model.safetensors',
		'tokenizer.json',
	]
	assert load_model(final).config.rope == (preset == 'modern')


def test_chat_continues_the_question(lm: Lm) -> None:
	"""처음부터 학습한 GPT 는 대화 틀 없이 마지막 질문을 이어 써요."""
	lm.prepare()
	final = lm('pretrain', str(lm.config('exp')))['done']
	body = {'messages': [{'role': 'user', 'content': '옛날 옛적에'}], 'max_tokens': 8, 'seed': 1}
	lm.monkeypatch.setattr('sys.stdin', io.StringIO(json.dumps(body, ensure_ascii=False)))
	summary = lm('chat', final, '--device', 'cpu')
	assert 0 < summary['tokens'] <= 8 and summary['text']


MOE = {**SMALL, 'gated_attention': True, 'moe': {'experts': 4, 'top_k': 2, 'shared': 1}}
"""전문가 4개 중 2개 + 공유 1개, Gated Attention 까지 켠 작은 모델."""


@pytest.mark.parametrize('balance', ['bias', 'aux', 'none'])
def test_moe_learns_and_records_expert_usage(lm: Lm, balance: str) -> None:
	"""MoE 도 손실이 내려가고, 레이어별 전문가 사용률 · 토큰별 전문가가 기록에 남아요."""
	lm.prepare()
	model = {**MOE, 'moe': {**MOE['moe'], 'balance': balance}}
	config = lm.config('moe', model=model)
	final = Path(lm('pretrain', str(config))['done'])
	run = config.parent / 'runs' / 'seed-1'

	metrics = _rows(run / 'metrics.jsonl')
	assert metrics[-1]['loss'] < metrics[0]['loss'] / 2
	usage = metrics[-1]['experts']
	assert len(usage) == SMALL['layers']
	assert all(len(layer) == 4 and abs(sum(layer) - 1) < 1e-3 for layer in usage)

	routing = _rows(run / 'samples.jsonl')[-1]['routing']
	assert routing['tokens'][0]
	assert len(routing['experts']) == SMALL['layers']
	assert len(routing['experts'][0]) == len(routing['tokens'])
	assert all(0 <= expert < 4 for layer in routing['experts'] for expert in layer)

	bias = load_model(final).state_dict()['blocks.0.feed_forward.bias']
	assert bool(bias.abs().sum()) == (balance == 'bias')


def test_moe_resume_keeps_the_balance(lm: Lm) -> None:
	"""MoE 도 끊겼다 이어서 하면 가중치 · bias · 사용률 기록이 안 끊긴 학습과 같아요."""
	lm.prepare()
	whole = lm.config('whole', model=MOE)
	lm('pretrain', str(whole))
	cut = lm.config('cut', model=MOE)
	with lm.monkeypatch.context() as patch:
		patch.setattr('heimdall.lm.pretrain.Run.step', _stop_at(25))
		with pytest.raises(SystemExit):
			lm('pretrain', str(cut))
	lm('pretrain', str(cut), '--resume')

	runs = [path.parent / 'runs' / 'seed-1' for path in (whole, cut)]
	first, second = (load_model(run / 'final').state_dict() for run in runs)
	for name, weight in first.items():
		torch.testing.assert_close(second[name], weight)
	usage = [[row['experts'] for row in _rows(run / 'metrics.jsonl')] for run in runs]
	assert usage[0] == usage[1]


def test_resume_matches_an_uninterrupted_run(lm: Lm) -> None:
	"""20스텝에서 끊겨도 이어서 하면, 안 끊긴 학습과 가중치 · 기록이 똑같아요."""
	lm.prepare()
	whole = lm.config('whole')
	lm('pretrain', str(whole))
	cut = lm.config('cut')
	# 학습률 스케줄이 전체 스텝으로 정해져서, steps 를 줄이지 않고 도중에 멈춰요
	with lm.monkeypatch.context() as patch:
		patch.setattr('heimdall.lm.pretrain.Run.step', _stop_at(25))
		with pytest.raises(SystemExit):
			lm('pretrain', str(cut))
	lm('pretrain', str(cut), '--resume')

	runs = [path.parent / 'runs' / 'seed-1' for path in (whole, cut)]
	first, second = (load_model(run / 'final').state_dict() for run in runs)
	for name, weight in first.items():
		torch.testing.assert_close(second[name], weight)
	records = [_rows(run / 'samples.jsonl') for run in runs]
	assert records[0] == records[1]
	losses = [[(row['step'], row['loss']) for row in _rows(run / 'metrics.jsonl')] for run in runs]
	assert losses[0] == losses[1]


def _stop_at(limit: int) -> object:
	"""limit 스텝에서 꺼지는 학습 스텝이에요 (전원이 나간 것처럼)."""
	from heimdall.lm.pretrain import Run

	real = Run.step

	def step(run: Run, number: int) -> tuple[torch.Tensor, torch.Tensor]:
		if number == limit:
			raise RuntimeError('꺼짐')
		return real(run, number)

	return step


def test_finished_run_is_not_overwritten(lm: Lm) -> None:
	"""이미 학습한 폴더는 --resume 없이 다시 학습하지 않아요."""
	lm.prepare()
	config = str(lm.config('exp', steps=10))
	lm('pretrain', config)
	with pytest.raises(SystemExit):
		lm('pretrain', config)
	assert 'FileExistsError' in lm.capsys.readouterr().out


def test_missing_dataset_is_named(lm: Lm) -> None:
	"""데이터셋 폴더가 없으면 어느 경로인지 알려줘요."""
	with pytest.raises(SystemExit):
		lm('pretrain', str(lm.config('exp', dataset='nope')))
	assert str(lm.root / 'nope') in lm.capsys.readouterr().out


def test_other_model_shape_cannot_resume(lm: Lm) -> None:
	"""구조를 바꾼 설정으로는 이어서 학습하지 않아요."""
	lm.prepare()
	lm('pretrain', str(lm.config('exp', steps=10)))
	with pytest.raises(SystemExit):
		lm('pretrain', str(lm.config('exp', model={**SMALL, 'qk_norm': False})), '--resume')
	assert '모델 구조가' in lm.capsys.readouterr().out


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU 가 없어요')
@pytest.mark.parametrize('preset', ['gpt2', 'modern'])
def test_pretraining_on_gpu(lm: Lm, preset: str) -> None:
	"""GPU(bf16)에서도 끝까지 돌고 손실이 내려가요."""
	lm.monkeypatch.setattr('heimdall.lm.pretrain.accelerator', lambda: 'cuda')
	lm.prepare()
	config = lm.config('exp', preset=preset)
	lm('pretrain', str(config))
	run = config.parent / 'runs' / 'seed-1'
	assert json.loads((run / 'env.json').read_text(encoding='utf-8'))['device'] == 'cuda'
	metrics = _rows(run / 'metrics.jsonl')
	assert metrics[-1]['loss'] < metrics[0]['loss'] / 2
