"""SFT → 평가 → 내보내기를 heimdall-lm 명령 그대로 돌려요.

작은 Qwen3 모양 모델을 직접 만들어 CPU 에서 돌아요.
"""

import io
import json
import math
import shutil
from pathlib import Path
from typing import Literal

import pytest
import torch
import yaml
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (
	AutoModelForCausalLM,
	PreTrainedTokenizerFast,
	Qwen3Config,
	Qwen3ForCausalLM,
)

from heimdall.lm.sft import IGNORE, encode, pad_id, read_chats

TEMPLATE = (
	'{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}'
	'{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}'
)
"""Qwen 과 같은 모양의 대화 틀 (생각 칸만 뺐어요)."""

FRUITS = ['사과', '배', '감', '귤', '포도', '수박', '참외', '딸기']


def _chat(i: int) -> dict:
	"""과일 이름을 물으면 색을 답하는 대화예요."""
	fruit = FRUITS[i % len(FRUITS)]
	return {
		'messages': [
			{'role': 'user', 'content': f'{fruit} 색은?'},
			{'role': 'assistant', 'content': f'{fruit}는 {"빨강" if i % 2 else "노랑"}이에요.'},
		]
	}


def _pair(i: int) -> dict:
	"""같은 질문에 맞는 색(고른 답)과 틀린 색(안 고른 답)이에요 (TRL 대화 모양)."""
	chat = _chat(i)['messages']
	wrong = chat[1]['content'].replace('빨강', '?').replace('노랑', '빨강').replace('?', '노랑')
	return {
		'prompt': chat[:1],
		'chosen': [chat[1]],
		'rejected': [{'role': 'assistant', 'content': wrong}],
	}


def _problem(i: int) -> dict:
	"""과일 색 질문과 정답 색 한 단어예요 (GRPO 문제 모양)."""
	return {'question': f'{FRUITS[i % len(FRUITS)]} 색은?', 'answer': '빨강' if i % 2 else '노랑'}


def _short(i: int) -> dict:
	"""색 한 단어로만 답하는 대화예요. 이걸로 먼저 다듬어야 GRPO 답이 맞았다 틀렸다 해요."""
	problem = _problem(i)
	return {
		'messages': [
			{'role': 'user', 'content': problem['question']},
			{'role': 'assistant', 'content': problem['answer']},
		]
	}


@pytest.fixture
def base(tmp_path: Path) -> Path:
	"""어휘 300 · 2층짜리 Qwen3 모양 모델과 토크나이저 폴더예요."""
	folder = tmp_path / 'base'
	special = ['<|endoftext|>', '<|im_start|>', '<|im_end|>']
	tokenizer = Tokenizer(models.BPE())
	tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
	tokenizer.decoder = decoders.ByteLevel()
	trainer = trainers.BpeTrainer(
		vocab_size=300, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
	)
	texts = [m['content'] for i in range(16) for m in _chat(i)['messages']]
	tokenizer.train_from_iterator([*texts, 'user assistant'], trainer)
	fast = PreTrainedTokenizerFast(
		tokenizer_object=tokenizer, eos_token='<|im_end|>', pad_token='<|endoftext|>'
	)
	fast.chat_template = TEMPLATE
	fast.save_pretrained(folder)
	torch.manual_seed(0)
	shape = Qwen3Config(
		vocab_size=len(fast),
		hidden_size=64,
		intermediate_size=128,
		num_hidden_layers=2,
		num_attention_heads=4,
		num_key_value_heads=2,
		head_dim=16,
		max_position_embeddings=128,
		tie_word_embeddings=True,
		eos_token_id=fast.convert_tokens_to_ids('<|im_end|>'),
		pad_token_id=pad_id(fast),
	)
	Qwen3ForCausalLM(shape).save_pretrained(folder)
	return folder


@pytest.fixture
def lm(
	tmp_path: Path, base: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> 'Lm':
	"""대화 파일이 든 데이터 폴더와 명령 실행기예요. CPU 만 써요."""
	monkeypatch.setattr('heimdall.core.config.DATA_ROOT', tmp_path)
	for module in ('sft', 'evaluate'):
		monkeypatch.setattr(f'heimdall.lm.{module}.accelerator', lambda: 'cpu')
	(tmp_path / 'chats').mkdir()
	for name, numbers in (('train', range(1, 41)), ('eval', range(41, 45))):
		lines = [json.dumps(_chat(i), ensure_ascii=False) for i in numbers]
		(tmp_path / 'chats' / f'{name}.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
		pairs = [json.dumps(_pair(i), ensure_ascii=False) for i in numbers]
		(tmp_path / 'chats' / f'{name}-pairs.jsonl').write_text(
			'\n'.join(pairs) + '\n', encoding='utf-8'
		)
		for kind, make in (('problems', _problem), ('short', _short)):
			lines = [json.dumps(make(i), ensure_ascii=False) for i in numbers]
			(tmp_path / 'chats' / f'{name}-{kind}.jsonl').write_text(
				'\n'.join(lines) + '\n', encoding='utf-8'
			)
	return Lm(tmp_path, base, monkeypatch, capsys)


class Lm:
	"""heimdall-lm 명령을 실행하고 결과 JSON 을 돌려줘요."""

	def __init__(
		self,
		root: Path,
		base: Path,
		monkeypatch: pytest.MonkeyPatch,
		capsys: pytest.CaptureFixture[str],
	) -> None:
		"""데이터 폴더 · 베이스 모델과 pytest 도구를 기억해요."""
		self.root = root
		self.base = base
		self.monkeypatch = monkeypatch
		self.capsys = capsys

	def __call__(self, *args: str) -> dict:
		"""명령을 실행하고 표준 출력 마지막 줄을 읽어요."""
		from heimdall.lm.cli import main

		self.monkeypatch.setattr('sys.argv', ['heimdall-lm', *args])
		main()
		return json.loads(self.capsys.readouterr().out.splitlines()[-1])

	def config(self, name: str, **values: object) -> Path:
		"""실험 폴더에 config.yaml 을 써요."""
		path = self.root / name / 'config.yaml'
		path.parent.mkdir(exist_ok=True)
		config = {
			'base': str(self.base),
			'train': 'chats/train.jsonl',
			'eval': 'chats/eval.jsonl',
			'method': 'lora',
			'optimizer': 'adamw',
			'lora': {'r': 8, 'alpha': 16},
			'epochs': 4,
			'context': 64,
			'learning_rate': 1e-2,
			'warmup_steps': 2,
			'batch_size': 4,
			'grad_accum': 2,
			'log_every': 5,
			'save_every': 10,
			'keep': 2,
			'prompts': ['사과 색은?'],
			'sample_tokens': 8,
			**values,
		}
		path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
		return path


def _rows(path: Path) -> list[dict]:
	"""jsonl 파일을 읽어요."""
	return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def test_only_answers_are_learned(base: Path) -> None:
	"""질문 · 대화 틀은 손실에서 빼고, assistant 답과 끝 표시만 맞히게 해요 (여러 번 답해도)."""
	tokenizer = PreTrainedTokenizerFast.from_pretrained(base)
	messages = [
		{'role': 'system', 'content': '짧게 답해요.'},
		{'role': 'user', 'content': '사과 색은?'},
		{'role': 'assistant', 'content': '빨강'},
		{'role': 'user', 'content': '배 색은?'},
		{'role': 'assistant', 'content': '노랑'},
	]
	example = encode(tokenizer, messages, 200)
	assert example
	learned = [token for token in example.labels if token != IGNORE]
	assert tokenizer.decode(learned) == '빨강<|im_end|>\n노랑<|im_end|>\n'
	assert len(example.labels) == len(example.ids)


def test_cut_off_answer_is_dropped(base: Path) -> None:
	"""context 로 잘라서 답이 하나도 안 남는 대화는 빼요."""
	tokenizer = PreTrainedTokenizerFast.from_pretrained(base)
	assert encode(tokenizer, _chat(1)['messages'], 3) is None


def test_chat_must_end_with_an_answer(tmp_path: Path) -> None:
	"""답으로 끝나지 않는 줄은 몇 번째 줄인지 알려줘요."""
	path = tmp_path / 'bad.jsonl'
	path.write_text(
		json.dumps(_chat(1))
		+ '\n\n'
		+ json.dumps({'messages': [{'role': 'user', 'content': '?'}]}),
		encoding='utf-8',
	)
	with pytest.raises(ValueError, match='3번째 줄'):
		read_chats(path)


def test_sft_learns_and_leaves_its_records(lm: Lm) -> None:
	"""손실이 내려가고, 진행 줄 · 평가 손실 · 쓴 답 · 어댑터가 남아요."""
	config = lm.config('exp')
	result = lm('sft', str(config))
	run = config.parent / 'runs' / 'seed-1'
	assert result == {'done': str(run / 'final')}
	env = json.loads((run / 'env.json').read_text(encoding='utf-8'))
	assert (env['train_examples'], env['eval_examples'], env['steps']) == (40, 4, 20)
	assert 0 < env['trainable'] < env['parameters']
	metrics = _rows(run / 'metrics.jsonl')
	assert [row['step'] for row in metrics] == [5, 10, 15, 20]
	# 베이스가 아무것도 모르는 작은 모델이라 어댑터만으로는 천천히 배워요
	assert metrics[-1]['loss'] < metrics[0]['loss'] - 0.5
	samples = _rows(run / 'samples.jsonl')
	assert [row['step'] for row in samples] == [0, 10, 20]
	assert samples[-1]['val_loss'] < samples[0]['val_loss'] - 0.5
	assert sorted(path.name for path in (run / 'checkpoints').iterdir()) == ['step-10', 'step-20']
	assert (run / 'final' / 'adapter_model.safetensors').exists()
	assert not (run / 'final' / 'trainer.pt').exists()


def test_sft_resume_matches_an_uninterrupted_run(lm: Lm) -> None:
	"""13스텝에서 끊겨도 이어서 하면, 안 끊긴 학습과 어댑터 · 기록이 똑같아요 (dropout 까지)."""
	from safetensors.torch import load_file

	from heimdall.lm.sft import SftRun

	whole = lm.config('whole', lora={'r': 8, 'alpha': 16, 'dropout': 0.1})
	lm('sft', str(whole))
	cut = lm.config('cut', lora={'r': 8, 'alpha': 16, 'dropout': 0.1})
	real = SftRun.step

	def step(run: SftRun, number: int) -> tuple[torch.Tensor, torch.Tensor]:
		if number == 13:
			raise RuntimeError('꺼짐')
		return real(run, number)

	with lm.monkeypatch.context() as patch:
		patch.setattr(SftRun, 'step', step)
		with pytest.raises(SystemExit):
			lm('sft', str(cut))
	lm('sft', str(cut), '--resume')
	runs = [path.parent / 'runs' / 'seed-1' for path in (whole, cut)]
	first, second = (load_file(run / 'final' / 'adapter_model.safetensors') for run in runs)
	for name, weight in first.items():
		torch.testing.assert_close(second[name], weight)
	for name in ('metrics.jsonl', 'samples.jsonl'):
		rows = [
			[
				{k: v for k, v in row.items() if k != 'eta_s' and k != 'tokens_per_s'}
				for row in _rows(run / name)
			]
			for run in runs
		]
		assert rows[0] == rows[1]


DPO = {'objective': 'dpo', 'train': 'chats/train-pairs.jsonl', 'eval': 'chats/eval-pairs.jsonl'}
"""선호 쌍으로 다듬는 설정."""


def test_dpo_moves_toward_the_chosen_answers(lm: Lm) -> None:
	"""학습 전에는 고른 답 · 안 고른 답이 같은 무게(손실 ln 2)이고, 학습하면 고른 답 쪽으로 가요."""
	config = lm.config('dpo', **DPO, beta=0.5)
	lm('sft', str(config))
	run = config.parent / 'runs' / 'seed-1'
	env = json.loads((run / 'env.json').read_text(encoding='utf-8'))
	assert (env['train_examples'], env['steps']) == (40, 20)
	metrics = _rows(run / 'metrics.jsonl')
	assert {'accuracy', 'margin'} <= metrics[0].keys()
	assert metrics[-1]['margin'] > metrics[0]['margin']
	assert metrics[-1]['accuracy'] == 1.0
	samples = _rows(run / 'samples.jsonl')
	# 기준 모델과 같은 모델이라 보상 차이가 0 이고, 손실은 −log σ(0) = ln 2 예요
	assert samples[0]['val_loss'] == pytest.approx(0.6931, abs=1e-3)
	assert samples[-1]['val_loss'] < samples[0]['val_loss']
	assert samples[-1]['val_accuracy'] == 1.0
	assert (run / 'final' / 'adapter_model.safetensors').exists()


@pytest.mark.parametrize(('preference', 'beta'), [('simpo', 2.0), ('orpo', 0.1)])
def test_reference_free_losses_move_toward_the_chosen_answers(
	lm: Lm, preference: str, beta: float
) -> None:
	"""SimPO · ORPO 는 기준 모델 없이도 고른 답 쪽으로 가요 (앞선 정도 · 평가 손실)."""
	config = lm.config(preference, **DPO, preference=preference, beta=beta)
	lm('sft', str(config))
	run = config.parent / 'runs' / 'seed-1'
	metrics = _rows(run / 'metrics.jsonl')
	assert metrics[-1]['margin'] > metrics[0]['margin']
	samples = _rows(run / 'samples.jsonl')
	assert samples[-1]['val_loss'] < samples[0]['val_loss']
	assert samples[-1]['val_accuracy'] == 1.0


def test_dpo_continues_an_sft_adapter_and_resumes(lm: Lm) -> None:
	"""SFT 어댑터를 이어서 DPO 해요. 기준 모델도 그 어댑터이고, 끊겼다 이어도 똑같아요."""
	from safetensors.torch import load_file

	from heimdall.lm.sft import SftRun

	lm('sft', str(lm.config('first', epochs=1)))
	start = {**DPO, 'adapter': 'first/runs/seed-1/final', 'lora': {'r': 4, 'alpha': 8}}
	whole = lm.config('whole', **start)
	lm('sft', str(whole))
	cut = lm.config('cut', **start)
	real = SftRun.step

	def step(run: SftRun, number: int) -> tuple[torch.Tensor, torch.Tensor]:
		if number == 13:
			raise RuntimeError('꺼짐')
		return real(run, number)

	with lm.monkeypatch.context() as patch:
		patch.setattr(SftRun, 'step', step)
		with pytest.raises(SystemExit):
			lm('sft', str(cut))
	lm('sft', str(cut), '--resume')
	runs = [path.parent / 'runs' / 'seed-1' for path in (whole, cut)]
	assert _rows(runs[0] / 'samples.jsonl')[0]['val_loss'] == pytest.approx(0.6931, abs=1e-3)
	first, second = (load_file(run / 'final' / 'adapter_model.safetensors') for run in runs)
	for name, weight in first.items():
		torch.testing.assert_close(second[name], weight)
	adapter = json.loads((runs[0] / 'final' / 'adapter_config.json').read_text(encoding='utf-8'))
	assert adapter['r'] == 8


def test_pairs_need_a_question_and_two_different_answers(tmp_path: Path) -> None:
	"""질문이 user 로 끝나지 않거나 두 답이 같으면 몇 번째 줄인지 알려줘요."""
	from heimdall.lm.dpo import read_pairs

	path = tmp_path / 'pairs.jsonl'
	same = {'prompt': [{'role': 'user', 'content': 'q'}], 'chosen': 'a', 'rejected': 'a'}
	path.write_text(json.dumps(_pair(1)) + '\n' + json.dumps(same) + '\n', encoding='utf-8')
	with pytest.raises(ValueError, match='2번째 줄'):
		read_pairs(path)


GRPO = {
	'objective': 'grpo',
	'train': 'chats/train-problems.jsonl',
	'eval': 'chats/eval-problems.jsonl',
	'adapter': 'first/runs/seed-1/final',
	'group': 4,
	'answer_tokens': 12,
	'grad_accum': 2,
	'epochs': 1,
	'learning_rate': 5e-3,
	'beta': 0.05,
}
"""SFT 어댑터를 이어서 과일 색 문제로 다듬는 설정 (20 스텝 · 문제마다 답 4개)."""


def test_rewards_compare_the_last_line() -> None:
	"""마지막 줄(또는 <answer>)을 정답과 견줘요. 정답이 숫자면 마지막 숫자만 봐요."""
	from heimdall.lm.reward import correct, score

	assert correct('17 × 6 은\n102', '102')
	assert correct('답: 1,020개', '1020')
	assert correct('풀이 …\n<answer>72</answer>\n끝', '풀이 … #### 72')
	assert not correct('72만 원', '720000')
	assert not correct('102\n다시 보면 103', '102')
	assert correct('Seoul ', 'seoul')
	assert score('<answer>15</answer>', '15', ['answer', 'format']) == pytest.approx(1.2)
	assert score('15', '15', ['format']) == 0.0


def test_grpo_continues_an_sft_adapter_and_resumes(lm: Lm) -> None:
	"""답을 써 보고 채점한 기록이 남고, 끊겼다 이어도 안 끊긴 학습과 똑같아요."""
	from safetensors.torch import load_file

	from heimdall.lm.grpo import GrpoRun

	short = {'train': 'chats/train-short.jsonl', 'eval': 'chats/eval-short.jsonl'}
	lm('sft', str(lm.config('first', epochs=1, **short)))
	# 작은 시험 모델은 색을 거의 못 배워서, 답 길이로 채점해 맞은 답 · 틀린 답이 꼭 섞이게 해요
	lm.monkeypatch.setattr('heimdall.lm.grpo.score', lambda text, gold, rewards: len(text) % 2)
	whole = lm.config('whole', **GRPO)
	lm('sft', str(whole))
	cut = lm.config('cut', **GRPO)
	real = GrpoRun.step

	def step(run: GrpoRun, number: int) -> tuple[torch.Tensor, torch.Tensor]:
		if number == 13:
			raise RuntimeError('꺼짐')
		return real(run, number)

	with lm.monkeypatch.context() as patch:
		patch.setattr(GrpoRun, 'step', step)
		with pytest.raises(SystemExit):
			lm('sft', str(cut))
	lm('sft', str(cut), '--resume')
	runs = [path.parent / 'runs' / 'seed-1' for path in (whole, cut)]
	env = json.loads((runs[0] / 'env.json').read_text(encoding='utf-8'))
	assert (env['train_examples'], env['steps']) == (40, 20)
	metrics = _rows(runs[0] / 'metrics.jsonl')
	assert {'reward', 'solved', 'kl'} <= metrics[0].keys()
	assert all(row['kl'] >= 0 and 0 <= row['solved'] <= 1 for row in metrics)
	# 맞은 답 · 틀린 답이 섞여야 배울 거리가 있어요 (다 같으면 기울기가 0)
	assert any(0 < row['reward'] < 1 and row['grad_norm'] > 0 for row in metrics)
	assert metrics[0]['tokens_per_s'] > 0
	samples = _rows(runs[0] / 'samples.jsonl')
	assert {'val_solved', 'val_reward'} <= samples[0].keys()
	first, second = (load_file(run / 'final' / 'adapter_model.safetensors') for run in runs)
	for name, weight in first.items():
		torch.testing.assert_close(second[name], weight)
	timing = {'eta_s', 'tokens_per_s'}
	again = _rows(runs[1] / 'metrics.jsonl')
	assert [{k: v for k, v in row.items() if k not in timing} for row in again] == [
		{k: v for k, v in row.items() if k not in timing} for row in metrics
	]


def test_grpo_clips_later_updates(lm: Lm) -> None:
	"""같은 답 묶음으로 여러 번 고치면 두 번째부터 비율을 잘라서, 잘라낸 비율이 기록돼요."""
	from heimdall.lm.grpo import clipped_gain

	ratio = torch.tensor([0.5, 1.0, 1.5])
	# 이득이 + 면 비율을 1 + clip 까지만, − 면 1 − clip 까지만 믿어요
	assert clipped_gain(ratio, torch.tensor(1.0), 0.2).tolist() == pytest.approx([0.5, 1.0, 1.2])
	assert clipped_gain(ratio, torch.tensor(-1.0), 0.2).tolist() == pytest.approx([-0.8, -1, -1.5])
	short = {'train': 'chats/train-short.jsonl', 'eval': 'chats/eval-short.jsonl'}
	lm('sft', str(lm.config('first', epochs=1, **short)))
	lm.monkeypatch.setattr('heimdall.lm.grpo.score', lambda text, gold, rewards: len(text) % 2)
	config = lm.config('clip', **{**GRPO, 'steps': 4, 'log_every': 2, 'updates': 3, 'clip': 0.05})
	lm('sft', str(config))
	metrics = _rows(config.parent / 'runs' / 'seed-1' / 'metrics.jsonl')
	assert all(0 <= row['clipped'] <= 1 for row in metrics)
	assert any(row['clipped'] > 0 for row in metrics)


def test_rest_rounds_keep_right_answers_and_resume(lm: Lm) -> None:
	"""바퀴마다 맞은 답을 rounds/ 에 남겨 SFT 하고, 바퀴 중간에 끊겼다 이어도 똑같아요."""
	from safetensors.torch import load_file

	from heimdall.lm.rest import RestRun

	# 작은 시험 모델은 색을 못 맞혀서, 답 길이로 맞음을 정하고 끝 토큰 검사는 늘 통과시켜요
	lm.monkeypatch.setattr('heimdall.lm.rest.correct', lambda text, gold: len(text) % 2 == 1)
	lm.monkeypatch.setattr('heimdall.lm.rest._stop_ids', lambda model, tokenizer: range(10**6))
	rest = {
		**{k: v for k, v in GRPO.items() if k not in ('adapter', 'beta', 'epochs')},
		'objective': 'rest',
		'rounds': 2,
		'round_steps': 3,
		'round_problems': 6,
		'per_problem': 2,
		'past_rounds': 1,
		'batch_size': 2,
		'grad_accum': 1,
		'warmup_steps': 1,
		'save_every': 1,
		'log_every': 1,
	}
	whole = lm.config('whole', **rest)
	lm('sft', str(whole))
	cut = lm.config('cut', **rest)
	real = RestRun.step

	def step(run: RestRun, number: int) -> tuple[torch.Tensor, torch.Tensor]:
		if number == 4:
			raise RuntimeError('꺼짐')
		return real(run, number)

	with lm.monkeypatch.context() as patch:
		patch.setattr(RestRun, 'step', step)
		with pytest.raises(SystemExit):
			lm('sft', str(cut))
	lm('sft', str(cut), '--resume')
	runs = [path.parent / 'runs' / 'seed-1' for path in (whole, cut)]
	assert json.loads((runs[0] / 'env.json').read_text(encoding='utf-8'))['steps'] == 6
	first = _rows(runs[0] / 'rounds' / 'round-1.jsonl')
	assert 0 < first[0]['solved'] < 1 and first[1].keys() == {'problem', 'ids', 'text'}
	assert len(first) - 1 <= 6 * 2
	metrics = _rows(runs[0] / 'metrics.jsonl')
	assert [row['round'] for row in metrics] == [1, 1, 1, 2, 2, 2]
	assert all(row['kept'] > 0 and row['solved'] == row['reward'] for row in metrics)
	# past_rounds 1 이라 2바퀴는 1바퀴에 남긴 답도 같이 배워요
	made = len(_rows(runs[0] / 'rounds' / 'round-2.jsonl')) - 1
	assert metrics[-1]['kept'] == made + len(first) - 1
	assert 'val_solved' in _rows(runs[0] / 'samples.jsonl')[0]
	old, new = (load_file(run / 'final' / 'adapter_model.safetensors') for run in runs)
	for name, weight in old.items():
		torch.testing.assert_close(new[name], weight)
	timing = {'eta_s', 'tokens_per_s'}
	again = _rows(runs[1] / 'metrics.jsonl')
	assert [{k: v for k, v in row.items() if k not in timing} for row in again] == [
		{k: v for k, v in row.items() if k not in timing} for row in metrics
	]


@pytest.mark.parametrize(
	('objective', 'head', 'keys', 'extra'),
	[
		('spin', {'same'}, {'problem', 'ids', 'text', 'ref', 'round'}, {'past_rounds': 1}),
		(
			'self_reward',
			{'skipped', 'score', 'made'},
			{'problem', 'ids', 'text', 'ref', 'round', 'chosen', 'scores'},
			{'new_questions': 3, 'judge_gap': 0.5},
		),
	],
)
def test_spin_pairs_people_with_its_own_answers_and_resumes(
	lm: Lm,
	objective: Literal['spin', 'self_reward'],
	head: set[str],
	keys: set[str],
	extra: dict,
) -> None:
	"""바퀴마다 쌍과 기준 확률을 rounds/ 에 남겨 DPO 하고, 이어도 같아요 (spin · self_reward)."""
	from safetensors.torch import load_file

	from heimdall.lm.config import SftConfig
	from heimdall.lm.spin import SelfRewardRun, SpinRun

	# 작은 시험 모델은 점수를 못 써서, 심사는 그대로 돌리고 점수만 답 토큰으로 정해요
	judge = SelfRewardRun._scores

	def scores(run: SelfRewardRun, questions: list[str], groups: list, images: list) -> list:
		judge(run, questions, groups, images)
		return [[float(sum(answer) % 5) for answer in group] for group in groups]

	lm.monkeypatch.setattr(SelfRewardRun, '_scores', scores)
	lm.monkeypatch.setattr('heimdall.lm.spin._stop_ids', lambda model, tokenizer: range(10**6))
	spin = {
		'objective': objective,
		'group': 3,
		'train': 'chats/train.jsonl',
		'eval': 'chats/eval.jsonl',
		'rounds': 2,
		'round_steps': 3,
		'round_problems': 6,
		'answer_tokens': 12,
		'batch_size': 2,
		'grad_accum': 1,
		'learning_rate': 5e-3,
		'warmup_steps': 1,
		'save_every': 1,
		'log_every': 1,
		**extra,
	}
	whole = lm.config('whole', **spin)
	lm('sft', str(whole))
	cut = lm.config('cut', **spin)
	real = SpinRun.step

	def step(run: SpinRun, number: int) -> tuple[torch.Tensor, torch.Tensor]:
		if number == 4:
			raise RuntimeError('꺼짐')
		return real(run, number)

	with lm.monkeypatch.context() as patch:
		patch.setattr(SpinRun, 'step', step)
		with pytest.raises(SystemExit):
			lm('sft', str(cut))
	lm('sft', str(cut), '--resume')
	runs = [path.parent / 'runs' / 'seed-1' for path in (whole, cut)]
	assert json.loads((runs[0] / 'env.json').read_text(encoding='utf-8'))['steps'] == 6
	first = _rows(runs[0] / 'rounds' / 'round-1.jsonl')
	# self_reward 가 새로 만든 질문 줄은 질문 토큰 · 글을 같이 적어요
	assert first[0].keys() == head and keys <= first[1].keys() <= keys | {'prompt', 'question'}
	assert len(first) - 1 <= 6 + extra.get('new_questions', 0) and len(first[1]['ref']) == 2
	second = [row['round'] for row in _rows(runs[0] / 'rounds' / 'round-2.jsonl')[1:]]
	# past_rounds 1 이면 지난 바퀴 쌍도 같이 배워요 (spin 논문)
	assert (0 in second) == (objective == 'spin') and 1 in second
	metrics = _rows(runs[0] / 'metrics.jsonl')
	assert [row['round'] for row in metrics] == [1, 1, 1, 2, 2, 2]
	assert all('accuracy' in row and 'margin' in row for row in metrics)
	assert _rows(runs[0] / 'samples.jsonl')[0]['val_loss'] is not None
	old, new = (load_file(run / 'final' / 'adapter_model.safetensors') for run in runs)
	for name, weight in old.items():
		torch.testing.assert_close(new[name], weight)
	timing = {'eta_s', 'tokens_per_s'}
	again = _rows(runs[1] / 'metrics.jsonl')
	assert [{k: v for k, v in row.items() if k not in timing} for row in again] == [
		{k: v for k, v in row.items() if k not in timing} for row in metrics
	]
	with pytest.raises(ValueError, match='LoRA'):
		SftConfig(train='x', objective='spin', method='full')
	assert SftConfig(train='x', objective=objective, vision=True).vision
	with pytest.raises(ValueError, match='글 대화'):
		SftConfig(train='x', objective='self_reward', vision=True, new_questions=8)
	assert SftConfig(train='x', objective=objective, vllm=True).vllm


def test_judge_score_is_expected_digit() -> None:
	"""심사 점수는 1 ~ 5 확률의 기댓값이고, 다섯 다 없으면(vLLM 상위 20 밖) 3 이에요."""
	from heimdall.lm.spin import expected

	inf = float('-inf')
	assert expected(torch.tensor([inf, inf, inf, 0.0, inf])) == 4.0
	assert expected(torch.tensor([0.0] * 5)) == pytest.approx(3.0)
	assert expected(torch.tensor([inf] * 5)) == 3.0


def test_answer_writing_chunks_fit_a_token_budget() -> None:
	"""묶음마다 줄 수 × (가장 긴 질문 + 답 길이) 가 WRITE_TOKENS 를 안 넘고, 순서는 그대로예요."""
	from types import SimpleNamespace

	from heimdall.lm.grpo import WRITE_TOKENS, GrpoRun

	run = SimpleNamespace(config=SimpleNamespace(answer_tokens=100), vision=None)
	long = [[i] * 924 for i in range(14)]
	chunks = GrpoRun._chunks(run, long, 2)  # pyright: ignore[reportArgumentType]
	assert [len(chunk) for chunk in chunks] == [6, 6, 2]
	assert [prompt for chunk in chunks for prompt in chunk] == long
	huge = [[1] * (WRITE_TOKENS * 2), [2] * 10]
	assert [len(chunk) for chunk in GrpoRun._chunks(run, huge, 1)] == [1, 1]  # pyright: ignore[reportArgumentType]
	pictures = SimpleNamespace(config=run.config, vision=object())
	assert len(GrpoRun._chunks(pictures, [[1], [2]], 1)) == 2  # pyright: ignore[reportArgumentType]


def test_grpo_problems_need_a_question_and_an_answer(tmp_path: Path) -> None:
	"""질문이나 정답이 없으면 몇 번째 줄인지 알려줘요. GRPO 는 전체 파인튜닝을 막아요."""
	from heimdall.lm.config import SftConfig
	from heimdall.lm.reward import read_problems

	path = tmp_path / 'problems.jsonl'
	path.write_text(json.dumps(_problem(1)) + '\n' + '{"question": "q"}\n', encoding='utf-8')
	with pytest.raises(ValueError, match='2번째 줄'):
		read_problems(path)
	with pytest.raises(ValueError, match='LoRA'):
		SftConfig(train='x', objective='grpo', method='full')
	with pytest.raises(ValueError, match='LoRA'):
		SftConfig(train='x', objective='rest', method='full')
	assert SftConfig(train='x', objective='rest', vllm=True).vllm
	with pytest.raises(ValueError, match='eval_problems'):
		SftConfig(train='x', objective='grpo', eval_problems=0)


def test_qlora_needs_an_nvidia_gpu(lm: Lm) -> None:
	"""bitsandbytes 4bit 는 CUDA 전용이라 학습 전에 알려줘요."""
	with pytest.raises(SystemExit):
		lm('sft', str(lm.config('exp', method='qlora')))
	assert 'NVIDIA GPU' in lm.capsys.readouterr().out


def test_eval_compares_base_and_adapter(lm: Lm) -> None:
	"""베이스와 어댑터를 같은 평가 대화로 채점하면, 다듬은 쪽 perplexity 가 낮아요."""
	config = lm.config('exp')
	lm('sft', str(config))
	adapter = 'exp/runs/seed-1/final'
	before = lm('eval', str(lm.base), 'chats/eval.jsonl', '--answers', '2')
	after = lm('eval', adapter, 'chats/eval.jsonl', '--answers', '2', '--out', 'exp/eval.json')
	assert before['examples'] == after['examples'] == 4
	assert after['perplexity'] < before['perplexity'] / 2
	# bits per byte = 답 손실 합(nat) / ln 2 / 답 글 바이트 수
	total = after['loss'] * after['tokens'] / math.log(2)
	assert after['bits_per_byte'] == pytest.approx(total / after['bytes'], abs=1e-3)
	assert 0 < after['bits_per_byte'] < before['bits_per_byte']
	assert [row['question'] for row in after['answers']] == ['배 색은?', '감 색은?']
	saved = json.loads((lm.root / 'exp' / 'eval.json').read_text(encoding='utf-8'))
	assert saved['perplexity'] == after['perplexity']


def test_export_adapter_and_merged(lm: Lm) -> None:
	"""어댑터만 · 병합 모델로 내보내고, 병합 모델은 어댑터를 붙인 것과 같은 답을 내요."""
	from heimdall.lm.evaluate import load_chat_model

	lm('sft', str(lm.config('exp')))
	adapter = lm('export', 'exp/runs/seed-1/final', 'out/adapter', '--format', 'adapter')
	assert not (Path(adapter['done']) / 'trainer.pt').exists()
	merged = lm('export', 'exp/runs/seed-1/final', 'out/merged', '--format', 'merged')
	assert merged['bytes'] > adapter['bytes']
	tuned, tokenizer = load_chat_model(str(lm.root / 'exp' / 'runs' / 'seed-1' / 'final'))
	plain = AutoModelForCausalLM.from_pretrained(merged['done'])
	ids = tokenizer('<|im_start|>user\n사과 색은?<|im_end|>\n', return_tensors='pt')['input_ids']
	with torch.no_grad():
		torch.testing.assert_close(plain(ids).logits, tuned(ids).logits, atol=1e-4, rtol=1e-4)
	with pytest.raises(SystemExit):
		lm('export', 'exp/runs/seed-1/final', 'out/merged', '--format', 'merged')


def test_gguf_without_llama_cpp_says_how_to_get_it(lm: Lm) -> None:
	"""llama.cpp 가 없으면 받는 명령을 알려주고, 만들다 만 폴더를 남기지 않아요."""
	lm('sft', str(lm.config('exp')))
	lm.monkeypatch.setenv('HEIMDALL_LLAMA_CPP', str(lm.root / 'none'))
	with pytest.raises(SystemExit):
		lm('export', 'exp/runs/seed-1/final', 'out/gguf')
	assert 'git clone' in lm.capsys.readouterr().out
	assert not (lm.root / 'out' / 'gguf').exists()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU 가 없어요')
def test_qlora_on_gpu(lm: Lm) -> None:
	"""GPU 에서 4bit 베이스 + 8bit AdamW 로 끝까지 돌고 손실이 내려가요."""
	lm.monkeypatch.setattr('heimdall.lm.sft.accelerator', lambda: 'cuda')
	config = lm.config('exp', method='qlora', optimizer='adamw_8bit')
	lm('sft', str(config))
	run = config.parent / 'runs' / 'seed-1'
	assert json.loads((run / 'env.json').read_text(encoding='utf-8'))['device'] == 'cuda'
	metrics = _rows(run / 'metrics.jsonl')
	assert metrics[-1]['loss'] < metrics[0]['loss'] - 0.5


def _chat_lines(lm: Lm, model: str, **request: object) -> list[dict]:
	"""heimdall-lm chat 에 대화를 표준 입력으로 주고, 낸 줄을 모두 읽어요."""
	from heimdall.lm.cli import main

	body = {'messages': [{'role': 'user', 'content': '사과 색은?'}], **request}
	lm.monkeypatch.setattr('sys.stdin', io.StringIO(json.dumps(body, ensure_ascii=False)))
	lm.monkeypatch.setattr('sys.argv', ['heimdall-lm', 'chat', model, '--device', 'cpu'])
	main()
	return [json.loads(line) for line in lm.capsys.readouterr().out.splitlines()]


def test_chat_streams_pieces_with_probabilities(lm: Lm) -> None:
	"""어댑터로 답을 조각마다 확률 · 후보와 같이 내고, 조각을 이으면 마지막 요약의 글이에요."""
	lm('sft', str(lm.config('exp')))
	lines = _chat_lines(lm, 'exp/runs/seed-1/final', temperature=0, max_tokens=12)
	*pieces, summary = lines
	assert pieces and ''.join(piece['token'] for piece in pieces) == summary['text']
	assert summary['tokens'] >= len(pieces) and summary['device'] == 'cpu'
	for piece in pieces:
		probs = [p for _, p in piece['top']]
		assert len(probs) == 5 and probs == sorted(probs, reverse=True)
		# greedy 라 고른 토큰이 늘 1등 후보예요
		assert 0 < piece['p'] <= probs[0] + 1e-4
	again = _chat_lines(lm, 'exp/runs/seed-1/final', temperature=0, max_tokens=12)
	assert again[-1]['text'] == summary['text']
	assert summary['text'].endswith('이에요.')
	with pytest.raises(SystemExit):
		_chat_lines(
			lm,
			'exp/runs/seed-1/final',
			messages=[{'role': 'user', 'content': '?', 'image': 'aGk='}],
		)
	assert '이미지를 못 봐요' in lm.capsys.readouterr().out

	# chat-serve 는 한 번 불러 두고 줄마다 답해요. 틀린 요청은 그 줄만 오류예요
	from heimdall.lm.cli import main

	ask = {
		'messages': [{'role': 'user', 'content': '사과 색은?'}],
		'temperature': 0,
		'max_tokens': 12,
	}
	bad = {'messages': [{'role': 'user', 'content': '?', 'image': 'aGk='}]}
	stdin = '\n'.join(json.dumps(item, ensure_ascii=False) for item in (ask, bad, ask)) + '\n'
	lm.monkeypatch.setattr('sys.stdin', io.StringIO(stdin))
	model = 'exp/runs/seed-1/final'
	lm.monkeypatch.setattr('sys.argv', ['heimdall-lm', 'chat-serve', model, '--device', 'cpu'])
	main()
	out = [json.loads(line) for line in lm.capsys.readouterr().out.splitlines()]
	ends = [line for line in out if 'token' not in line]
	assert ends[0] == {'ready': True} and ends[-1] == {'done': 3}
	assert [end.get('text') for end in ends[1:4]] == [summary['text'], None, summary['text']]
	assert '이미지를 못 봐요' in ends[2]['error'] and ends[3]['load_s'] == 0


def test_pick_follows_the_sampling_settings() -> None:
	"""temperature 0 은 1등, 작은 top_p 는 1등만 남기고, 반복 억제는 이미 쓴 토큰을 낮춰요."""
	from heimdall.lm.chat import pick
	from heimdall.lm.config import ChatRequest

	logits = torch.tensor([1.0, 3.0, 2.9, -1.0, 0.0, 0.5])
	dice = torch.Generator().manual_seed(0)
	base = {'messages': [{'role': 'user', 'content': '?'}], 'repetition_penalty': 1}
	greedy = ChatRequest.model_validate({**base, 'temperature': 0})
	assert pick(logits, greedy, [], dice)[0] == 1
	narrow = ChatRequest.model_validate({**base, 'temperature': 1, 'top_p': 0.01})
	assert {pick(logits, narrow, [], dice)[0] for _ in range(20)} == {1}
	penalty = ChatRequest.model_validate({**base, 'temperature': 0, 'repetition_penalty': 2})
	token, p, top = pick(logits, penalty, [1], dice)
	assert token == 2 and [i for i, _ in top][:2] == [2, 1]
	assert 0 < p <= 1


def test_formats_become_training_chats(tmp_path: Path) -> None:
	"""Alpaca · ShareGPT · ChatML 을 알아보고 대화로 바꿔요. 답이 없는 줄은 빼요."""
	from heimdall.lm.formats import convert, detect, read_records, split

	alpaca = {'instruction': '번역해줘', 'input': 'hello', 'output': '안녕'}
	sharegpt = {
		'conversations': [{'from': 'human', 'value': '안녕?'}, {'from': 'gpt', 'value': '네'}]
	}
	assert [detect(r) for r in (alpaca, sharegpt, _chat(1), {'x': 1})] == [
		'alpaca',
		'sharegpt',
		'chatml',
		None,
	]
	chats, skipped = convert([alpaca, {'instruction': 'a', 'output': ''}], 'alpaca')
	assert chats == [
		[{'role': 'user', 'content': '번역해줘\n\nhello'}, {'role': 'assistant', 'content': '안녕'}]
	]
	assert skipped == 1
	assert convert([sharegpt], 'sharegpt')[0][0][0] == {'role': 'user', 'content': '안녕?'}
	path = tmp_path / 'a.json'
	path.write_text(json.dumps([alpaca, alpaca], ensure_ascii=False), encoding='utf-8')
	assert len(read_records(path)) == 2
	train, held = split([[{'n': str(i)}] for i in range(20)], 0.1)
	assert (len(train), len(held)) == (18, 2)
	assert split([[{'n': str(i)}] for i in range(20)], 0.1)[1] == held


def test_check_measures_tokens_with_the_base_template(lm: Lm) -> None:
	"""형식 · 개수 · 토큰 길이 · 잘리는 대화와 대화 틀을 입힌 글을 알려줘요."""
	result = lm('check', 'chats/train.jsonl', '--base', str(lm.base), '--context', '12')
	assert (result['format'], result['count'], result['skipped']) == ('chatml', 40, 0)
	assert len(result['lengths']) == 40 and result['truncated'] > 0
	assert result['template'].startswith('<|im_start|>user\n')


def test_columns_and_csv_become_training_chats(lm: Lm) -> None:
	"""이름이 다른 열은 질문 · 답 열을 골라서 바꾸고, 모르는 형식이면 열 이름을 알려줘요."""
	(lm.root / 'faq.csv').write_text(
		'질문,답변,분류\n요금은?,월 만 원이에요,요금\n해지는?,,해지\n', encoding='utf-8'
	)
	unknown = lm('check', 'faq.csv', '--base', str(lm.base))
	assert (unknown['format'], unknown['keys']) == (None, ['질문', '답변', '분류'])
	columns = json.dumps({'question': '질문', 'answer': '답변'}, ensure_ascii=False)
	mapped = lm(
		'check', 'faq.csv', '--base', str(lm.base), '--format', 'columns', '--columns', columns
	)
	assert (mapped['count'], mapped['skipped']) == (1, 1)
	assert mapped['example'][1] == {'role': 'assistant', 'content': '월 만 원이에요'}
	with pytest.raises(SystemExit):
		lm('check', 'faq.csv', '--base', str(lm.base), '--format', 'columns')


def _packed_chats_do_not_see_each_other(lm: Lm) -> None:
	"""이어 붙인 둘째 대화의 logits 가 혼자 넣었을 때와 같아요 (첫째 대화를 못 봐요)."""
	from heimdall.lm.sft import Example, collate, pack

	model = Qwen3ForCausalLM.from_pretrained(lm.base).eval()
	first, second = Example([5, 6, 7, 8], [-100] * 4), Example([9, 10, 11], [-100] * 3)
	packed = collate(pack([first, second], 16), 0, 'cpu')
	assert 'attention_mask' not in packed
	assert packed['position_ids'].tolist() == [[0, 1, 2, 3, 0, 1, 2]]
	alone = collate([second], 0, 'cpu')
	with torch.no_grad():
		joined = model(**packed, use_cache=False).logits
		single = model(**alone, use_cache=False).logits
	assert torch.allclose(joined[0, 4:], single[0], atol=1e-5)


def test_full_finetune_with_packing_learns_and_exports(lm: Lm) -> None:
	"""어댑터 없이 모든 가중치를 고치고, 짧은 대화를 이어 붙여 스텝이 줄고, 병합 모델로 내보내요."""
	from heimdall.lm.sft import Example, pack

	assert pack([Example([1, 2], [1, 2]), Example([3], [3]), Example([4, 5, 6], [4, 5, 6])], 3) == [
		Example([1, 2, 3], [1, 2, 3], [0, 1, 0]),
		Example([4, 5, 6], [4, 5, 6]),
	]
	_packed_chats_do_not_see_each_other(lm)
	config = lm.config('full', method='full', packing=True, learning_rate=1e-3, context=64)
	lm('sft', str(config))
	run = config.parent / 'runs' / 'seed-1'
	env = json.loads((run / 'env.json').read_text(encoding='utf-8'))
	assert env['trainable'] == env['parameters']
	assert env['train_examples'] < 40
	metrics = _rows(run / 'metrics.jsonl')
	assert metrics[-1]['loss'] < metrics[0]['loss']
	assert (run / 'final' / 'base.txt').read_text(encoding='utf-8') == str(lm.base)
	with pytest.raises(SystemExit):
		lm('export', 'full/runs/seed-1/final', 'out/adapter', '--format', 'adapter')
	merged = lm('export', 'full/runs/seed-1/final', 'out/merged', '--format', 'merged')
	assert (Path(merged['done']) / 'config.json').exists()


def _pdf(text: str) -> bytes:
	"""글 한 줄이 든 가장 작은 PDF 예요 (Helvetica, 영어만)."""
	stream = f'BT /F1 12 Tf 10 50 Td ({text}) Tj ET'
	objects = [
		'<< /Type /Catalog /Pages 2 0 R >>',
		'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
		'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Contents 4 0 R'
		' /Resources << /Font << /F1 5 0 R >> >> >>',
		f'<< /Length {len(stream)} >>\nstream\n{stream}\nendstream',
		'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
	]
	out, offsets = '%PDF-1.4\n', []
	for number, body in enumerate(objects, 1):
		offsets.append(len(out))
		out += f'{number} 0 obj\n{body}\nendobj\n'
	xref = len(out)
	out += f'xref\n0 {len(objects) + 1}\n0000000000 65535 f \n'
	out += ''.join(f'{offset:010d} 00000 n \n' for offset in offsets)
	out += f'trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'
	return out.encode('latin-1')


def test_pieces_show_how_each_tokenizer_splits_text(lm: Lm) -> None:
	"""tokenizer.json 파일과 모델 폴더(transformers) 둘 다 같은 글을 같은 조각으로 쪼개요."""
	from heimdall.lm.corpus import pieces

	text = '요금은 얼마예요?'
	own = pieces(str(lm.base / 'tokenizer.json'), text)
	auto = pieces(str(lm.base), text)
	# 시험용 토크나이저는 바이트 디코더가 없어 조각이 바이트 글자예요 (실제는 글자로 보여요)
	assert own['count'] == len(own['pieces']) > 1
	assert (auto['pieces'], auto['count']) == (own['pieces'], own['count'])
	assert own['vocab'] > 0


def test_recipe_reads_pdf_and_docx(tmp_path: Path) -> None:
	"""PDF 는 쪽마다, DOCX 는 본문 문단마다 문단 하나로 읽어요."""
	import zipfile

	from heimdall.lm.recipe import WORD, read_doc

	(tmp_path / 'a.pdf').write_bytes(_pdf('Fees are 10 dollars'))
	assert 'Fees are 10 dollars' in read_doc(tmp_path / 'a.pdf')
	namespace = WORD.strip('{}')
	body = ''.join(
		f'<w:p><w:r><w:t>{text}</w:t></w:r></w:p>' for text in ('요금은 만 원', '해지는 앱에서')
	)
	xml = f'<w:document xmlns:w="{namespace}"><w:body>{body}</w:body></w:document>'
	with zipfile.ZipFile(tmp_path / 'a.docx', 'w') as package:
		package.writestr('word/document.xml', xml)
	assert read_doc(tmp_path / 'a.docx') == '요금은 만 원\n\n해지는 앱에서'


def test_recipe_splits_documents_and_drafts_questions(lm: Lm) -> None:
	"""문서를 문단째 나누고, 조각마다 질문 · 답 · 확률을 초안으로 써요."""
	from heimdall.lm.recipe import chunks, questions

	assert chunks('가' * 5 + '\n\n' + '나' * 3 + '\n\n' + '다' * 12, 10) == [
		'가' * 5 + '\n\n' + '나' * 3,
		'다' * 10,
		'다' * 2,
	]
	listed = '\n'.join(
		[
			'1. 요금은 얼마예요?',
			'- 해지는 어떻게 해요?',
			'짧음?',
			'설치비는 만 원이에요.',
			'1. 요금은 얼마예요?',
		]
	)
	assert questions(listed, 3) == [
		'요금은 얼마예요?',
		'해지는 어떻게 해요?',
	]
	(lm.root / 'docs').mkdir()
	(lm.root / 'docs' / 'a.md').write_text('사과는 빨개요.\n\n배는 노래요.', encoding='utf-8')
	(lm.root / 'docs' / 'b.csv').write_text('이름,색\n감,주황\n', encoding='utf-8')
	lm.monkeypatch.setattr(
		'heimdall.lm.recipe.questions', lambda text, count: ['무슨 색이에요?'][:count]
	)
	result = lm(
		'recipe',
		'docs/a.md',
		'docs/b.csv',
		'--out',
		'r/drafts.jsonl',
		'--model',
		str(lm.base),
		'--chunk',
		'12',
		'--per-chunk',
		'1',
	)
	assert (result['chunks'], result['drafts']) == (3, 3)
	rows = _rows(lm.root / 'r' / 'drafts.jsonl')
	assert [(row['source'], row['chunk_no']) for row in rows] == [
		('a.md', 1),
		('a.md', 2),
		('b.csv', 3),
	]
	assert rows[2]['chunk'] == '이름: 감\n색: 주황'
	assert all(0 <= row['prob'] <= 1 and row['question'] == '무슨 색이에요?' for row in rows)


def test_pairs_answer_each_question_with_both_models(lm: Lm) -> None:
	"""질문마다 모델 둘이 각각 답한 후보를 써요. 질문은 첫 질문까지(시스템 포함), 중복은 하나."""
	from heimdall.lm.recipe import questions_of

	system = {'role': 'system', 'content': '짧게'}
	ask = {'role': 'user', 'content': '사과 색은?'}
	chats = [
		[
			system,
			ask,
			{'role': 'assistant', 'content': '빨강'},
			{'role': 'user', 'content': '배는?'},
		],
		[ask, {'role': 'assistant', 'content': '빨개요'}],
		[{'role': 'assistant', 'content': '질문 없음'}],
	]
	assert questions_of(chats, 5) == [[system, ask]]
	shutil.copytree(lm.base, lm.root / 'other')
	made = lm(
		'pairs',
		'chats/train.jsonl',
		'--models',
		str(lm.base),
		'other',
		'--out',
		'p/c.jsonl',
		'--limit',
		'3',
		'--tokens',
		'4',
	)
	assert made['questions'] == 3 and made['models'] == [str(lm.base), 'other']
	rows = _rows(lm.root / 'p' / 'c.jsonl')
	assert [len(row['answers']) for row in rows] == [2, 2, 2]
	assert rows[0]['answers'][1]['model'] == str(lm.root / 'other')
	assert rows[0]['prompt'][-1]['role'] == 'user'
	with pytest.raises(SystemExit):
		lm('pairs', 'chats/train.jsonl', '--models', 'other', 'other', '--out', 'p/d.jsonl')


def test_fetch_picks_split_files() -> None:
	"""데이터셋 저장소에서 split · 설정 이름이 경로에 든 데이터 파일만 골라요."""
	from heimdall.lm.fetch import pick_files

	files = [
		'README.md',
		'data/train-00001-of-00002.parquet',
		'data/train-00000-of-00002.parquet',
		'data/test-00000-of-00001.parquet',
		'ko/train.jsonl',
		'.gitattributes',
	]
	assert pick_files(files, 'train', None) == [
		'data/train-00000-of-00002.parquet',
		'data/train-00001-of-00002.parquet',
		'ko/train.jsonl',
	]
	assert pick_files(files, 'train', 'ko') == ['ko/train.jsonl']


def test_image_columns_become_vision_chats(lm: Lm) -> None:
	"""받은 이미지는 파일로 풀리고, 이미지 열을 고르면 첫 질문에 이미지 자리가 붙어요."""
	from PIL import Image

	from heimdall.lm.config import SftConfig
	from heimdall.lm.fetch import save_images
	from heimdall.lm.formats import convert, write_chats
	from heimdall.lm.vlm import Picture, Vision, read_pictures

	rows = [{'q': '무엇이 보여요?', 'a': '고양이', 'img': {'bytes': b'jpg', 'path': 'x.jpg'}}]
	listed = [{'q': '?', 'a': '!', 'img': [{'bytes': b'1', 'path': None}, {'bytes': b'2'}]}]
	assert save_images(rows, lm.root / 'up' / 'v-images') == 1
	assert save_images(listed, lm.root / 'up' / 'l-images') == 2
	assert rows[0]['img'] == 'up/v-images/000000-img.jpg'
	assert listed[0]['img'] == ['up/l-images/000000-img-0.png', 'up/l-images/000000-img-1.png']
	assert (lm.root / rows[0]['img']).read_bytes() == b'jpg'
	# 이미지 목록 열은 장마다 이미지 자리를 넣어요 (대화 하나에 여러 장)
	many, _ = convert(listed, 'columns', {'question': 'q', 'answer': 'a', 'image': 'img'})
	assert many[0][0]['image'] == listed[0]['img']
	write_chats(lm.root / 'many.jsonl', many)
	both = read_pictures(lm.root / 'many.jsonl')[0]
	assert both.images == [lm.root / path for path in listed[0]['img']]
	assert [part['type'] for part in both.messages[0]['content']] == ['image', 'image', 'text']
	chats, _ = convert(rows, 'columns', {'question': 'q', 'answer': 'a', 'image': 'img'})
	write_chats(lm.root / 'v.jsonl', chats)
	picture = read_pictures(lm.root / 'v.jsonl')[0]
	assert picture.images == [lm.root / 'up/v-images/000000-img.jpg']
	assert picture.messages[0]['content'] == [
		{'type': 'image'},
		{'type': 'text', 'text': '무엇이 보여요?'},
	]
	write_chats(lm.root / 'plain.jsonl', [[chats[0][0] | {'image': ''}, chats[0][1]]])
	with pytest.raises(ValueError, match='image'):
		read_pictures(lm.root / 'plain.jsonl')
	with pytest.raises(ValueError, match='Qwen VL'):
		Vision(str(lm.base), PreTrainedTokenizerFast.from_pretrained(lm.base))
	# 여러 번 주고받는 대화는 답마다 정답 자리를 남겨요 (이미지 자리 계산은 빼고 대화 틀만)
	vision = Vision.__new__(Vision)
	vision.tokenizer = PreTrainedTokenizerFast.from_pretrained(lm.base)
	none = torch.zeros((0, 3), dtype=torch.long)
	vision.pixels = lambda files: {'image_grid_thw': none}  # pyright: ignore[reportAttributeAccessIssue]
	talk = [chats[0][0], {'role': 'assistant', 'content': '하나'}, *chats[0]]
	two = vision.encode(Picture(talk, []), 512)
	assert two is not None
	marked = [i for i, label in enumerate(two.labels) if label != IGNORE]
	answers = [vision.ids(vision.text(talk[: n + 1], none, prompt=False)) for n in (1, 3)]
	heads = [len(vision.ids(vision.text(talk[:n], none, prompt=True))) for n in (1, 3)]
	assert marked == [*range(heads[0], len(answers[0])), *range(heads[1], len(answers[1]))]
	assert SftConfig(train='v.jsonl', vision=True, image_pixels=896 * 896).image_pixels > 448**2
	from heimdall.lm.chat import _pixels

	run = lm.root / 'exp-v' / 'runs' / 'seed-1' / 'final'
	run.mkdir(parents=True)
	(lm.root / 'exp-v' / 'config.yaml').write_text('image_pixels: 802816\n', encoding='utf-8')
	assert (_pixels(str(run)), _pixels('Qwen/Qwen3-VL-2B-Instruct')) == (896 * 896, 448 * 448)
	Image.new('RGB', (64, 32), 'red').save(lm.root / 'up/v-images/000000-img.jpg')
	gone = [chats[0][0] | {'image': 'gone.jpg'}, chats[0][1]]
	write_chats(lm.root / 'v2.jsonl', [chats[0], gone])
	seen = lm('check', 'v2.jsonl', '--base', str(lm.base))
	# 이미지를 못 보는 베이스라 토큰 수는 없고, 수 · 없는 파일 · 미리보기는 알려줘요
	assert (seen['images'], seen['missing'], seen['image_tokens']) == (2, 1, None)
	assert seen['preview'].startswith('data:image/jpeg;base64,')
	with pytest.raises(ValueError, match='vision'):
		SftConfig(train='v.jsonl', vision=True, method='full')
	# 이미지 선호 쌍 · 이미지 문제도 다듬지만, vLLM 답 쓰기는 글만 보는 GRPO 에서만 돼요
	assert SftConfig(train='v.jsonl', vision=True, objective='dpo').vision
	assert SftConfig(train='v.jsonl', vision=True, objective='grpo').vision
	with pytest.raises(ValueError, match='vLLM'):
		SftConfig(train='v.jsonl', vllm=True)
	with pytest.raises(ValueError, match='vLLM'):
		SftConfig(train='v.jsonl', vllm=True, objective='grpo', vision=True)


def test_each_image_slot_grows_by_its_own_grid() -> None:
	"""이미지가 붙은 말마다 자리가 생기고, 자리마다 그 이미지 조각 수만큼 늘어요. 많으면 막아요."""
	import torch
	from pydantic import ValidationError

	from heimdall.lm.config import MAX_IMAGES, ChatRequest
	from heimdall.lm.vlm import IMAGE_PAD, Vision, pictured, question_text

	chat = [
		{'role': 'user', 'content': '이건?', 'image': 'a.png'},
		{'role': 'assistant', 'content': '사과'},
		{'role': 'user', 'content': '이건?', 'image': 'b.png'},
	]
	messages, images = pictured(chat, str.upper)
	assert images == ['A.PNG', 'B.PNG']
	assert messages[1] == {'role': 'assistant', 'content': '사과'}
	assert question_text(messages[2]) == '이건?' == question_text({'content': '이건?'})

	class Template:
		def apply_chat_template(self, messages: list[dict], **_: object) -> str:
			return '|'.join(
				IMAGE_PAD if isinstance(m['content'], list) else m['content'] for m in messages
			)

	vision = Vision.__new__(Vision)
	vision.tokenizer = Template()  # pyright: ignore[reportAttributeAccessIssue]
	vision.images = type('Images', (), {'merge_size': 2})()  # pyright: ignore[reportAttributeAccessIssue]
	grids = torch.tensor([[1, 2, 4], [1, 4, 4]])
	text = vision.text(messages, grids, prompt=False)
	assert text == IMAGE_PAD * 2 + '|사과|' + IMAGE_PAD * 4
	too_many = [{'role': 'user', 'content': 'x', 'image': 'aGk='}] * (MAX_IMAGES + 1)
	with pytest.raises(ValidationError, match='4장'):
		ChatRequest.model_validate({'messages': too_many})
	with pytest.raises(ValidationError, match='user'):
		ChatRequest.model_validate(
			{'messages': [{'role': 'assistant', 'content': 'x', 'image': 'aGk='}]}
		)
