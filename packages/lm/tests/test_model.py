"""작은 GPT 의 구조 · 설정 · 학습률 테스트 (CPU)."""

import math

import pytest
import torch
from pydantic import ValidationError
from torch.nn import functional

from heimdall.lm.config import ModelConfig, PretrainConfig
from heimdall.lm.model import CHUNK, Gpt, delta_rule
from heimdall.lm.pretrain import learning_rate

PRESETS = ['gpt2', 'modern']


def _config(preset: str, **values: object) -> PretrainConfig:
	"""프리셋을 채운 설정을 만들어요."""
	return PretrainConfig.model_validate({'dataset': 'd', 'preset': preset, **values})


@pytest.mark.parametrize('preset', PRESETS)
def test_default_model_has_about_23m_parameters(preset: str) -> None:
	"""기본 크기는 두 프리셋 모두 약 23M 이라, 같은 크기끼리 비교하게 돼요."""
	with torch.device('meta'):
		model = Gpt(_config(preset).model, 32000)
	assert 21e6 < sum(weight.numel() for weight in model.parameters()) < 24e6


@pytest.mark.parametrize('preset', PRESETS)
def test_model_starts_clueless_and_never_sees_the_future(preset: str) -> None:
	"""처음 손실은 ln(어휘) 이고, 뒤 토큰을 바꿔도 앞의 예측은 그대로예요."""
	torch.manual_seed(0)
	size = {'layers': 2, 'd_model': 64, 'heads': 4, 'context': 16}
	model = Gpt(_config(preset, model=size).model, 500)
	tokens = torch.randint(0, 500, (8, 16))
	scores = model(tokens)
	loss = functional.cross_entropy(scores[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
	assert loss.item() == pytest.approx(math.log(500), abs=0.2)

	changed = tokens.clone()
	changed[:, 10:] = 0
	torch.testing.assert_close(model(changed)[:, :10], scores[:, :10])
	assert not torch.allclose(model(changed)[:, 10:], scores[:, 10:])


def test_moe_with_gated_attention_never_sees_the_future() -> None:
	"""MoE · Gated Attention 을 켜도 처음 손실은 ln(어휘) 이고, 뒤 토큰이 앞 예측을 못 바꿔요."""
	torch.manual_seed(0)
	size = {'layers': 2, 'd_model': 64, 'heads': 4, 'context': 16, 'gated_attention': True}
	moe = {'experts': 4, 'top_k': 2, 'shared': 1}
	model = Gpt(_config('modern', model={**size, 'moe': moe}).model, 500)
	tokens = torch.randint(0, 500, (8, 16))
	scores = model(tokens)
	loss = functional.cross_entropy(scores[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
	assert loss.item() == pytest.approx(math.log(500), abs=0.2)
	changed = tokens.clone()
	changed[:, 10:] = 0
	torch.testing.assert_close(model(changed)[:, :10], scores[:, :10])
	assert len(model.routes([1, 2, 3])) == 2
	with pytest.raises(ValidationError, match='top_k'):
		ModelConfig.model_validate({'moe': {'experts': 2, 'top_k': 3}})


@pytest.mark.parametrize(
	'mixer',
	[
		{'gated_attention': 'element'},
		{'mla': {}},
		{'mla': {'latent': 8}, 'rope': False},
		{'deltanet': True},
	],
)
def test_new_mixers_start_clueless_and_never_see_the_future(mixer: dict) -> None:
	"""원소별 게이트 · MLA · Gated DeltaNet 도 처음 손실이 ln(어휘), 뒤 토큰은 앞을 못 바꿔요."""
	torch.manual_seed(0)
	# 길이 80 은 DeltaNet 묶음(64) 둘에 걸쳐서, 묶음 사이로 기억을 넘기는 자리도 지나가요
	size = {'layers': 4, 'd_model': 64, 'heads': 4, 'context': 80, **mixer}
	model = Gpt(_config('modern', model=size).model, 500)
	tokens = torch.randint(0, 500, (2, 80))
	scores = model(tokens)
	loss = functional.cross_entropy(scores[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
	assert loss.item() == pytest.approx(math.log(500), abs=0.2)
	changed = tokens.clone()
	changed[:, 70:] = 0
	torch.testing.assert_close(model(changed)[:, :70], scores[:, :70])
	assert not torch.allclose(model(changed)[:, 70:], scores[:, 70:])


def test_chunked_delta_rule_matches_token_by_token() -> None:
	"""묶음 계산이 S ← α(I − β k kᵀ)S + β k vᵀ 를 토큰마다 고친 것과 같아요 (묶음 경계 포함)."""
	torch.manual_seed(0)
	length = CHUNK + 7
	query, key = (
		torch.randn(2, 3, length, 8),
		functional.normalize(torch.randn(2, 3, length, 8), dim=-1),
	)
	value = torch.randn(2, 3, length, 5)
	beta, log_alpha = torch.rand(2, 3, length), -torch.rand(2, 3, length)
	state = torch.zeros(2, 3, 8, 5)
	expected = []
	for t in range(length):
		k, b = key[:, :, t], beta[:, :, t, None, None]
		erase = torch.eye(8) - b * k.unsqueeze(-1) * k.unsqueeze(-2)
		write = b * k.unsqueeze(-1) * value[:, :, t].unsqueeze(-2)
		state = log_alpha[:, :, t, None, None].exp() * (erase @ state) + write
		expected.append((query[:, :, t].unsqueeze(-2) @ state).squeeze(-2))
	got, last = delta_rule(query, key, value, beta, log_alpha)
	torch.testing.assert_close(got, torch.stack(expected, 2), atol=1e-4, rtol=1e-4)
	torch.testing.assert_close(last, state, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
	('preset', 'mixer'),
	[
		('gpt2', {}),
		('modern', {}),
		('modern', {'gated_attention': True, 'kv_heads': 2}),
		('modern', {'mla': {'latent': 8}}),
		('modern', {'deltanet': True}),
		('modern', {'moe': {'experts': 4, 'top_k': 2}}),
	],
)
def test_cached_writing_matches_full_recompute(preset: str, mixer: dict) -> None:
	"""KV 캐시로 토큰 하나씩 이어 쓴 점수가 다시 계산한 점수와 같아요 (context 를 넘어도)."""
	from heimdall.lm.model import Writer

	torch.manual_seed(0)
	size = {'layers': 4, 'd_model': 64, 'heads': 4, 'context': 24, **mixer}
	model = Gpt(_config(preset, model=size).model, 500).eval()
	tokens = torch.randint(0, 500, (30,)).tolist()
	writer = Writer(model)
	for end in range(5, 30):
		window = torch.tensor([tokens[:end][-24:]])
		with torch.no_grad():
			expected = model(window)[0, -1]
		torch.testing.assert_close(writer.logits(tokens[:end]), expected, atol=2e-4, rtol=2e-4)
	assert writer.fed == 0  # context 를 넘으면 캐시 없이 뒤쪽만 다시 계산해요


def test_deltanet_mixes_three_linear_layers_with_one_attention() -> None:
	"""4층마다 3층이 DeltaNet, 마지막 층이 어텐션이고, 3차원 conv 필터도 옵티마이저에 들어가요."""
	from heimdall.lm.model import Attention, DeltaNet
	from heimdall.lm.pretrain import build_optimizers

	config = _config(
		'modern', optimizer='muon', model={'layers': 4, 'heads': 4, 'd_model': 64, 'deltanet': True}
	)
	model = Gpt(config.model, 100)
	kinds = [type(block.attention) for block in model.blocks]
	assert kinds == [DeltaNet, DeltaNet, DeltaNet, Attention]
	given = {
		id(w)
		for opt in build_optimizers(model, config)
		for group in opt.param_groups
		for w in group['params']
	}
	assert given == {id(weight) for weight in model.parameters()}


@pytest.mark.parametrize('preset', PRESETS)
def test_model_knows_word_order(preset: str) -> None:
	"""앞 토큰의 순서만 바꿔도 예측이 달라져요 (위치를 알아요)."""
	torch.manual_seed(0)
	size = {'layers': 2, 'd_model': 64, 'heads': 4, 'context': 16}
	model = Gpt(_config(preset, model=size).model, 500)
	first, second = model(torch.tensor([[5, 6, 7], [6, 5, 7]]))[:, -1]
	assert not torch.allclose(first, second, atol=1e-5)


def test_written_values_win_over_the_preset() -> None:
	"""config.yaml 에 적은 값이 프리셋보다 먼저이고, 나머지는 프리셋대로예요."""
	config = _config('modern', model={'rope': False}, optimizer='adamw')
	assert (config.model.rope, config.model.swiglu, config.model.kv_heads) == (False, True, 2)
	assert (config.optimizer, config.schedule) == ('adamw', 'wsd')
	# 저장한 설정을 다시 읽어도 바뀌지 않아요
	assert PretrainConfig.model_validate(config.model_dump()) == config


@pytest.mark.parametrize(
	'values',
	[{'preset': 'gpt5'}, {'lr': 1}, {'model': {'layer': 3}}, {'model': {'heads': 5}}],
)
def test_wrong_config_is_refused(values: dict[str, object]) -> None:
	"""모르는 이름이나 나누어떨어지지 않는 크기는 학습 전에 알려줘요."""
	with pytest.raises(ValidationError):
		PretrainConfig.model_validate({'dataset': 'd', **values})


def test_model_config_defaults_to_one_kv_head_per_query() -> None:
	"""kv_heads 를 안 적으면 헤드마다 따로 써요 (GPT-2 방식)."""
	block = Gpt(ModelConfig(layers=1), 100).blocks[0]
	assert block.get_submodule('attention.key').get_parameter('weight').shape == (384, 384)


def test_learning_rate_schedules() -> None:
	"""둘 다 천천히 올라가고, cosine 은 10% 까지 · wsd 는 유지하다 마지막 20% 에서 내려요."""
	shared = {'learning_rate': 1.0, 'warmup_steps': 10, 'steps': 100}
	cosine = [learning_rate(_config('gpt2', **shared), step, 100) for step in range(100)]
	wsd = [learning_rate(_config('modern', **shared), step, 100) for step in range(100)]
	assert cosine[0] == wsd[0] == pytest.approx(0.1)
	assert cosine[10] == wsd[10] == pytest.approx(1.0)
	assert cosine[55] == pytest.approx(0.55)
	assert cosine[99] == pytest.approx(0.1, abs=0.01)
	assert wsd[80] == pytest.approx(1.0)
	assert wsd[90] == pytest.approx(0.5)
	assert wsd[99] == pytest.approx(0.05)


def _turn_on(values: dict, switch: str) -> dict:
	"""카드의 switch 자리를 켜요 (웹 화면 turnOn 과 같은 규칙)."""
	path, _, value = switch.partition('=')
	*parents, key = path.split('.')
	node = values
	for parent in parents:
		node = node.setdefault(parent, {})
	node[key] = value or {'moe': {}, 'mla': {}, 'kv_heads': 2}.get(key, True)
	return values


def test_every_technique_card_loads_and_its_switch_is_a_real_setting() -> None:
	"""카드가 다 읽히고, 스위치를 켠 설정이 학습 코어 검사를 통과하고 GPT-2 와 달라져요."""
	from heimdall.lm.techniques import techniques

	cards = techniques()
	assert len({card.id for card in cards}) == len(cards) >= 10
	off = _config('gpt2', model={'heads': 4, 'd_model': 64})
	for switch in [card.switch for card in cards if card.switch]:
		values = {'dataset': 'd', 'preset': 'gpt2', 'model': {'heads': 4, 'd_model': 64}}
		if switch.startswith('model.moe.'):
			values['model']['moe'] = {'balance': 'none'}
		on = PretrainConfig.model_validate(_turn_on(values, switch))
		assert on != off, switch
		with torch.device('meta'):
			Gpt(on.model, 100)
