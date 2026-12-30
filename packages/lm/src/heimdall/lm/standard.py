"""직접 만든 GPT 를 Hugging Face 표준 모델 폴더로 바꿔요 (내보내기 · GGUF · vLLM 이 읽게).

요즘 방식(RoPE · GQA · SwiGLU · RMSNorm)은 Llama 와, QK-Norm 까지 켜면 Qwen3 와 같은 모양이에요.
GPT-2 방식(위치 임베딩 · GELU · LayerNorm)은 GPT2 예요. 가중치 이름만 바꿔 옮기고, 같은 입력에
같은 점수가 나오는지 테스트로 확인해요. 기법 스위치(Gated Attention · MLA · Gated DeltaNet · MoE)를
켠 구조는 표준 모델에 없어서 못 바꿔요.
"""

from pathlib import Path
from typing import Literal

import torch
from torch import Tensor
from transformers import (
	AutoModelForCausalLM,
	GPT2Config,
	LlamaConfig,
	PretrainedConfig,
	PreTrainedTokenizerFast,
	Qwen3Config,
)

from heimdall.lm.config import ModelConfig
from heimdall.lm.corpus import END
from heimdall.lm.model import ROPE_BASE, Gpt, load_model

Standard = Literal['qwen3', 'llama', 'gpt2']

# torch 의 RMSNorm 은 eps 를 안 주면 float32 의 가장 작은 차이를 써요. 같은 값이어야 점수가 같아요
RMS_EPS = float(torch.finfo(torch.float32).eps)


def is_gpt(folder: Path) -> bool:
	"""처음부터 학습한 GPT 의 final · 체크포인트 폴더인지예요 (config.json 에 model 이 있어요)."""
	config = folder / 'config.json'
	return config.is_file() and '"d_model"' in config.read_text(encoding='utf-8')


def standard_of(config: ModelConfig) -> Standard:
	"""구조가 어느 표준 모델과 같은지예요.

	Raises:
		ValueError: 기법 스위치를 켰거나, 요즘 방식 · GPT-2 방식이 섞였을 때.
	"""
	switches = {
		'Gated Attention': config.gated_attention,
		'MLA': config.mla,
		'Gated DeltaNet': config.deltanet,
		'MoE': config.moe,
	}
	on = [name for name, value in switches.items() if value]
	if on:
		raise ValueError(f'{" · ".join(on)} 를 켠 구조는 표준 모델에 없어서 내보낼 수 없어요')
	if config.rope and config.swiglu and config.rms_norm:
		return 'qwen3' if config.qk_norm else 'llama'
	modern = config.rope or config.swiglu or config.rms_norm or config.qk_norm
	if not modern and (config.kv_heads or config.heads) == config.heads:
		return 'gpt2'
	raise ValueError(
		'RoPE · SwiGLU · RMSNorm 을 다 켜거나 (요즘 방식) 다 꺼야 (GPT-2 방식, GQA 없이) 내보내요'
	)


def _config(model: Gpt, kind: Standard, hidden: int, end: int) -> PretrainedConfig:
	"""표준 모델 설정이에요."""
	config = model.config
	if kind == 'gpt2':
		gpt2 = GPT2Config(
			vocab_size=model.vocab_size,
			bos_token_id=end,
			eos_token_id=end,
			n_positions=config.context,
			n_embd=config.d_model,
			n_layer=config.layers,
			n_head=config.heads,
			n_inner=hidden,
			activation_function='gelu',
			resid_pdrop=0.0,
			embd_pdrop=0.0,
			attn_pdrop=0.0,
			tie_word_embeddings=True,
		)
		# llama.cpp 변환 스크립트는 예전 GPT2 설정 이름(n_ctx)으로 길이를 읽어요
		gpt2.update({'n_ctx': config.context})
		return gpt2
	modern = Qwen3Config if kind == 'qwen3' else LlamaConfig
	return modern(
		vocab_size=model.vocab_size,
		bos_token_id=end,
		eos_token_id=end,
		hidden_size=config.d_model,
		intermediate_size=hidden,
		num_hidden_layers=config.layers,
		num_attention_heads=config.heads,
		num_key_value_heads=config.kv_heads or config.heads,
		head_dim=config.d_model // config.heads,
		max_position_embeddings=config.context,
		rope_parameters={'rope_type': 'default', 'rope_theta': ROPE_BASE},
		rms_norm_eps=RMS_EPS,
		hidden_act='silu',
		attention_bias=False,
		tie_word_embeddings=True,
	)


def _modern_weights(weights: dict[str, Tensor], layers: int, qk_norm: bool) -> dict[str, Tensor]:
	"""요즘 방식 가중치를 Llama · Qwen3 이름으로 옮겨요."""
	names = {
		'attention_norm.weight': 'input_layernorm.weight',
		'attention.query.weight': 'self_attn.q_proj.weight',
		'attention.key.weight': 'self_attn.k_proj.weight',
		'attention.value.weight': 'self_attn.v_proj.weight',
		'attention.out.weight': 'self_attn.o_proj.weight',
		'feed_forward_norm.weight': 'post_attention_layernorm.weight',
		'feed_forward.gate.weight': 'mlp.gate_proj.weight',
		'feed_forward.up.weight': 'mlp.up_proj.weight',
		'feed_forward.out.weight': 'mlp.down_proj.weight',
	}
	if qk_norm:
		names |= {
			'attention.query_norm.weight': 'self_attn.q_norm.weight',
			'attention.key_norm.weight': 'self_attn.k_norm.weight',
		}
	moved = {
		'model.embed_tokens.weight': weights['tokens.weight'],
		'model.norm.weight': weights['norm.weight'],
		'lm_head.weight': weights['tokens.weight'],
	}
	for layer in range(layers):
		for ours, theirs in names.items():
			moved[f'model.layers.{layer}.{theirs}'] = weights[f'blocks.{layer}.{ours}']
	return moved


def _gpt2_weights(weights: dict[str, Tensor], layers: int) -> dict[str, Tensor]:
	"""GPT-2 방식 가중치를 GPT2 이름으로 옮겨요. Conv1D 라 행렬을 뒤집고 bias 는 0 이에요."""
	moved = {
		'transformer.wte.weight': weights['tokens.weight'],
		'transformer.wpe.weight': weights['positions.weight'],
		'transformer.ln_f.weight': weights['norm.weight'],
		'transformer.ln_f.bias': weights['norm.bias'],
		'lm_head.weight': weights['tokens.weight'],
	}
	for layer in range(layers):
		ours, theirs = f'blocks.{layer}.', f'transformer.h.{layer}.'
		query, key, value = (
			weights[f'{ours}attention.{name}.weight'] for name in ('query', 'key', 'value')
		)
		linear = {
			'attn.c_attn': torch.cat((query, key, value)),
			'attn.c_proj': weights[f'{ours}attention.out.weight'],
			'mlp.c_fc': weights[f'{ours}feed_forward.up.weight'],
			'mlp.c_proj': weights[f'{ours}feed_forward.out.weight'],
		}
		for name, weight in linear.items():
			moved[f'{theirs}{name}.weight'] = weight.T.contiguous()
			moved[f'{theirs}{name}.bias'] = torch.zeros(weight.shape[0])
		for norm, name in (('attention_norm', 'ln_1'), ('feed_forward_norm', 'ln_2')):
			moved[f'{theirs}{name}.weight'] = weights[f'{ours}{norm}.weight']
			moved[f'{theirs}{name}.bias'] = weights[f'{ours}{norm}.bias']
	return moved


def to_standard(folder: Path, out: Path) -> Path:
	"""GPT 폴더를 Hugging Face 표준 모델 폴더(가중치 · 설정 · 토크나이저)로 바꿔요.

	Args:
		folder: model.safetensors · config.json · tokenizer.json 이 있는 폴더.
		out: 만들 폴더.

	Returns:
		out.

	Raises:
		ValueError: 표준 모델로 못 바꾸는 구조일 때.
	"""
	model = load_model(folder)
	kind = standard_of(model.config)
	tokenizer = PreTrainedTokenizerFast(
		tokenizer_file=str(folder / 'tokenizer.json'), bos_token=END, eos_token=END, pad_token=END
	)
	weights = model.state_dict()
	layers = model.config.layers
	moved = (
		_gpt2_weights(weights, layers)
		if kind == 'gpt2'
		else _modern_weights(weights, layers, model.config.qk_norm)
	)
	end = tokenizer.convert_tokens_to_ids(END)
	assert isinstance(end, int)
	hidden = weights['blocks.0.feed_forward.up.weight'].shape[0]
	standard = AutoModelForCausalLM.from_config(_config(model, kind, hidden, end))
	# strict 라서 이름 · 모양이 하나라도 안 맞으면 저장하기 전에 멈춰요
	standard.load_state_dict(moved, strict=True)
	standard.save_pretrained(out)
	tokenizer.save_pretrained(out)
	return out
