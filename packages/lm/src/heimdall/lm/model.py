"""작은 GPT 를 직접 구현해요. 설정으로 GPT-2 방식과 요즘 방식을 오가요.

요즘 방식은 RoPE · GQA · SwiGLU · QK-Norm · RMSNorm 이에요. 기법 스위치로 Gated Attention(헤드마다 ·
원소마다) · MLA(키 · 값 압축) · Gated DeltaNet(선형 어텐션) · MoE(전문가 여럿 중 몇 개만 쓰는
피드포워드)도 켜요.

배우려고 만든 코드라 라이브러리 모델을 쓰지 않아요. 속도가 중요한 어텐션 계산만 PyTorch 것을 써요.
"""

import json
import math
from pathlib import Path
from typing import Final

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional

from heimdall.lm.config import MlaConfig, ModelConfig, MoeConfig

ROPE_BASE: Final = 10000.0
"""RoPE 에서 가장 느린 회전의 주기를 정하는 값."""

INIT_STD: Final = 0.02
"""가중치를 처음 채우는 정규분포의 표준편차 (GPT-2 와 같아요)."""

BIAS_RATE: Final = 1e-3
"""bias 방식 부하 분산에서 스텝마다 고르기 점수를 고치는 크기 (DeepSeek-V3 와 같아요)."""

CHUNK: Final = 64
"""Gated DeltaNet 을 한 번에 계산하는 토큰 묶음. 묶음 안은 행렬곱, 묶음끼리는 기억 행렬로 이어요."""

CONV: Final = 4
"""Gated DeltaNet 의 짧은 causal conv 길이 (바로 앞 몇 토큰을 섞어요)."""

KEEP: Final = 3.0
"""Gated DeltaNet 지우기 게이트의 처음 bias. sigmoid(3) ≈ 0.95 라 처음엔 기억을 오래 둬요."""


def _norm(config: ModelConfig) -> nn.Module:
	"""설정에 맞는 정규화 층을 만들어요."""
	return nn.RMSNorm(config.d_model) if config.rms_norm else nn.LayerNorm(config.d_model)


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
	"""벡터를 반으로 나눠 (앞, 뒤)를 한 점으로 보고 위치만큼 돌려요 (RoPE)."""
	front, back = x.chunk(2, dim=-1)
	return torch.cat((front * cos - back * sin, front * sin + back * cos), dim=-1).type_as(x)


def _gate(config: ModelConfig) -> nn.Linear | None:
	"""어텐션 출력 게이트예요: 헤드마다 값 하나(True) · 원소마다(element) · 없음."""
	if not config.gated_attention:
		return None
	width = config.d_model if config.gated_attention == 'element' else config.heads
	return nn.Linear(config.d_model, width, bias=False)


def _gated(gate: nn.Linear | None, x: Tensor, mixed: Tensor) -> Tensor:
	"""(배치, 헤드, 길이, 헤드 폭) 어텐션 출력에 입력에서 계산한 0 ~ 1 게이트를 곱해요."""
	if gate is None:
		return mixed
	# 헤드마다면 마지막 폭이 1 이라 헤드 안 원소에 같은 값이 곱해져요
	values = gate(x).sigmoid().unflatten(-1, (mixed.shape[1], -1)).transpose(1, 2)
	return mixed * values


Cache = dict
"""층 하나가 이어 쓰기 사이에 남겨 두는 값 (키 · 값 · conv 입력 · 기억). 처음엔 비어 있어요.

캐시를 쓰는 forward 는 처음에 질문 전체를, 그 뒤로는 토큰 하나씩 받아요.
"""


def _remember(cache: Cache | None, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
	"""캐시가 있으면 앞 토큰의 키 · 값 뒤에 이번 것을 붙여 남기고 붙인 것을 돌려줘요."""
	if cache is None:
		return key, value
	if 'key' in cache:
		key, value = torch.cat((cache['key'], key), 2), torch.cat((cache['value'], value), 2)
	cache['key'], cache['value'] = key, value
	return key, value


class Attention(nn.Module):
	"""앞 토큰들을 돌아보고 필요한 정보를 가져와요. 뒤 토큰은 못 봐요."""

	def __init__(self, config: ModelConfig) -> None:
		"""층을 만들어요.

		Args:
			config: 모델 설정.
		"""
		super().__init__()
		kv_heads = config.kv_heads or config.heads
		self.head_dim = config.d_model // config.heads
		self.sharing = config.heads // kv_heads
		self.query = nn.Linear(config.d_model, config.d_model, bias=False)
		self.key = nn.Linear(config.d_model, kv_heads * self.head_dim, bias=False)
		self.value = nn.Linear(config.d_model, kv_heads * self.head_dim, bias=False)
		self.out = nn.Linear(config.d_model, config.d_model, bias=False)
		self.query_norm = nn.RMSNorm(self.head_dim) if config.qk_norm else nn.Identity()
		self.key_norm = nn.RMSNorm(self.head_dim) if config.qk_norm else nn.Identity()
		self.gate = _gate(config)

	def _heads(self, x: Tensor) -> Tensor:
		"""(배치, 길이, 폭)을 (배치, 헤드, 길이, 헤드 폭)으로 나눠요."""
		return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

	def forward(
		self, x: Tensor, rope: tuple[Tensor, Tensor] | None, cache: Cache | None = None
	) -> Tensor:
		"""어텐션을 계산해요.

		Args:
			x: (배치, 길이, d_model) 벡터.
			rope: 위치마다의 (cos, sin). RoPE 를 안 쓰면 None.
			cache: 이어 쓰기 캐시 (KV 캐시). 없으면 길이 전체를 한 번에 계산해요.

		Returns:
			x 와 같은 모양의 벡터.
		"""
		query = self.query_norm(self._heads(self.query(x)))
		key = self.key_norm(self._heads(self.key(x)))
		value = self._heads(self.value(x))
		if rope:
			query, key = _rotate(query, *rope), _rotate(key, *rope)
		key, value = _remember(cache, key, value)
		key = key.repeat_interleave(self.sharing, dim=1)
		value = value.repeat_interleave(self.sharing, dim=1)
		# 캐시 뒤 토큰 하나는 앞을 다 봐도 돼요
		causal = query.shape[2] > 1
		mixed = functional.scaled_dot_product_attention(query, key, value, is_causal=causal)
		mixed = _gated(self.gate, x, mixed)
		return self.out(mixed.transpose(1, 2).flatten(2))


class LatentAttention(nn.Module):
	"""MLA: 키 · 값을 작은 잠재 벡터 하나로 줄였다가 헤드마다 펼쳐요 (DeepSeek-V2).

	캐시할 것이 토큰마다 잠재 벡터 + 위치 키 하나라 GQA 보다 작아요. RoPE 는 잠재 벡터에서 펼친
	키에 못 실어서, 모든 헤드가 나눠 쓰는 위치 키를 따로 둬요 (헤드마다 키 = 내용 몫 + 위치 몫).
	shortcut: 위치 몫이 헤드 폭과 같아요 (DeepSeek 는 절반), 같은 RoPE 표를 쓰려고요.
	"""

	def __init__(self, config: ModelConfig, mla: MlaConfig) -> None:
		"""층을 만들어요.

		Args:
			config: 모델 설정.
			mla: MLA 설정.
		"""
		super().__init__()
		d_model = config.d_model
		latent = mla.latent or d_model // 4
		self.head_dim = d_model // config.heads
		self.query = nn.Linear(d_model, 2 * d_model, bias=False)
		self.down = nn.Linear(d_model, latent, bias=False)
		self.latent_norm = nn.RMSNorm(latent)
		self.key = nn.Linear(latent, d_model, bias=False)
		self.value = nn.Linear(latent, d_model, bias=False)
		self.position_key = nn.Linear(d_model, self.head_dim, bias=False)
		self.out = nn.Linear(d_model, d_model, bias=False)
		self.gate = _gate(config)

	def _heads(self, x: Tensor) -> Tensor:
		"""(배치, 길이, 폭)을 (배치, 헤드, 길이, 헤드 폭)으로 나눠요."""
		return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

	def forward(
		self, x: Tensor, rope: tuple[Tensor, Tensor] | None, cache: Cache | None = None
	) -> Tensor:
		"""어텐션을 계산해요.

		Args:
			x: (배치, 길이, d_model) 벡터.
			rope: 위치마다의 (cos, sin). RoPE 를 안 쓰면 None (위치 키를 돌리지 않아요).
			cache: 이어 쓰기 캐시 (펼친 키 · 값). 없으면 길이 전체를 한 번에 계산해요.

		Returns:
			x 와 같은 모양의 벡터.
		"""
		content, place = (self._heads(part) for part in self.query(x).chunk(2, dim=-1))
		latent = self.latent_norm(self.down(x))
		key = self._heads(self.key(latent))
		shared = self.position_key(x).unsqueeze(1)
		if rope:
			place, shared = _rotate(place, *rope), _rotate(shared, *rope)
		query = torch.cat((content, place), dim=-1)
		key = torch.cat((key, shared.expand_as(key)), dim=-1)
		# shortcut: 펼친 키 · 값을 캐시해요 (MLA 의 작은 잠재 캐시는 아님), 메모리가 모자라면 잠재로
		key, value = _remember(cache, key, self._heads(self.value(latent)))
		mixed = functional.scaled_dot_product_attention(
			query, key, value, is_causal=query.shape[2] > 1
		)
		mixed = _gated(self.gate, x, mixed)
		return self.out(mixed.transpose(1, 2).flatten(2))


def _chunks(x: Tensor) -> Tensor:
	"""(…, 길이[, 폭]) 을 CHUNK 배수로 채우고 (…, 묶음, CHUNK[, 폭]) 으로 나눠요 (채운 자리는 0)."""
	vector = x.ndim == 4
	pad = -x.shape[2] % CHUNK
	padded = functional.pad(x, (0, 0, 0, pad) if vector else (0, pad))
	return padded.unflatten(2, (-1, CHUNK))


def delta_rule(
	query: Tensor, key: Tensor, value: Tensor, beta: Tensor, log_alpha: Tensor
) -> tuple[Tensor, Tensor]:
	"""게이트가 있는 델타 규칙을 묶음(CHUNK)마다 행렬곱으로 계산해요 (Gated DeltaNet).

	기억 S 를 토큰마다 S ← α(I − β k kᵀ)S + β k vᵀ 로 고치고 출력은 Sᵀq 예요. 묶음 안에서는
	u = (I + A)⁻¹ β(v − γ Sᵀk) 를 삼각 행렬 풀기로 한 번에 구하고 (WY 표현), 묶음 끝 기억만
	다음 묶음에 넘겨요.
	토큰마다 고치는 것과 값이 같아요 (테스트).

	Args:
		query: (배치, 헤드, 길이, 키 폭).
		key: (배치, 헤드, 길이, 키 폭). 길이를 1 로 맞춘 것이어야 기억이 안 커져요.
		value: (배치, 헤드, 길이, 값 폭).
		beta: (배치, 헤드, 길이) 쓰기 세기 0 ~ 1.
		log_alpha: (배치, 헤드, 길이) log 지우기 게이트 (0 이하, 0 이면 안 지워요).

	Returns:
		(배치, 헤드, 길이, 값 폭) 출력과 마지막 기억 (배치, 헤드, 키 폭, 값 폭). 채운 자리는
		k · β 가 0 이고 지우기도 없어서 마지막 기억은 진짜 마지막 토큰 뒤 기억과 같아요.
	"""
	length = query.shape[2]
	q, k, v = (_chunks(part.float()) for part in (query, key, value))
	b, g = _chunks(beta.float()), _chunks(log_alpha.float()).cumsum(-1)
	lower = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).tril()
	# γ_t / γ_s (s ≤ t). 위쪽은 exp 전에 지워서 넘치지 않게 해요
	decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).masked_fill(~lower, -math.inf).exp()
	unit = torch.eye(CHUNK, device=q.device) + b.unsqueeze(-1) * (k @ k.mT) * decay.tril(-1)
	solved = torch.linalg.solve_triangular(
		unit, torch.cat((b.unsqueeze(-1) * v, (b * g.exp()).unsqueeze(-1) * k), -1), upper=False
	)
	written, pulled = solved.split([v.shape[-1], k.shape[-1]], dim=-1)
	scores = (q @ k.mT) * decay
	state = q.new_zeros(*q.shape[:2], k.shape[-1], v.shape[-1])
	outs = []
	for n in range(q.shape[2]):
		new = written[:, :, n] - pulled[:, :, n] @ state
		outs.append(g[:, :, n].exp().unsqueeze(-1) * (q[:, :, n] @ state) + scores[:, :, n] @ new)
		last = g[:, :, n, -1:]
		fade = (last - g[:, :, n]).exp().unsqueeze(-1)
		state = last.exp().unsqueeze(-1) * state + (k[:, :, n] * fade).mT @ new
	return torch.stack(outs, 2).flatten(2, 3)[:, :, :length].type_as(value), state


def delta_step(
	state: Tensor, query: Tensor, key: Tensor, value: Tensor, beta: Tensor, log_alpha: Tensor
) -> tuple[Tensor, Tensor]:
	"""토큰 하나만큼 기억을 고치고 출력을 내요: S ← α(I − β k kᵀ)S + β k vᵀ, 출력 Sᵀq.

	Args:
		state: (배치, 헤드, 키 폭, 값 폭) 지금 기억.
		query: (배치, 헤드, 1, 키 폭).
		key: (배치, 헤드, 1, 키 폭).
		value: (배치, 헤드, 1, 값 폭).
		beta: (배치, 헤드, 1).
		log_alpha: (배치, 헤드, 1).

	Returns:
		((배치, 헤드, 1, 값 폭) 출력, 고친 기억).
	"""
	q, k, v = query.float(), key.float(), value.float()
	b = beta.float().unsqueeze(-1)
	erased = state - b * k.mT @ (k @ state)
	state = log_alpha.float().exp().unsqueeze(-1) * erased + b * k.mT @ v
	return (q @ state).type_as(value), state


class DeltaNet(nn.Module):
	"""Gated DeltaNet: 소프트맥스 어텐션 대신 고정 크기 기억 행렬을 고쳐 가는 선형 어텐션이에요.

	짧은 causal conv → q · k 정규화 → 델타 규칙(지우기 α · 쓰기 β) → 헤드마다 RMSNorm × 출력 게이트.
	위치는 conv 와 기억 순서로 알아서 RoPE 를 안 써요. 길이가 길어져도 계산이 선형이에요.
	shortcut: 묶음끼리는 파이썬 반복이라 전용 커널(Triton)보다 느려요, 긴 글로 키우면 fla 커널로.
	"""

	def __init__(self, config: ModelConfig) -> None:
		"""층을 만들어요.

		Args:
			config: 모델 설정.
		"""
		super().__init__()
		d_model = config.d_model
		self.head_dim = d_model // config.heads
		self.mix = nn.Linear(d_model, 3 * d_model, bias=False)
		self.conv = nn.Conv1d(
			3 * d_model, 3 * d_model, CONV, groups=3 * d_model, padding=CONV - 1, bias=False
		)
		self.write = nn.Linear(d_model, config.heads, bias=False)
		self.keep = nn.Linear(d_model, config.heads)
		nn.init.constant_(self.keep.bias, KEEP)
		self.norm = nn.RMSNorm(self.head_dim)
		self.gate = nn.Linear(d_model, d_model, bias=False)
		self.out = nn.Linear(d_model, d_model, bias=False)

	def _heads(self, x: Tensor) -> Tensor:
		"""(배치, 길이, 폭)을 (배치, 헤드, 길이, 헤드 폭)으로 나눠요."""
		return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

	def forward(
		self, x: Tensor, rope: tuple[Tensor, Tensor] | None, cache: Cache | None = None
	) -> Tensor:
		"""선형 어텐션을 계산해요.

		Args:
			x: (배치, 길이, d_model) 벡터.
			rope: 쓰지 않아요 (다른 층과 같은 모양으로 부르려고 받아요).
			cache: 이어 쓰기 캐시 (앞 conv 입력 · 기억). 없으면 길이 전체를 한 번에 계산해요.

		Returns:
			x 와 같은 모양의 벡터.
		"""
		del rope
		length = x.shape[1]
		window = self.mix(x).transpose(1, 2)
		if cache is not None:
			window = torch.cat((cache['conv'], window), -1) if 'conv' in cache else window
			cache['conv'] = window[..., -(CONV - 1) :]
		# 왼쪽으로 CONV - 1 칸 채워서, 창 끝 length 칸이 이번 토큰들의 causal conv 예요
		end = window.shape[-1]
		mixed = functional.silu(self.conv(window)[..., end - length : end])
		query, key, value = (self._heads(part) for part in mixed.transpose(1, 2).chunk(3, -1))
		query = functional.normalize(query, dim=-1) / math.sqrt(self.head_dim)
		key = functional.normalize(key, dim=-1)
		beta = self.write(x).sigmoid().transpose(1, 2)
		log_alpha = functional.logsigmoid(self.keep(x)).transpose(1, 2)
		# 삼각 행렬 풀기 · 기억 누적은 bf16 이면 오차가 쌓여서 float32 로 계산해요
		with torch.autocast(x.device.type, enabled=False):
			if cache is not None and 'state' in cache:
				mixed_out, cache['state'] = delta_step(
					cache['state'], query, key, value, beta, log_alpha
				)
			else:
				mixed_out, state = delta_rule(query, key, value, beta, log_alpha)
				if cache is not None:
					cache['state'] = state
			out = self.norm(mixed_out)
		out = out * functional.silu(self._heads(self.gate(x)))
		return self.out(out.transpose(1, 2).flatten(2))


def _mixer(config: ModelConfig, index: int) -> nn.Module:
	"""블록의 토큰 섞는 층이에요: Gated DeltaNet(4층 중 3층) · MLA · 보통 어텐션."""
	if config.deltanet and index % 4 != 3:
		return DeltaNet(config)
	return LatentAttention(config, config.mla) if config.mla else Attention(config)


class FeedForward(nn.Module):
	"""토큰마다 따로 계산하는 층이에요. SwiGLU 는 게이트가 어떤 값을 통과시킬지 골라요."""

	def __init__(self, config: ModelConfig, split: int = 1) -> None:
		"""층을 만들어요.

		Args:
			config: 모델 설정.
			split: 폭을 나눌 수. MoE 전문가는 한 토큰이 지나가는 전문가 수로 나눠서
				계산량을 dense 와 맞춰요.
		"""
		super().__init__()
		# SwiGLU 는 행렬이 하나 더 많아서, 폭을 2/3 로 줄여 GELU 와 파라미터 수를 맞춰요
		if config.swiglu:
			hidden = 64 * round(config.d_model * 8 / 3 / split / 64)
		else:
			hidden = 4 * config.d_model // split
		hidden = max(hidden, 64)
		self.gate = nn.Linear(config.d_model, hidden, bias=False) if config.swiglu else None
		self.up = nn.Linear(config.d_model, hidden, bias=False)
		self.out = nn.Linear(hidden, config.d_model, bias=False)

	def forward(self, x: Tensor) -> Tensor:
		"""토큰마다 벡터를 넓혔다가 다시 줄여요.

		Args:
			x: (배치, 길이, d_model) 벡터.

		Returns:
			x 와 같은 모양의 벡터.
		"""
		if self.gate:
			return self.out(functional.silu(self.gate(x)) * self.up(x))
		return self.out(functional.gelu(self.up(x)))


class Experts(nn.Module):
	"""MoE 피드포워드예요. 라우터가 토큰마다 전문가 top_k 개를 골라 점수 비율로 섞어요.

	학습하는 동안 전문가마다 고른 횟수를 세서 부하 분산(bias 고치기)과 사용률 기록에 써요.
	"""

	def __init__(self, config: ModelConfig, moe: MoeConfig) -> None:
		"""층을 만들어요.

		Args:
			config: 모델 설정.
			moe: MoE 설정.
		"""
		super().__init__()
		self.moe = moe
		split = moe.top_k + moe.shared
		self.router = nn.Linear(config.d_model, moe.experts, bias=False)
		self.experts = nn.ModuleList(FeedForward(config, split) for _ in range(moe.experts))
		self.shared = nn.ModuleList(FeedForward(config, split) for _ in range(moe.shared))
		# 고르기에만 더하는 점수라 기울기가 없어요. 저장은 해야 이어서 학습해도 균형이 그대로예요
		self.register_buffer('bias', torch.zeros(moe.experts))
		self.register_buffer('step_counts', torch.zeros(moe.experts), persistent=False)
		self.register_buffer('counts', torch.zeros(moe.experts), persistent=False)
		self.aux_loss = torch.zeros(())
		self.first: Tensor | None = None

	def forward(self, x: Tensor) -> Tensor:
		"""토큰마다 전문가를 골라 계산해요.

		Args:
			x: (배치, 길이, d_model) 벡터.

		Returns:
			x 와 같은 모양의 벡터.
		"""
		flat = x.flatten(0, 1)
		scores = self.router(flat).float().softmax(-1)
		picked = (scores + self.get_buffer('bias')).topk(self.moe.top_k).indices
		weights = scores.gather(1, picked)
		weights = weights / weights.sum(-1, keepdim=True)
		out = torch.zeros_like(flat)
		for shared in self.shared:
			out = out + shared(flat).to(out.dtype)
		for number, expert in enumerate(self.experts):
			rows, slot = (picked == number).nonzero(as_tuple=True)
			if len(rows):
				mixed = expert(flat[rows]) * weights[rows, slot, None]
				out = out.index_add(0, rows, mixed.to(out.dtype))
		self._tally(scores, picked, x.shape[:2])
		return out.view_as(x)

	def _tally(self, scores: Tensor, picked: Tensor, shape: torch.Size) -> None:
		"""고른 횟수 · 보조 손실 · 토큰마다 1순위 전문가를 남겨요."""
		counts = torch.bincount(picked.flatten(), minlength=self.moe.experts).float()
		# 보조 손실: 고른 비율(미분 안 됨) × 평균 점수가 고르게 퍼질 때 가장 작아요 (Switch)
		share = counts / counts.sum()
		self.aux_loss = self.moe.experts * (share * scores.mean(0)).sum()
		self.first = picked[:, 0].view(shape)
		# 검증 · 글쓰기(기울기 없음)는 세지 않아요
		if torch.is_grad_enabled():
			self.get_buffer('step_counts').add_(counts)

	@torch.no_grad()
	def settle(self) -> None:
		"""한 스텝이 끝나면 고른 횟수로 bias 를 고치고 사용률 기록에 더해요."""
		counts = self.get_buffer('step_counts')
		if self.moe.balance == 'bias' and counts.sum():
			# 덜 쓰인 전문가는 점수를 올리고, 많이 쓰인 전문가는 깎아요
			self.get_buffer('bias').add_(BIAS_RATE * torch.sign(counts.mean() - counts))
		self.get_buffer('counts').add_(counts)
		counts.zero_()

	def usage(self) -> list[float]:
		"""지난번 이후 전문가마다 고른 비율이에요. 부르면 다시 0 부터 세요."""
		counts = self.get_buffer('counts')
		total = counts.sum().item()
		share = [round(count / total, 4) if total else 0.0 for count in counts.tolist()]
		counts.zero_()
		return share


class Block(nn.Module):
	"""어텐션 → 피드포워드 한 묶음이에요. 정규화한 값을 계산해 원래 값에 더해요."""

	def __init__(self, config: ModelConfig, index: int = 0) -> None:
		"""층을 만들어요.

		Args:
			config: 모델 설정.
			index: 몇 번째 블록인지 (Gated DeltaNet 을 섞을 자리를 정해요).
		"""
		super().__init__()
		self.attention_norm = _norm(config)
		self.attention = _mixer(config, index)
		self.feed_forward_norm = _norm(config)
		self.feed_forward = Experts(config, config.moe) if config.moe else FeedForward(config)

	def forward(
		self, x: Tensor, rope: tuple[Tensor, Tensor] | None, cache: Cache | None = None
	) -> Tensor:
		"""블록 하나를 지나가요.

		Args:
			x: (배치, 길이, d_model) 벡터.
			rope: 위치마다의 (cos, sin). RoPE 를 안 쓰면 None.
			cache: 이 블록의 이어 쓰기 캐시.

		Returns:
			x 와 같은 모양의 벡터.
		"""
		x = x + self.attention(self.attention_norm(x), rope, cache)
		return x + self.feed_forward(self.feed_forward_norm(x))


class Gpt(nn.Module):
	"""토큰 번호를 받아 다음 토큰의 점수를 내요."""

	def __init__(self, config: ModelConfig, vocab_size: int) -> None:
		"""모델을 만들고 가중치를 처음 값으로 채워요.

		Args:
			config: 모델 설정.
			vocab_size: 토크나이저 어휘 크기.
		"""
		super().__init__()
		self.config = config
		self.vocab_size = vocab_size
		# 출력층은 따로 두지 않고 이 행렬을 같이 써요. 어휘가 커서 파라미터 절반이 여기 있어요
		self.tokens = nn.Embedding(vocab_size, config.d_model)
		self.positions = None if config.rope else nn.Embedding(config.context, config.d_model)
		self.blocks = nn.ModuleList(Block(config, index) for index in range(config.layers))
		self.norm = _norm(config)
		half = config.d_model // config.heads // 2
		speeds = ROPE_BASE ** (-torch.arange(half) / half)
		angles = torch.outer(torch.arange(config.context), speeds)
		self.register_buffer('rope_cos', angles.cos(), persistent=False)
		self.register_buffer('rope_sin', angles.sin(), persistent=False)
		self._fill()

	def _fill(self) -> None:
		"""가중치를 작은 무작위 값으로 채워요."""
		for name, weight in self.named_parameters():
			if weight.ndim < 2:
				continue
			# 블록마다 원래 값에 두 번씩 더해져서, 마지막 행렬은 작게 해야 깊어져도 값이 안 커져요
			is_last = name.endswith('out.weight')
			scale = 1 / math.sqrt(2 * self.config.layers) if is_last else 1.0
			nn.init.normal_(weight, std=INIT_STD * scale)

	def forward(self, tokens: Tensor, cache: dict | None = None) -> Tensor:
		"""모든 위치에서 다음 토큰의 점수를 내요.

		Args:
			tokens: (배치, 길이) 토큰 번호. 캐시까지 합친 길이가 context 이하예요.
			cache: 이어 쓰기 캐시 ({} 로 시작). 주면 처음엔 질문 전체, 그 뒤로는 토큰 하나씩 받아
				앞 계산을 다시 하지 않아요.

		Returns:
			(배치, 길이, 어휘) 점수.
		"""
		start = cache.get('length', 0) if cache is not None else 0
		places = slice(start, start + tokens.shape[1])
		x = self.tokens(tokens)
		rope = None
		if self.positions:
			x = x + self.positions.weight[places]
		else:
			rope = (self.get_buffer('rope_cos')[places], self.get_buffer('rope_sin')[places])
		for index, block in enumerate(self.blocks):
			x = block(x, rope, None if cache is None else cache.setdefault(index, {}))
		if cache is not None:
			cache['length'] = places.stop
		return functional.linear(self.norm(x), self.tokens.weight)

	def experts(self) -> list[Experts]:
		"""MoE 층들이에요 (dense 면 빈 목록)."""
		return [
			block.feed_forward for block in self.blocks if isinstance(block.feed_forward, Experts)
		]

	def aux_loss(self) -> Tensor:
		"""aux 방식 부하 분산의 보조 손실이에요 (마지막 forward 기준, 레이어 평균)."""
		layers = [layer.aux_loss for layer in self.experts() if layer.moe.balance == 'aux']
		return (
			torch.stack(layers).mean()
			if layers
			else torch.zeros((), device=self.tokens.weight.device)
		)

	def routes(self, tokens: list[int]) -> list[list[int]]:
		"""토큰마다 레이어별로 1순위로 고른 전문가예요.

		Args:
			tokens: 토큰 번호 (context 이하).

		Returns:
			[레이어][토큰] 전문가 번호. dense 면 빈 목록.
		"""
		window = torch.tensor([tokens[-self.config.context :]], device=self.tokens.weight.device)
		with torch.no_grad():
			self(window)
		return [layer.first[0].tolist() for layer in self.experts() if layer.first is not None]


class Writer:
	"""글을 토큰 하나씩 이어 쓸 때 다음 토큰 점수를 내요 (KV 캐시로 앞 계산을 다시 하지 않아요).

	글이 context 를 넘으면 캐시 없이 뒤쪽 context 토큰을 다시 계산해요 (캐시 없는 계산과 같아요).
	"""

	def __init__(self, model: Gpt) -> None:
		"""빈 캐시로 시작해요."""
		self.model = model
		self.cache: dict = {}
		self.fed = 0
		"""캐시에 들어간 토큰 수 (0 이면 다음에 처음부터 계산해요)."""

	def logits(self, tokens: list[int]) -> Tensor:
		"""tokens 다음 토큰의 (어휘,) 점수예요. 지난번에 하나를 더한 글이면 캐시를 이어 써요."""
		device = self.model.tokens.weight.device
		cache: dict | None
		if len(tokens) > self.model.config.context:
			feed, cache = tokens[-self.model.config.context :], None
		elif self.fed and len(tokens) == self.fed + 1:
			feed, cache = tokens[-1:], self.cache
		else:
			self.cache = {}
			feed, cache = tokens, self.cache
		self.fed = len(tokens) if cache is not None else 0
		with torch.no_grad():
			return self.model(torch.tensor([feed], device=device), cache)[0, -1]


def next_probs(model: Gpt, tokens: list[int]) -> Tensor:
	"""이 글 다음에 올 토큰의 확률이에요 (한 번만 물을 때, 이어 쓰기는 Writer).

	Args:
		model: 모델.
		tokens: 지금까지의 토큰 번호. context 보다 길면 뒤쪽만 봐요.

	Returns:
		(어휘,) 확률.
	"""
	return Writer(model).logits(tokens).float().softmax(-1)


def generate(model: Gpt, tokens: list[int], count: int, stop: int | None, seed: int) -> list[int]:
	"""글을 이어 써요. 확률이 높은 50개 중에서 확률대로 하나씩 뽑아요.

	Args:
		model: 모델.
		tokens: 시작 토큰 번호.
		count: 이어 쓸 최대 토큰 수.
		stop: 나오면 멈출 토큰 (글의 끝). None 이면 count 개를 다 써요.
		seed: 뽑기 시드. 같으면 같은 모델은 같은 글을 써요.

	Returns:
		이어 쓴 토큰 번호 (시작 토큰은 빼요).
	"""
	written: list[int] = []
	dice = torch.Generator().manual_seed(seed)
	writer = Writer(model)
	while len(written) < count:
		probs = writer.logits(tokens + written).float().softmax(-1).cpu()
		# 확률을 1/0.8 제곱하면 점수를 온도 0.8 로 나눈 것과 같아서, 그럴듯한 쪽으로 기울어요
		probs, ids = probs.pow(1.25).topk(min(50, model.vocab_size))
		token = int(ids[torch.multinomial(probs, 1, generator=dice)])
		if token == stop:
			break
		written.append(token)
	return written


def save_model(model: Gpt, folder: Path) -> None:
	"""가중치(model.safetensors)와 구조(config.json)를 저장해요.

	Args:
		model: 모델.
		folder: 저장할 폴더 (있어야 해요).
	"""
	save_file(model.state_dict(), folder / 'model.safetensors')
	config = {'vocab_size': model.vocab_size, 'model': model.config.model_dump()}
	(folder / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')


def load_model(folder: Path) -> Gpt:
	"""save_model 로 저장한 모델을 불러와요.

	Args:
		folder: 체크포인트나 final 폴더.

	Returns:
		CPU 에 올린 모델.
	"""
	config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
	model = Gpt(ModelConfig.model_validate(config['model']), config['vocab_size'])
	model.load_state_dict(load_file(folder / 'model.safetensors'))
	return model
