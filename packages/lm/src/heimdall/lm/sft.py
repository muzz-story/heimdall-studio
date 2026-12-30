"""공개 모델(Qwen3 등)을 대화 데이터로 다듬어요 (SFT · DPO · GRPO). 베이스는 두고 어댑터만 학습해요.

DPO · GRPO 는 같은 틀(어댑터 · 체크포인트 · 이어서 학습)에 손실만 바꿔요 (`heimdall.lm.dpo` ·
`heimdall.lm.grpo`).

run 폴더에는 env.json · metrics.jsonl(진행 줄) · samples.jsonl(평가 손실과 쓴 답) ·
checkpoints/step-N/ · final/(어댑터 + 토크나이저) 이 생겨요. 진행 줄은 사전학습과 같은 모양이에요.
"""

import json
import math
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
import peft
import torch
import transformers
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import (
	AutoModelForCausalLM,
	AutoModelForImageTextToText,
	AutoTokenizer,
	BitsAndBytesConfig,
	PreTrainedModel,
	PreTrainedTokenizerBase,
)

from heimdall.core.config import data_path
from heimdall.core.device import Device, accelerator, device_name, peak_memory_gb
from heimdall.lm.config import SftConfig
from heimdall.lm.pretrain import append_row, checkpoints, forget_after, learning_rate

IGNORE: Final = -100
"""손실을 재지 않는 자리 (질문 · 시스템 글 · 빈칸). PyTorch 교차 엔트로피의 약속이에요."""

EVAL_LIMIT: Final = 200
"""체크포인트마다 평가 손실을 잴 최대 대화 수."""

VISION_PARTS: Final = ['visual', 'vision_tower', 'vision_model', 'merger', 'multi_modal_projector']
"""VLM 의 비전 인코더 · 연결층 이름 (Qwen VL · LLaVA 계열). 4bit 로 줄이지 않아요."""

VISION_LORA: Final = r'.*(visual|vision_tower|vision_model|merger|multi_modal_projector).*'
"""어댑터를 붙이지 않을 VLM 층 (비전 쪽은 얼려 둬요)."""

Chat = list[dict[str, str]]


class Example(NamedTuple):
	"""토큰으로 바꾼 대화 하나. labels 는 assistant 답 자리만 토큰 번호이고 나머지는 IGNORE 예요.

	positions 는 packing 으로 이어 붙였을 때만 있어요: 대화마다 0 부터 다시 세는 위치예요.
	"""

	ids: list[int]
	labels: list[int]
	positions: list[int] | None = None


def read_chats(path: Path) -> list[Chat]:
	"""대화 jsonl 을 읽어요.

	Args:
		path: 줄마다 {"messages": [...]} 인 파일.

	Returns:
		대화 목록.

	Raises:
		ValueError: 대화가 assistant 답으로 끝나지 않는 줄이 있을 때.
	"""
	chats: list[Chat] = []
	for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
		if not line.strip():
			continue
		messages = json.loads(line).get('messages') or [{}]
		if messages[-1].get('role') != 'assistant':
			raise ValueError(
				f'{path.name} {number}번째 줄: messages 가 assistant 답으로 끝나야 해요'
			)
		chats.append(messages)
	return chats


def render(tokenizer: PreTrainedTokenizerBase, messages: Chat, prompt: bool) -> str:
	"""모델의 대화 틀(chat template)로 글을 만들어요. Qwen3 의 생각 모드는 꺼요.

	Args:
		tokenizer: 베이스 모델 토크나이저.
		messages: 대화.
		prompt: 끝에 assistant 차례 머리를 붙일지 (답을 쓰게 할 때).

	Returns:
		모델에 넣을 글.
	"""
	text = tokenizer.apply_chat_template(
		messages, tokenize=False, add_generation_prompt=prompt, enable_thinking=False
	)
	return str(text)


def _answer_spans(tokenizer: PreTrainedTokenizerBase, messages: Chat) -> list[tuple[int, int]]:
	"""전체 글에서 assistant 답이 차지하는 글자 범위예요.

	앞까지의 글 · 답까지의 글을 따로 만들어 길이 차이로 찾아요. 틀이 지난 답을 다르게 쓰는 모델
	(Qwen3 는 지난 답의 생각 칸을 지워요)이면 앞뒤가 안 맞는 답은 건너뛰고, 마지막 답은 늘 맞아요.
	"""
	full = render(tokenizer, messages, prompt=False)
	spans = []
	for end, message in enumerate(messages, 1):
		if message.get('role') != 'assistant':
			continue
		before = render(tokenizer, messages[: end - 1], prompt=True)
		upto = render(tokenizer, messages[:end], prompt=False)
		if upto.startswith(before) and full.startswith(upto):
			spans.append((len(before), len(upto)))
	return spans


def encode(
	tokenizer: PreTrainedTokenizerBase, messages: Chat, context: int, last: bool = False
) -> Example | None:
	"""대화를 토큰으로 바꾸고 assistant 답 자리에만 정답을 남겨요.

	Args:
		tokenizer: 베이스 모델 토크나이저 (fast).
		messages: 대화.
		context: 최대 토큰 수. 넘는 부분은 잘라요.
		last: 마지막 답 자리만 남길지 (DPO 는 고른 답 · 안 고른 답만 비교해요).

	Returns:
		학습 예시. 잘라서 답이 하나도 안 남으면 None.
	"""
	spans = _answer_spans(tokenizer, messages)[-1:] if last else _answer_spans(tokenizer, messages)
	pieces = tokenizer(
		render(tokenizer, messages, prompt=False),
		add_special_tokens=False,
		return_offsets_mapping=True,
	)
	ids = list(pieces['input_ids'])[:context]
	offsets = list(pieces['offset_mapping'])[:context]
	labels = [
		token if any(start <= begin < stop for start, stop in spans) else IGNORE
		for token, (begin, _) in zip(ids, offsets, strict=True)
	]
	if all(label == IGNORE for label in labels):
		return None
	return Example(ids, labels)


def collate(examples: list[Example], pad: int, device: Device) -> dict[str, Tensor]:
	"""길이가 다른 예시를 오른쪽으로 채워 한 묶음으로 만들어요.

	Args:
		examples: 묶을 예시.
		pad: 빈칸 토큰 번호.
		device: 올릴 장치.

	Returns:
		모델에 바로 넣을 input_ids · attention_mask · labels. packing 한 묶음이면 마스크 대신
		position_ids 예요.
	"""
	width = max(len(example.ids) for example in examples)
	shape = (len(examples), width)
	ids = torch.full(shape, pad, dtype=torch.long)
	labels = torch.full(shape, IGNORE, dtype=torch.long)
	mask = torch.zeros(shape, dtype=torch.long)
	for row, example in enumerate(examples):
		size = len(example.ids)
		ids[row, :size] = torch.tensor(example.ids)
		labels[row, :size] = torch.tensor(example.labels)
		mask[row, :size] = 1
	batch = {'input_ids': ids, 'attention_mask': mask, 'labels': labels}
	if any(example.positions for example in examples):
		# 위치가 대화마다 0 부터 다시 시작하고 2D 마스크가 없으면, transformers 가 대화끼리 못 보는
		# 마스크를 만들어요. 빈칸은 오른쪽 끝이라 causal 만으로도 아무도 빈칸을 안 봐요
		del batch['attention_mask']
		batch['position_ids'] = _positions(examples, shape)
	return {name: values.to(device) for name, values in batch.items()}


def _positions(examples: list[Example], shape: tuple[int, int]) -> Tensor:
	"""묶음의 위치예요. 이어 붙인 대화는 대화마다 0 부터, 빈칸은 0 이에요."""
	positions = torch.zeros(shape, dtype=torch.long)
	for row, example in enumerate(examples):
		size = len(example.ids)
		positions[row, :size] = torch.tensor(example.positions or list(range(size)))
	return positions


def answer_loss(
	model: nn.Module, examples: list[Example], batch_size: int, pad: int, device: Device
) -> tuple[float, int]:
	"""답 토큰 하나당 평균 손실이에요. exp(손실) 이 perplexity 예요.

	Args:
		model: 잴 모델.
		examples: 평가 예시.
		batch_size: 한 번에 올릴 예시 수.
		pad: 빈칸 토큰 번호.
		device: 장치.

	Returns:
		(평균 손실, 잰 답 토큰 수).
	"""
	total, count = 0.0, 0
	with torch.no_grad(), torch.autocast(device, torch.bfloat16, enabled=device == 'cuda'):
		for start in range(0, len(examples), batch_size):
			batch = collate(examples[start : start + batch_size], pad, device)
			# 모델은 묶음 안 평균을 돌려줘서, 토큰 수를 곱해 묶음끼리 무게를 맞춰요
			tokens = int((batch['labels'][:, 1:] != IGNORE).sum())
			total += model(**batch).loss.item() * tokens
			count += tokens
	return total / max(count, 1), count


def reply(
	model: PreTrainedModel | peft.PeftModel,
	tokenizer: PreTrainedTokenizerBase,
	question: str,
	max_tokens: int,
) -> str:
	"""질문 하나에 답을 써요. 체크포인트끼리 비교할 수 있게 늘 같은 답이 나오는 greedy 예요.

	Args:
		model: 답할 모델.
		tokenizer: 토크나이저.
		question: 사용자 질문.
		max_tokens: 답의 최대 토큰 수.

	Returns:
		답 글.
	"""
	text = render(tokenizer, [{'role': 'user', 'content': question}], prompt=True)
	device = next(model.parameters()).device
	start = tokenizer(text, add_special_tokens=False, return_tensors='pt').to(device)
	with torch.no_grad():
		# PeftModel 은 generate 를 안쪽 모델로 넘겨서 타입 정의에는 안 보여요
		written = model.generate(  # pyright: ignore[reportCallIssue]
			**start,
			max_new_tokens=max_tokens,
			do_sample=False,
			pad_token_id=tokenizer.pad_token_id,
		)
	return str(
		tokenizer.decode(written[0, start['input_ids'].shape[1] :], skip_special_tokens=True)
	)


def pad_id(tokenizer: PreTrainedTokenizerBase) -> int:
	"""빈칸 토큰 번호예요. 빈칸 토큰이 없는 토크나이저면 끝 토큰을 빈칸으로 써요.

	Raises:
		ValueError: 빈칸 · 끝 토큰이 둘 다 없을 때.
	"""
	pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
	if not isinstance(pad, int):
		raise ValueError('토크나이저에 빈칸 · 끝 토큰이 없어요')
	return pad


def pack(examples: list[Example], context: int) -> list[Example]:
	"""짧은 대화를 순서대로 context 토큰까지 이어 붙여요.

	위치를 대화마다 0 부터 다시 세서 (positions), 학습 때 이어 붙인 대화끼리 서로 못 봐요 (collate).
	"""
	packed: list[Example] = []
	for example in examples:
		last = packed[-1] if packed else None
		if last and len(last.ids) + len(example.ids) <= context:
			positions = [*range(len(last.ids)), *range(len(example.ids))]
			if last.positions:
				positions = [*last.positions, *range(len(example.ids))]
			packed[-1] = Example(last.ids + example.ids, last.labels + example.labels, positions)
		else:
			packed.append(example)
	return packed


def load_base(name: str, method: str, device: Device, vision: bool = False) -> PreTrainedModel:
	"""베이스 모델을 불러와요. qlora 면 4bit(NF4)로 올려 VRAM 을 아껴요.

	Args:
		name: Hugging Face 이름이나 폴더.
		method: lora · qlora · full (full 은 작은 업데이트가 반올림으로 사라지지 않게 32bit 예요).
		device: 장치.
		vision: 이미지를 보는 모델(VLM)이에요. 비전 인코더 · 연결층은 4bit 로 줄이지 않아요.

	Returns:
		학습을 시작할 수 있게 올린 모델.

	Raises:
		ValueError: NVIDIA GPU 가 아닌데 qlora 일 때 (bitsandbytes 가 CUDA 전용이에요).
	"""
	auto = AutoModelForImageTextToText if vision else AutoModelForCausalLM
	if method in {'lora', 'full'}:
		dtype = torch.bfloat16 if device == 'cuda' and method == 'lora' else torch.float32
		# transformers 의 to() 타입 정의가 장치 이름을 못 받는다고 잘못 적혀 있어요
		model = auto.from_pretrained(name, dtype=dtype)
		return model.to(device)  # pyright: ignore[reportArgumentType]
	if device != 'cuda':
		raise ValueError('QLoRA 는 NVIDIA GPU 에서만 돼요. config.yaml 에서 method: lora 로 바꿔요')
	quantization = BitsAndBytesConfig(
		load_in_4bit=True,
		bnb_4bit_quant_type='nf4',
		bnb_4bit_compute_dtype=torch.bfloat16,
		bnb_4bit_use_double_quant=True,
		# 작은 비전 인코더까지 4bit 로 줄이면 이미지 특징이 흐려지고 아끼는 메모리는 적어요
		llm_int8_skip_modules=[*VISION_PARTS, 'lm_head'] if vision else None,
	)
	return auto.from_pretrained(
		name, quantization_config=quantization, dtype=torch.bfloat16, device_map={'': 0}
	)


def _attach_lora(model: PreTrainedModel, config: SftConfig, seed: int) -> peft.PeftModel:
	"""베이스를 얼리고 LoRA 어댑터를 붙여요. 어댑터의 처음 값은 시드로 정해요.

	Raises:
		ValueError: 이어 쓸 어댑터의 베이스가 config 의 base 와 다를 때.
	"""
	keep = {'use_reentrant': False}
	if config.method == 'qlora':
		model = peft.prepare_model_for_kbit_training(
			model,
			use_gradient_checkpointing=config.gradient_checkpointing,
			gradient_checkpointing_kwargs=keep,
		)
	elif config.gradient_checkpointing:
		model.activation_checkpointing_enable(activation_checkpointing_kwargs=keep)
		# 베이스를 얼리면 입력에 기울기가 없어서, 다시 계산하는 구간이 어댑터까지 기울기를 못 넘겨요
		model.enable_input_require_grads()
	model.config.use_cache = False
	if config.adapter:
		folder = str(data_path(config.adapter))
		saved = peft.PeftConfig.from_pretrained(folder)
		if saved.base_model_name_or_path != config.base:
			raise ValueError(
				f'{config.adapter} 는 {saved.base_model_name_or_path} 의 어댑터예요. '
				f'base 를 같게 맞춰요'
			)
		return peft.PeftModel.from_pretrained(model, folder, is_trainable=True)
	torch.manual_seed(seed)
	lora = peft.LoraConfig(
		r=config.lora.r,
		lora_alpha=config.lora.alpha,
		lora_dropout=config.lora.dropout,
		target_modules=config.lora.targets,
		# 비전 인코더에도 q_proj 같은 이름이 있어서, 이름으로 고르면 거기까지 붙어요
		exclude_modules=VISION_LORA if config.vision else None,
		task_type='CAUSAL_LM',
	)
	return peft.get_peft_model(model, lora)


def _prepare_full(model: PreTrainedModel, config: SftConfig) -> PreTrainedModel:
	"""어댑터 없이 모든 가중치를 학습하게 둬요."""
	if config.gradient_checkpointing:
		model.activation_checkpointing_enable(
			activation_checkpointing_kwargs={'use_reentrant': False}
		)
	model.config.use_cache = False
	return model


def prepare(config: SftConfig, seed: int, device: Device) -> peft.PeftModel | PreTrainedModel:
	"""베이스를 올리고 학습할 수 있게 해요 (full 이면 그대로, 아니면 어댑터를 붙여요)."""
	base = load_base(config.base, config.method, device, config.vision)
	return (
		_prepare_full(base, config) if config.method == 'full' else _attach_lora(base, config, seed)
	)


def make_optimizer(model: nn.Module, config: SftConfig, device: Device) -> torch.optim.Optimizer:
	"""어댑터만 학습하는 옵티마이저예요. 8bit 는 CUDA 전용이라 다른 장치에서는 기본 AdamW 예요."""
	params = [weight for weight in model.parameters() if weight.requires_grad]
	if config.optimizer == 'adamw_8bit' and device == 'cuda':
		from bitsandbytes.optim.adamw import AdamW8bit

		return AdamW8bit(params, lr=config.learning_rate, weight_decay=config.weight_decay)
	return torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)


def _examples(
	tokenizer: PreTrainedTokenizerBase, path: str | None, context: int
) -> tuple[list[Example], int]:
	"""대화 파일을 예시로 바꿔요. 답이 안 남는 대화 수도 같이 돌려줘요."""
	if path is None:
		return [], 0
	encoded = [encode(tokenizer, chat, context) for chat in read_chats(data_path(path))]
	kept = [example for example in encoded if example]
	return kept, len(encoded) - len(kept)


def shuffled(key: tuple[int, ...], count: int, step: int, size: int) -> list[int]:
	"""step 번째 스텝에 볼 예시 번호 size 개예요. 에폭마다 (key, 에폭)으로 섞어요.

	Args:
		key: 섞기 시드 (시드 · rest 바퀴 번호).
		count: 예시 수.
		step: 0 부터 세는 스텝.
		size: 한 스텝에 보는 예시 수.
	"""
	shuffles: dict[int, np.ndarray] = {}
	picked = []
	for index in range(step * size, (step + 1) * size):
		epoch = index // count
		if epoch not in shuffles:
			shuffles[epoch] = np.random.default_rng((*key, epoch)).permutation(count)
		picked.append(int(shuffles[epoch][index % count]))
	return picked


@dataclass
class SftRun:
	"""SFT 한 번에 필요한 것을 묶어요.

	Attributes:
		config: SFT 설정.
		folder: run 폴더.
		seed: 랜덤 시드.
		device: 학습 장치.
		model: 어댑터를 붙인 모델.
		tokenizer: 베이스 모델 토크나이저.
		optimizer: 어댑터 옵티마이저.
		train: 학습 예시.
		eval: 평가 예시 (학습에 섞지 않아요).
		steps: 전체 스텝 수.
		dropped: context 로 잘라 답이 안 남아 뺀 학습 대화 수.
	"""

	config: SftConfig
	folder: Path
	seed: int
	device: Device
	model: peft.PeftModel | PreTrainedModel
	tokenizer: PreTrainedTokenizerBase
	optimizer: torch.optim.Optimizer
	train: list[Example]
	eval: list[Example]
	steps: int
	dropped: int

	@property
	def pad(self) -> int:
		"""빈칸 토큰 번호. 없는 토크나이저면 끝 토큰을 빈칸으로 써요."""
		return pad_id(self.tokenizer)

	@property
	def per_step(self) -> int:
		"""한 스텝에 보는 예시 수예요."""
		return self.config.batch_size * self.config.grad_accum

	def picks(self, step: int) -> list[int]:
		"""이 스텝에 볼 예시 번호예요. 에폭마다 (시드, 에폭)으로 섞어서 이어서 학습해도 똑같아요."""
		return shuffled((self.seed,), len(self.train), step, self.per_step)

	def tokens(self, picks: list[int]) -> int:
		"""고른 예시의 토큰 수예요 (속도 계산용)."""
		return sum(len(self.train[i].ids) for i in picks)

	def batch_loss(self, picks: list[int]) -> Tensor:
		"""GPU 에 한 번에 올리는 예시 묶음의 손실이에요."""
		batch = collate([self.train[i] for i in picks], self.pad, self.device)
		with torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'):
			# 캐시가 있으면 transformers 가 packing 한 대화를 나누는 마스크를 안 만들어요
			return self.model(**batch, use_cache=False).loss

	def extras(self) -> dict[str, float]:
		"""지난 진행 줄 이후의 학습 방식별 지표예요. SFT 는 없어요."""
		return {}

	def evaluate(self) -> dict[str, float | None]:
		"""평가 데이터의 답 토큰 손실이에요."""
		if not self.eval:
			return {'val_loss': None}
		loss, _ = answer_loss(
			self.model, self.eval[:EVAL_LIMIT], self.config.batch_size, self.pad, self.device
		)
		return {'val_loss': round(loss, 4)}

	def step(self, step: int) -> tuple[Tensor, Tensor]:
		"""한 스텝 학습해요.

		Args:
			step: 0 부터 세는 스텝.

		Returns:
			(손실, 자르기 전 기울기 크기).
		"""
		picks = self.picks(step)
		# 어댑터 dropout 도 (시드, 스텝)으로 정해야 이어서 학습한 결과가 안 끊긴 학습과 같아요
		torch.manual_seed(self.seed * 1_000_003 + step)
		size = self.config.batch_size
		total = torch.zeros((), device=self.device)
		for start in range(0, len(picks), size):
			loss = self.batch_loss(picks[start : start + size]) / self.config.grad_accum
			loss.backward()
			total += loss.detach()
		return total, self.update(step)

	def rate(self, step: int) -> float:
		"""이 스텝의 학습률이에요 (rest 는 바퀴마다 처음부터 다시 올려요)."""
		return learning_rate(self.config, step, self.steps)

	def update(self, step: int) -> Tensor:
		"""모은 기울기를 잘라 반영해요. 자르기 전 기울기 크기를 돌려줘요."""
		trained = [weight for weight in self.model.parameters() if weight.requires_grad]
		norm = nn.utils.clip_grad_norm_(trained, 1.0)
		for group in self.optimizer.param_groups:
			group['lr'] = self.rate(step)
		self.optimizer.step()
		self.optimizer.zero_grad()
		return norm

	def look(self, step: int) -> None:
		"""평가 손실을 재고 질문에 답해 봐서 samples.jsonl 에 남겨요.

		Args:
			step: 지금까지 마친 스텝 수.
		"""
		self.model.eval()
		scores = self.evaluate()
		samples = [
			{'prompt': prompt, 'text': self._reply(prompt)} for prompt in self.config.prompts
		]
		self.model.train()
		append_row(self.folder / 'samples.jsonl', {'step': step, **scores, 'samples': samples})
		first = (
			' '.join(f'{samples[0]["prompt"]} → {samples[0]["text"]}'.split()) if samples else ''
		)
		print(f'step {step:,} · 평가 손실 {scores["val_loss"]} · {first[:200]}', flush=True)

	def _reply(self, prompt: str) -> str:
		"""학습 중에 꺼 둔 캐시를 답을 쓰는 동안만 켜요 (켜야 빨라요)."""
		self.model.config.use_cache = True
		try:
			return reply(self.model, self.tokenizer, prompt, self.config.sample_tokens)
		finally:
			self.model.config.use_cache = False

	def save(self, step: int) -> Path:
		"""어댑터 · 토크나이저 · 옵티마이저를 체크포인트로 저장하고 오래된 것을 지워요.

		Args:
			step: 지금까지 마친 스텝 수.

		Returns:
			저장한 폴더.
		"""
		folder = self.folder / 'checkpoints' / f'step-{step}'
		# 저장하다 멈추면 깨진 체크포인트로 이어서 학습하게 돼서, 다 쓴 뒤 이름을 바꿔요
		draft = folder.with_name('saving')
		shutil.rmtree(draft, ignore_errors=True)
		draft.mkdir(parents=True)
		self.model.save_pretrained(str(draft))
		self.tokenizer.save_pretrained(draft)
		# VLM run(SFT · DPO · GRPO)은 vision 이 있어요. 채팅 · 내보내기가 이미지 전처리를 읽어요
		vision = getattr(self, 'vision', None)
		if vision is not None:
			vision.images.save_pretrained(draft)
		if self.config.method == 'full':
			# 어댑터 설정처럼 베이스 이름을 남겨서, 내보낼 때 베이스의 LICENSE 를 같이 넣어요
			(draft / 'base.txt').write_text(self.config.base, encoding='utf-8')
		torch.save({'step': step, 'optimizer': self.optimizer.state_dict()}, draft / 'trainer.pt')
		draft.rename(folder)
		for old in checkpoints(self.folder)[: -self.config.keep]:
			shutil.rmtree(old)
		print(f'체크포인트 저장: step {step}', flush=True)
		return folder


def _restore_adapter(run: SftRun, folder: Path) -> None:
	"""체크포인트의 어댑터를 되살려요.

	Raises:
		ValueError: 베이스 · 어댑터 모양이 설정과 다를 때.
	"""
	saved = peft.LoraConfig.from_pretrained(str(folder))
	assert isinstance(run.model, peft.PeftModel)
	# 이어 쓴 어댑터(adapter)면 모양이 config 의 lora 가 아니라 그 어댑터를 따라가요
	current = run.model.peft_config['default']
	assert isinstance(current, peft.LoraConfig)
	if (saved.base_model_name_or_path, saved.r, set(saved.target_modules or [])) != (
		run.config.base,
		current.r,
		set(current.target_modules or []),
	):
		raise ValueError(
			f'{folder.name} 의 베이스 · 어댑터가 config.yaml 과 달라요. 새 실험으로 학습해요'
		)
	weights = load_file(folder / 'adapter_model.safetensors', device=str(run.device))
	peft.set_peft_model_state_dict(run.model, weights)


def _resume(run: SftRun) -> int:
	"""마지막 체크포인트의 어댑터 · 옵티마이저를 되살려요.

	Args:
		run: 새로 만든 학습 묶음.

	Returns:
		이어서 시작할 스텝.

	Raises:
		ValueError: 체크포인트가 없거나 베이스 · 어댑터 모양이 설정과 다를 때.
	"""
	found = checkpoints(run.folder)
	if not found:
		raise ValueError(f'{run.folder} 에 이어서 학습할 체크포인트가 없어요')
	if run.config.method == 'full':
		weights = load_file(found[-1] / 'model.safetensors', device=str(run.device))
		# 묶인 임베딩(tie_word_embeddings)은 한쪽만 저장돼서 strict 로 맞추지 않아요
		run.model.load_state_dict(weights, strict=False)
	else:
		_restore_adapter(run, found[-1])
	state = torch.load(found[-1] / 'trainer.pt', map_location=run.device, weights_only=True)
	run.optimizer.load_state_dict(state['optimizer'])
	for name in ('metrics.jsonl', 'samples.jsonl'):
		forget_after(run.folder / name, state['step'])
	return state['step']


def _build(config: SftConfig, folder: Path, seed: int) -> SftRun:
	"""베이스 · 어댑터 · 데이터 · 옵티마이저를 준비해요.

	Args:
		config: SFT 설정.
		folder: run 폴더.
		seed: 랜덤 시드.

	Returns:
		학습 묶음.

	Raises:
		ValueError: 학습 대화가 하나도 없을 때.
	"""
	device = accelerator()
	if device == 'cuda':
		# 넘친 VRAM 이 시스템 RAM 으로 새면 오류 대신 수십 배 느려져서, 비어 있는 만큼만 쓰게 막아요
		free, total = torch.cuda.mem_get_info()
		torch.cuda.set_per_process_memory_fraction(free / total)
	tokenizer = AutoTokenizer.from_pretrained(config.base)
	# dpo · grpo 가 이 파일의 학습 틀을 불러 써서, 위에서 부르면 서로 부르는 고리가 생겨요
	if config.objective == 'dpo':
		from heimdall.lm.dpo import build

		return build(config, folder, seed, device, tokenizer)
	if config.objective == 'grpo':
		from heimdall.lm.grpo import build as build_grpo

		return build_grpo(config, folder, seed, device, tokenizer)
	if config.objective == 'rest':
		from heimdall.lm.grpo import build as build_grpo
		from heimdall.lm.rest import RestRun

		return build_grpo(config, folder, seed, device, tokenizer, kind=RestRun)
	if config.objective in ('spin', 'self_reward'):
		from heimdall.lm.spin import build as build_spin

		return build_spin(config, folder, seed, device, tokenizer)
	if config.vision:
		from heimdall.lm.vlm import build as build_vlm

		return build_vlm(config, folder, seed, device, tokenizer)
	train, dropped = _examples(tokenizer, config.train, config.context)
	if not train:
		raise ValueError(
			f'{config.train} 에 학습할 대화가 없어요 '
			f'(context {config.context} 로 잘라 답이 안 남았을 수도 있어요)'
		)
	if config.packing:
		train = pack(train, config.context)
	evals, _ = _examples(tokenizer, config.eval, config.context)
	model = prepare(config, seed, device)
	size = config.batch_size * config.grad_accum
	return SftRun(
		config=config,
		folder=folder,
		seed=seed,
		device=device,
		model=model,
		tokenizer=tokenizer,
		optimizer=make_optimizer(model, config, device),
		train=train,
		eval=evals,
		steps=config.steps or max(1, math.ceil(config.epochs * len(train) / size)),
		dropped=dropped,
	)


def _write_env(run: SftRun) -> None:
	"""재현에 필요한 실행 환경 · 설정 · 데이터 크기를 env.json 에 남겨요."""
	if isinstance(run.model, peft.PeftModel):
		# 4bit 가중치는 두 개씩 묶여 저장돼서 peft 가 원래 개수로 세어 줘요
		trainable, total = run.model.get_nb_trainable_parameters()
	else:
		trainable = total = sum(weight.numel() for weight in run.model.parameters())
	env = {
		'seed': run.seed,
		'python': sys.version.split()[0],
		'platform': platform.platform(),
		'torch': torch.__version__,
		'transformers': transformers.__version__,
		'peft': peft.__version__,
		'device': run.device,
		'gpu': device_name(run.device),
		'parameters': total,
		'trainable': trainable,
		'train_examples': len(run.train),
		'eval_examples': len(run.eval),
		'dropped': run.dropped,
		'steps': run.steps,
		'config': run.config.model_dump(),
	}
	text = json.dumps(env, indent=2, ensure_ascii=False)
	(run.folder / 'env.json').write_text(text, encoding='utf-8')


def _loop(run: SftRun, start: int) -> None:
	"""끝까지 학습하면서 진행 줄 · 체크포인트 · 쓴 답을 남겨요.

	Args:
		run: 학습 묶음.
		start: 시작할 스텝.

	Raises:
		FloatingPointError: 손실이 숫자가 아니게 됐을 때 (학습률이 너무 높을 때 생겨요).
	"""
	config, steps = run.config, run.steps
	since, clock = start, time.monotonic()
	losses: list[Tensor] = []
	tokens = 0
	for step in range(start, steps):
		picks = run.picks(step)
		loss, norm = run.step(step)
		# GRPO 는 답을 스텝 안에서 써서, 토큰은 스텝이 끝난 뒤에 세요
		tokens += run.tokens(picks)
		losses.append(loss)
		done = step + 1
		if done % config.log_every == 0 or done == steps:
			mean = torch.stack(losses).mean().item()
			if not math.isfinite(mean):
				raise FloatingPointError(
					f'step {done} 에서 손실이 {mean} 이 됐어요. 학습률을 낮춰요'
				)
			pace = (time.monotonic() - clock) / (done - since)
			row = {
				'step': done,
				'of': steps,
				'eta_s': round(pace * (steps - done)),
				'vram_gb': peak_memory_gb(run.device),
				'loss': round(mean, 4),
				'learning_rate': round(run.rate(step), 8),
				'grad_norm': round(norm.item(), 3),
				'tokens_per_s': round(tokens / (pace * (done - since))),
				**run.extras(),
			}
			print(append_row(run.folder / 'metrics.jsonl', row), flush=True)
			losses, tokens, since, clock = [], 0, done, time.monotonic()
		if done % config.save_every == 0 or done == steps:
			run.save(done)
			run.look(done)
			# 저장 · 답 쓰기에 걸린 시간은 스텝 속도에서 빼요
			losses, tokens, since, clock = [], 0, done, time.monotonic()


def sft(config: SftConfig, folder: Path, seed: int, resume: bool = False) -> Path:
	"""처음부터 끝까지 SFT 하고 마지막 어댑터를 final/ 에 저장해요.

	Args:
		config: SFT 설정.
		folder: 결과를 남길 run 폴더.
		seed: 랜덤 시드.
		resume: 마지막 체크포인트에서 이어서 학습할지.

	Returns:
		final 폴더 (adapter_model.safetensors · adapter_config.json · 토크나이저).

	Raises:
		FileExistsError: 이미 학습한 폴더인데 resume 이 아닐 때.
	"""
	if not resume and checkpoints(folder):
		raise FileExistsError(
			f'{folder} 에 학습한 결과가 있어요. --resume 으로 이어서 하거나 시드를 바꿔요'
		)
	run = _build(config, folder, seed)
	folder.mkdir(parents=True, exist_ok=True)
	_write_env(run)
	if resume:
		start = _resume(run)
	else:
		start = 0
		for name in ('metrics.jsonl', 'samples.jsonl'):
			(folder / name).unlink(missing_ok=True)
		# 다듬기 전 베이스의 답을 남겨 둬야 무엇이 바뀌었는지 보여요
		run.look(0)
	print(f'학습 시작: {start:,} → {run.steps:,} 스텝 (대화 {len(run.train):,}개)', flush=True)
	# 불러온 모델은 평가 모드라서, 이어서 학습할 때도 dropout 을 켜야 안 끊긴 학습과 같아요
	run.model.train()
	_loop(run, start)
	final = folder / 'final'
	shutil.copytree(
		checkpoints(folder)[-1],
		final,
		ignore=shutil.ignore_patterns('trainer.pt'),
		dirs_exist_ok=True,
	)
	return final
