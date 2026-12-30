"""이미지를 보고 답하는 모델(VLM)을 다듬어요. 비전 인코더는 얼리고 언어 쪽에만 LoRA 를 붙여요.

대화 파일은 SFT 와 같은데, user 줄에 "image": "<데이터 폴더 기준 경로>" 가 있어요 (대화마다
한 장 이상, user 줄마다 한 장까지). 학습 틀(체크포인트 · 이어서 학습 · 진행 줄)은 sft.py 를 그대로
쓰고, 묶음마다 이미지를 같이 올리는 것 · 평가 · 쓴 답만 바꿔요.

Qwen VL 계열(Qwen2-VL · Qwen2.5-VL · Qwen3-VL)만 돼요. transformers 의 프로세서는 torch 2.15 에
맞는 torchvision 이 아직 없어서 못 띄우고, 프로세서가 하는 일(이미지 자리 <|image_pad|> 를 이미지
조각 수만큼 늘리기)을 여기서 해요.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Final, NamedTuple, TypeVar

import torch
from PIL import Image
from torch import Tensor
from transformers import AutoImageProcessor, PreTrainedTokenizerBase

from heimdall.core.config import data_path
from heimdall.core.device import Device
from heimdall.lm.config import SftConfig
from heimdall.lm.pretrain import append_row
from heimdall.lm.sft import (
	EVAL_LIMIT,
	IGNORE,
	Example,
	SftRun,
	collate,
	make_optimizer,
	pad_id,
	prepare,
	read_chats,
)

IMAGE_PAD: Final = '<|image_pad|>'
"""Qwen VL 의 이미지 자리 토큰. 대화 틀이 이미지마다 하나 넣고, 이미지 조각 수만큼 늘려요."""

IMAGE_PIXELS: Final = 448 * 448
"""이미지 하나의 기본 최대 화소 수 (config image_pixels). Qwen3-VL 은 32×32 화소가 토큰 하나라서
약 196 토큰이에요."""

SAMPLES: Final = 3
"""체크포인트마다 답해 볼 평가 이미지 수."""

T = TypeVar('T')


class Picture(NamedTuple):
	"""이미지가 딸린 대화.

	messages 는 대화 틀에 넣을 모양이고 (이미지가 붙은 말마다 이미지 자리), images 는 그 자리
	순서대로의 이미지 파일이에요.
	"""

	messages: list[dict]
	images: list[Path]


def pictured(chat: list[dict], image: Callable[[str], T]) -> tuple[list[dict], list[T]]:
	"""이미지가 붙은 말마다 이미지 자리를 넣은 대화 틀 모양과, 순서대로의 이미지 값이에요.

	Args:
		chat: 말마다 role · content (+ image) 인 대화.
		image: image 값을 이미지(파일 경로 · 파일 내용)로 바꾸는 함수.
	"""
	messages: list[dict] = []
	images = []
	for message in chat:
		content = message['content']
		# 학습 파일은 한 말에 여러 장(경로 목록)도 돼요. 대화 틀이 장마다 이미지 자리를 넣어요
		given = message.get('image')
		values = given if isinstance(given, list) else [given] if given else []
		if values:
			content = [*({'type': 'image'} for _ in values), {'type': 'text', 'text': content}]
			images.extend(image(value) for value in values)
		messages.append({'role': message['role'], 'content': content})
	return messages, images


def question_text(message: dict) -> str:
	"""대화 틀 모양 말의 글이에요 (이미지 자리를 넣었으면 글 조각만)."""
	content = message['content']
	return content if isinstance(content, str) else content[-1]['text']


def read_pictures(path: Path) -> list[Picture]:
	"""이미지가 딸린 대화 jsonl 을 읽어요.

	Raises:
		ValueError: 이미지가 없는 대화가 있을 때.
	"""
	pictures = []
	for number, chat in enumerate(read_chats(path), 1):
		messages, images = pictured(chat, data_path)
		if not images:
			raise ValueError(f'{path.name} {number}번째 대화: user 줄에 "image" 경로가 없어요')
		pictures.append(Picture(messages, images))
	return pictures


class Vision:
	"""이미지 전처리 + 토크나이저예요 (transformers 프로세서 대신).

	Raises:
		ValueError: Qwen VL 계열이 아닐 때.
	"""

	def __init__(
		self, name: str, tokenizer: PreTrainedTokenizerBase, pixels: int = IMAGE_PIXELS
	) -> None:
		"""이미지 자리 토큰을 확인하고 이미지 전처리 설정을 불러와요 (pixels: 한 장 최대 화소)."""
		if IMAGE_PAD not in tokenizer.get_vocab():
			raise ValueError(f'{name} 는 이미지 학습을 못 해요. Qwen VL 계열(Qwen3-VL 등)만 돼요')
		self.tokenizer = tokenizer
		self.most = pixels
		self.images = AutoImageProcessor.from_pretrained(name, backend='pil')
		self.pad = tokenizer.get_vocab()[IMAGE_PAD]

	def pixels(self, files: Sequence[Path | IO[bytes]]) -> dict[str, Tensor]:
		"""이미지 파일들을 조각(patch) 값과 조각 격자(image_grid_thw)로 바꿔요."""
		images = [Image.open(file).convert('RGB') for file in files]
		size = {'shortest_edge': 64 * 64, 'longest_edge': self.most}
		return dict(self.images(images=images, return_tensors='pt', size=size))

	def tokens(self, file: Path) -> int:
		"""이미지 하나가 차지할 토큰 수예요 (pixels 와 같은 크기 기준, 파일 머리만 읽어요)."""
		width, height = Image.open(file).size
		sizes = {'min_pixels': 64 * 64, 'max_pixels': self.most}
		patches = self.images.get_number_of_image_patches(height, width, sizes)
		return patches // self.images.merge_size**2

	def text(self, messages: list[dict], grids: Tensor, prompt: bool) -> str:
		"""대화 틀로 글을 만들고 이미지 자리마다 그 이미지 조각 수만큼 늘려요.

		Args:
			messages: 이미지 자리를 넣은 대화 틀 모양 (pictured).
			grids: 이미지마다 조각 격자 (image_grid_thw), 자리 순서대로.
			prompt: 끝에 assistant 차례 머리를 붙일지.
		"""
		rendered = str(
			self.tokenizer.apply_chat_template(
				messages, tokenize=False, add_generation_prompt=prompt, enable_thinking=False
			)
		)
		parts = rendered.split(IMAGE_PAD)
		pads = [IMAGE_PAD * (int(grid.prod()) // self.images.merge_size**2) for grid in grids]
		return parts[0] + ''.join(pad + part for pad, part in zip(pads, parts[1:], strict=False))

	def ids(self, text: str) -> list[int]:
		"""글의 토큰 번호예요."""
		return list(self.tokenizer(text, add_special_tokens=False)['input_ids'])

	def encode(self, picture: Picture, context: int) -> Example | None:
		"""대화를 토큰으로 바꾸고 assistant 답 자리마다 정답을 남겨요 (여러 번 주고받는 대화도).

		대화 틀이 앞 차례를 다르게 그리면 (생각 지우기 등) 그 답은 빼고 맞는 답만 남겨요.

		Returns:
			학습 예시. context 보다 길거나 남은 답이 없으면 None (이미지를 중간에서 자를 수 없어요).
		"""
		messages = picture.messages
		grids = self.pixels(picture.images)['image_grid_thw']
		ids = self.ids(self.text(messages, grids, prompt=False))
		if len(ids) > context:
			return None
		labels = [IGNORE] * len(ids)
		for turn in (i for i, message in enumerate(messages) if message['role'] == 'assistant'):
			head = self.ids(self.text(messages[:turn], grids, prompt=True))
			upto = self.ids(self.text(messages[: turn + 1], grids, prompt=False))
			if ids[: len(head)] == head and ids[: len(upto)] == upto:
				labels[len(head) : len(upto)] = upto[len(head) :]
		if all(label == IGNORE for label in labels):
			return None
		return Example(ids, labels)

	def batch(
		self, examples: list[Example], paths: list[Path], device: Device
	) -> dict[str, Tensor]:
		"""예시 묶음에 이미지 값 · 이미지 토큰 표시(mm_token_type_ids)를 더해요."""
		batch = collate(examples, pad_id(self.tokenizer), device)
		vision = {name: value.to(device) for name, value in self.pixels(paths).items()}
		return {**batch, **vision, 'mm_token_type_ids': (batch['input_ids'] == self.pad).long()}


def _encode_all(
	vision: Vision, path: str | None, context: int
) -> tuple[list[Example], list[Picture], int]:
	"""대화 파일을 예시로 바꿔요. 남긴 대화 · 너무 길어 뺀 수도 같이 돌려줘요."""
	if path is None:
		return [], [], 0
	read = read_pictures(data_path(path))
	kept = [(example, picture) for picture in read if (example := vision.encode(picture, context))]
	return [e for e, _ in kept], [p for _, p in kept], len(read) - len(kept)


@dataclass
class VlmRun(SftRun):
	"""VLM SFT 한 번에 필요한 것. SFT 묶음에 이미지 전처리 · 이미지 경로를 더해요.

	Attributes:
		vision: 이미지 전처리 + 토크나이저.
		pictures: 학습 대화 (train 과 같은 순서).
		eval_pictures: 평가 대화 (eval 과 같은 순서, 학습에 섞지 않아요).
	"""

	vision: Vision | None = None
	pictures: list[Picture] = field(default_factory=list)
	eval_pictures: list[Picture] = field(default_factory=list)

	def _batch(self, examples: list[Example], pictures: list[Picture]) -> dict[str, Tensor]:
		"""예시 묶음을 이미지와 같이 올려요."""
		assert self.vision is not None
		return self.vision.batch(
			examples, [file for p in pictures for file in p.images], self.device
		)

	def batch_loss(self, picks: list[int]) -> Tensor:
		"""GPU 에 한 번에 올리는 예시 묶음의 손실이에요."""
		batch = self._batch([self.train[i] for i in picks], [self.pictures[i] for i in picks])
		with torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'):
			return self.model(**batch).loss

	def evaluate(self) -> dict[str, float | None]:
		"""평가 대화의 답 토큰 손실이에요 (토큰 수로 무게를 맞춘 평균)."""
		examples, pictures = self.eval[:EVAL_LIMIT], self.eval_pictures[:EVAL_LIMIT]
		if not examples:
			return {'val_loss': None}
		total, count = 0.0, 0
		size = self.config.batch_size
		with (
			torch.no_grad(),
			torch.autocast(self.device, torch.bfloat16, enabled=self.device == 'cuda'),
		):
			for start in range(0, len(examples), size):
				batch = self._batch(examples[start : start + size], pictures[start : start + size])
				tokens = int((batch['labels'][:, 1:] != IGNORE).sum())
				total += self.model(**batch).loss.item() * tokens
				count += tokens
		return {'val_loss': round(total / max(count, 1), 4)}

	def answer(self, picture: Picture) -> str:
		"""이미지 질문 하나에 greedy 로 답해요 (체크포인트끼리 비교할 수 있게)."""
		assert self.vision is not None
		vision = self.vision.pixels(picture.images)
		text = self.vision.text(picture.messages[:-1], vision['image_grid_thw'], prompt=True)
		ids = torch.tensor([self.vision.ids(text)], device=self.device)
		inputs = {
			'input_ids': ids,
			'attention_mask': torch.ones_like(ids),
			'mm_token_type_ids': (ids == self.vision.pad).long(),
			**{name: value.to(self.device) for name, value in vision.items()},
		}
		self.model.config.use_cache = True
		try:
			with torch.no_grad():
				# PeftModel 은 generate 를 안쪽 모델로 넘겨서 타입 정의에는 안 보여요
				written = self.model.generate(  # pyright: ignore[reportCallIssue]
					**inputs, max_new_tokens=self.config.sample_tokens, do_sample=False
				)
		finally:
			self.model.config.use_cache = False
		return str(self.tokenizer.decode(written[0, ids.shape[1] :], skip_special_tokens=True))

	def look(self, step: int) -> None:
		"""평가 손실을 재고 평가 이미지 몇 개에 답해 봐서 samples.jsonl 에 남겨요."""
		self.model.eval()
		scores = self.evaluate()
		pictures = (self.eval_pictures or self.pictures)[:SAMPLES]
		samples = [
			{
				'prompt': question_text(picture.messages[-2]),
				'image': str(picture.images[-1].relative_to(data_path('.'))),
				'text': self.answer(picture),
				'truth': picture.messages[-1]['content'],
			}
			for picture in pictures
		]
		self.model.train()
		append_row(self.folder / 'samples.jsonl', {'step': step, **scores, 'samples': samples})
		first = f'{samples[0]["prompt"]} → {samples[0]["text"]}' if samples else ''
		print(f'step {step:,} · 평가 손실 {scores["val_loss"]} · {" ".join(first.split())[:200]}')


def build(
	config: SftConfig, folder: Path, seed: int, device: Device, tokenizer: PreTrainedTokenizerBase
) -> VlmRun:
	"""이미지 대화 · 비전 모델 · 옵티마이저를 준비해요.

	Args:
		config: vision 이 켜진 설정.
		folder: run 폴더.
		seed: 랜덤 시드.
		device: 학습 장치.
		tokenizer: 베이스 모델 토크나이저.

	Returns:
		학습 묶음.

	Raises:
		ValueError: Qwen VL 계열이 아니거나, 학습 대화가 하나도 없을 때.
	"""
	vision = Vision(config.base, tokenizer, config.image_pixels)
	train, pictures, dropped = _encode_all(vision, config.train, config.context)
	if not train:
		raise ValueError(
			f'{config.train} 에 학습할 이미지 대화가 없어요 '
			f'(이미지 토큰까지 context {config.context} 를 넘으면 빼요)'
		)
	evals, eval_pictures, _ = _encode_all(vision, config.eval, config.context)
	model = prepare(config, seed, device)
	size = config.batch_size * config.grad_accum
	return VlmRun(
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
		vision=vision,
		pictures=pictures,
		eval_pictures=eval_pictures,
	)
