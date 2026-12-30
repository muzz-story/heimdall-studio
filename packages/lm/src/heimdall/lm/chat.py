"""모델과 대화해요: 답을 토큰 하나씩 쓰면서 그 토큰의 확률과 다른 후보 5개를 같이 내요.

처음부터 학습한 작은 GPT(final · 체크포인트 폴더)는 대화 틀이 없어서 마지막 질문을 이어 써요.
공개 모델 · SFT 어댑터는 모델의 대화 틀로 대화 전체를 넣고 답을 써요. 이미지를 보는 모델(VLM)은
질문마다 이미지를 붙일 수 있어요. 모델을 한 번 불러 두고 질문마다 답할 수 있어요 (load · answer).
"""

import base64
import io
import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import torch
import yaml
from peft import PeftModel
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from heimdall.core.device import accelerator
from heimdall.lm.config import ChatRequest
from heimdall.lm.corpus import END, load_tokenizer
from heimdall.lm.model import Gpt, Writer, load_model

TOP = 5
"""토큰마다 함께 알려 줄 후보 수."""

CANDIDATES = 1000
"""토큰을 뽑을 때 보는 확률 높은 후보 수 (top_p 도 이 안에서)."""

Step = tuple[int, float, list[tuple[int, float]]]
"""쓴 토큰 하나: (토큰 번호, 확률, 후보 (번호, 확률) 목록)."""

Answerer = Callable[[ChatRequest], tuple[Iterator[Step], Callable[[list[int]], str]]]
"""불러 둔 모델: 요청 하나 → (쓴 토큰을 하나씩 내는 반복자, 토큰 → 글)."""


def pick(logits: Tensor, request: ChatRequest, seen: list[int], dice: torch.Generator) -> Step:
	"""다음 토큰을 하나 골라요.

	Args:
		logits: (어휘,) 점수.
		request: 뽑기 설정.
		seen: 지금까지 넣고 쓴 토큰 (반복 억제용).
		dice: 뽑기 난수.

	Returns:
		(고른 토큰, 모델이 준 그 토큰의 확률, 확률이 높은 후보 TOP 개).
		반복 억제는 확률에도 들어가요.
	"""
	logits = logits.float()
	if request.repetition_penalty > 1 and seen:
		ids = torch.tensor(sorted(set(seen)), device=logits.device)
		scores = logits[ids]
		logits[ids] = torch.where(
			scores > 0, scores / request.repetition_penalty, scores * request.repetition_penalty
		)
	# 보여 주는 확률은 모델 그대로(온도 1)예요. 온도 · top_p 는 뽑을 때만 써요
	probs = logits.softmax(-1)
	# shortcut: 확률 높은 CANDIDATES 개 안에서만 뽑아요 (어휘 15만 개 전체 정렬이 토큰마다 12ms),
	# temperature 를 아주 높여 꼬리까지 뽑고 싶어지면 전체로
	values, ids = probs.topk(min(CANDIDATES, probs.numel()))
	values, ids = values.cpu(), ids.cpu()
	if request.temperature == 0:
		token = int(ids[0])
	else:
		weights = (values.log() / request.temperature).softmax(-1)
		# 앞 후보까지의 합이 top_p 를 넘으면 빼요. 첫 후보는 늘 남아요
		keep = weights.cumsum(0) - weights < request.top_p
		chosen = torch.multinomial(weights[keep], 1, generator=dice)
		token = int(ids[keep][chosen])
	top = [(int(i), float(p)) for i, p in zip(ids[:TOP], values[:TOP], strict=True)]
	return token, float(probs[token]), top


def _scratch(folder: Path, device: str) -> Answerer:
	"""처음부터 학습한 GPT 를 불러요. 질문마다 마지막 질문을 이어 써요 (KV 캐시로)."""
	model = load_model(folder).to(device).eval()
	tokenizer = load_tokenizer(folder / 'tokenizer.json')
	stop = tokenizer.token_to_id(END)

	def decode(ids: list[int]) -> str:
		return tokenizer.decode(ids, skip_special_tokens=False)

	def answer(request: ChatRequest) -> tuple[Iterator[Step], Callable[[list[int]], str]]:
		return _continue(
			model, tokenizer.encode(request.messages[-1].content).ids, stop, request
		), decode

	return answer


def _continue(
	model: Gpt, tokens: list[int], stop: int | None, request: ChatRequest
) -> Iterator[Step]:
	"""GPT 로 tokens 를 이어 써요. 글의 끝 토큰이 나오면 멈춰요."""

	def steps() -> Iterator[Step]:
		dice = torch.Generator().manual_seed(_seed(request))
		writer = Writer(model)
		for _ in range(request.max_tokens):
			step = pick(writer.logits(tokens), request, tokens, dice)
			if step[0] == stop:
				return
			tokens.append(step[0])
			yield step

	return steps()


def _hub(name: str, device: str) -> Answerer:
	"""공개 모델 · SFT 어댑터를 불러요. 질문마다 대화 틀에 맞춰 답을 써요 (KV 캐시로)."""
	from heimdall.lm.evaluate import load_chat_model

	model, tokenizer = load_chat_model(name, device)
	ends = model.generation_config.eos_token_id
	extra = ends if isinstance(ends, list) else [ends]
	stops = {token for token in [tokenizer.eos_token_id, *extra] if isinstance(token, int)}

	def decode(ids: list[int]) -> str:
		return str(tokenizer.decode(ids, skip_special_tokens=True))

	def answer(request: ChatRequest) -> tuple[Iterator[Step], Callable[[list[int]], str]]:
		tokens, images = _prompt(name, model, tokenizer, request)
		images = {key: value.to(device) for key, value in images.items()}
		return _reply(model, tokens, images, stops, request), decode

	return answer


def _reply(
	model: PreTrainedModel | PeftModel,
	tokens: list[int],
	images: dict[str, Tensor],
	stops: set[int],
	request: ChatRequest,
) -> Iterator[Step]:
	"""대화 틀을 입힌 질문 뒤에 답을 써요. 이미지 값은 첫 계산에만 넣어요."""
	device = model.device

	def steps() -> Iterator[Step]:
		dice = torch.Generator().manual_seed(_seed(request))
		feed, cache, first = tokens, None, images
		for _ in range(request.max_tokens):
			with torch.no_grad():
				out = model(
					input_ids=torch.tensor([feed], device=device),
					cache=cache,
					use_cache=True,
					**first,
				)
			cache = out.cache
			step = pick(out.logits[0, -1], request, tokens, dice)
			if step[0] in stops:
				return
			tokens.append(step[0])
			# 이미지 값은 첫 계산에만 넣어요. 그 뒤는 KV 캐시에 있어요
			feed, first = [step[0]], {}
			yield step

	return steps()


def _prompt(
	name: str,
	model: PreTrainedModel | PeftModel,
	tokenizer: PreTrainedTokenizerBase,
	request: ChatRequest,
) -> tuple[list[int], dict[str, Tensor]]:
	"""대화 틀을 입힌 질문 토큰과, 첫 계산에만 넣을 이미지 값이에요 (이미지가 없으면 비어요).

	Raises:
		ValueError: 이미지를 못 보는 모델에 이미지를 붙였을 때.
	"""
	from heimdall.lm.sft import render

	messages = [m.model_dump(exclude={'image'}) for m in request.messages]
	if not any(m.image for m in request.messages):
		start = tokenizer(render(tokenizer, messages, prompt=True), add_special_tokens=False)
		return list(start['input_ids']), {}
	if not hasattr(model.config, 'vision_config'):
		raise ValueError('이 모델은 이미지를 못 봐요. 이미지 학습(VLM) 모델을 골라요')
	from heimdall.lm.vlm import Vision, pictured

	vision = Vision(name, tokenizer, _pixels(name))
	messages, files = pictured(
		[m.model_dump() for m in request.messages],
		lambda image: io.BytesIO(base64.b64decode(image, validate=True)),
	)
	pixels = vision.pixels(files)
	ids = vision.ids(vision.text(messages, pixels['image_grid_thw'], prompt=True))
	marks = (torch.tensor([ids]) == vision.pad).long()
	return ids, {**pixels, 'mm_token_type_ids': marks}


def _pixels(name: str) -> int:
	"""이미지 한 장 최대 화소예요. 학습한 run 이면 그 config.yaml 의 image_pixels 를 따라요."""
	from heimdall.lm.vlm import IMAGE_PIXELS

	# run 폴더는 <실험>/runs/seed-N/final 이나 그 아래 체크포인트라서 위로 몇 칸만 찾아요
	for folder in list(Path(name).parents)[:4]:
		config = folder / 'config.yaml'
		if config.is_file():
			written = yaml.safe_load(config.read_text(encoding='utf-8')) or {}
			return int(written.get('image_pixels') or IMAGE_PIXELS)
	return IMAGE_PIXELS


def _seed(request: ChatRequest) -> int:
	"""뽑기 시드예요. 비면 시각으로 정해서 "다시 생성" 마다 다른 답이 나와요."""
	return request.seed if request.seed is not None else time.time_ns() % 2**31


def _is_scratch(model: str) -> bool:
	"""처음부터 학습한 GPT 폴더인지예요 (Hugging Face 설정에는 model_type 이 있어요)."""
	config = Path(model) / 'config.json'
	if not (Path(model) / 'tokenizer.json').exists() or not config.exists():
		return False
	return 'model_type' not in json.loads(config.read_text(encoding='utf-8'))


def chat(model: str, request: ChatRequest, device: str | None = None) -> Iterator[dict]:
	"""답을 써요. 글 조각마다 한 번, 끝나면 요약을 한 번 내요.

	한 글자가 토큰 여러 개로 나뉘면(바이트 단위 BPE) 글자가 다 모일 때까지 묶어서 내고,
	확률은 그중 가장 낮은 것을 써요.

	Args:
		model: Hugging Face 이름 · 모델 폴더 · SFT 어댑터 폴더 · 처음부터 학습한 GPT 폴더.
		request: 대화와 뽑기 설정.
		device: cuda · mps · cpu. 비면 가장 빠른 장치예요.

	Yields:
		{"token": 글 조각, "p": 확률, "top": [[후보 글, 확률] …]} … 그리고
		{"text", "tokens", "seconds", "tok_s", "load_s", "device"}.
		seconds 는 모델을 불러온 뒤부터예요.
	"""
	device = device or accelerator()
	loading = time.perf_counter()
	answerer = load(model, device)
	yield from answer(answerer, request, device, time.perf_counter() - loading)


def load(model: str, device: str) -> Answerer:
	"""모델을 한 번 불러 둬요. 돌려준 것으로 질문마다 answer 를 불러요.

	Args:
		model: Hugging Face 이름 · 모델 폴더 · SFT 어댑터 폴더 · 처음부터 학습한 GPT 폴더.
		device: cuda · mps · cpu.
	"""
	return _scratch(Path(model), device) if _is_scratch(model) else _hub(model, device)


def answer(answerer: Answerer, request: ChatRequest, device: str, load_s: float) -> Iterator[dict]:
	"""불러 둔 모델로 답을 써요. 글 조각마다 한 번, 끝나면 요약을 한 번 내요 (chat 과 같아요).

	Args:
		answerer: load 가 돌려준 것.
		request: 대화와 뽑기 설정.
		device: 요약에 적을 장치.
		load_s: 요약에 적을 불러온 시간 (불러 둔 모델이면 0).
	"""
	loading = time.perf_counter() - load_s
	steps, decode = answerer(request)
	began = time.perf_counter()
	written: list[int] = []
	text, held = '', []
	for step in steps:
		written.append(step[0])
		held.append(step)
		full = decode(written)
		if full.endswith('\ufffd'):
			continue
		top = [[decode([token]), round(p, 4)] for token, p in held[0][2]]
		yield {'token': full[len(text) :], 'p': round(min(s[1] for s in held), 4), 'top': top}
		text, held = full, []
	seconds = time.perf_counter() - began
	yield {
		'text': text,
		'tokens': len(written),
		'seconds': round(seconds, 2),
		'tok_s': round(len(written) / max(seconds, 1e-6), 1),
		'load_s': round(began - loading, 2),
		'device': device,
	}
