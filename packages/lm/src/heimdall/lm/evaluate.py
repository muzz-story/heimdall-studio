"""대화 모델을 평가 대화로 채점해요: 답 토큰의 perplexity 와 질문마다 쓴 답.

베이스 모델(Hugging Face 이름 · 폴더)과 SFT 어댑터 폴더를 똑같이 받아서,
같은 평가셋으로 다듬기 전후를 비교할 수 있어요.
"""

import math
from pathlib import Path

import peft
import torch
from transformers import (
	AutoConfig,
	AutoModelForCausalLM,
	AutoModelForImageTextToText,
	AutoTokenizer,
	PreTrainedModel,
	PreTrainedTokenizerBase,
)

from heimdall.core.device import accelerator
from heimdall.lm.sft import IGNORE, answer_loss, encode, pad_id, read_chats, reply

BATCH = 4
"""perplexity 를 잴 때 한 번에 올릴 대화 수."""


def load_chat_model(
	name: str, device: str | None = None
) -> tuple[PreTrainedModel | peft.PeftModel, PreTrainedTokenizerBase]:
	"""대화 모델을 평가용(16bit)으로 불러와요. 어댑터 폴더면 베이스에 붙여서 불러요.

	이미지를 보는 모델(Qwen VL 등)은 비전 인코더까지 불러요 (config 에 vision_config 가 있어요).

	Args:
		name: Hugging Face 이름 · 모델 폴더 · SFT 어댑터 폴더(adapter_config.json 이 있는).
		device: 올릴 장치. 비면 가장 빠른 장치예요.

	Returns:
		(모델, 토크나이저).
	"""
	device = device or accelerator()
	dtype = torch.bfloat16 if device == 'cuda' else torch.float32
	adapter = Path(name) / 'adapter_config.json'
	base = (
		peft.PeftConfig.from_pretrained(name).base_model_name_or_path or name
		if adapter.exists()
		else name
	)
	vision = hasattr(AutoConfig.from_pretrained(base), 'vision_config')
	auto = AutoModelForImageTextToText if vision else AutoModelForCausalLM
	# transformers 의 to() 타입 정의가 장치 이름을 못 받는다고 잘못 적혀 있어요
	model = auto.from_pretrained(base, dtype=dtype).to(device)  # pyright: ignore[reportArgumentType]
	if adapter.exists():
		model = peft.PeftModel.from_pretrained(model, name)
	model.eval()
	return model, AutoTokenizer.from_pretrained(name)


def evaluate(name: str, data: Path, answers: int, context: int = 1024) -> dict[str, object]:
	"""평가 대화로 모델을 채점해요.

	Args:
		name: 모델 (load_chat_model 이 받는 것).
		data: 평가 대화 jsonl.
		answers: 답을 써 볼 질문 수 (앞에서부터). 질문은 대화의 마지막 user 말이에요.
		context: 대화 하나의 최대 토큰 수.

	Returns:
		대화 수 · 답 토큰 수 · 손실 · perplexity · 답 글 바이트 수 · bits per byte · 질문마다 정답과
		쓴 답. perplexity 는 토큰마다라 토크나이저가 다른 모델끼리는 bits per byte 로 견줘요.
	"""
	model, tokenizer = load_chat_model(name)
	chats = read_chats(data)
	examples = [example for chat in chats if (example := encode(tokenizer, chat, context))]
	device = accelerator()
	loss, tokens = answer_loss(model, examples, BATCH, pad_id(tokenizer), device)
	size = sum(
		len(str(tokenizer.decode([t for t in example.labels if t != IGNORE])).encode())
		for example in examples
	)
	written = []
	for chat in chats[:answers]:
		question = next((m['content'] for m in reversed(chat) if m.get('role') == 'user'), '')
		written.append(
			{
				'question': question,
				'reference': chat[-1]['content'],
				'answer': reply(model, tokenizer, question, 256),
			}
		)
	return {
		'model': name,
		'examples': len(examples),
		'tokens': tokens,
		'loss': round(loss, 4),
		'perplexity': round(math.exp(loss), 3),
		'bytes': size,
		'bits_per_byte': round(loss * tokens / math.log(2) / max(size, 1), 4),
		'answers': written,
	}
