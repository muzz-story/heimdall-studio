"""직접 만든 GPT → Hugging Face 표준 모델 바꾸기 테스트 (CPU)."""

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from heimdall.lm.config import ModelConfig
from heimdall.lm.corpus import train_tokenizer
from heimdall.lm.model import Gpt, save_model
from heimdall.lm.standard import is_gpt, standard_of, to_standard

SIZE = {'layers': 2, 'd_model': 64, 'heads': 4, 'context': 32}
MODERN = {'rope': True, 'swiglu': True, 'rms_norm': True}
SHAPES = {
	'qwen3': {**MODERN, 'qk_norm': True, 'kv_heads': 2},
	'llama': {**MODERN, 'kv_heads': 2},
	'gpt2': {},
}


def _folder(tmp_path: Path, shape: dict[str, object]) -> tuple[Gpt, Path]:
	"""무작위 가중치 GPT 와 토크나이저를 final 폴더처럼 저장해요."""
	corpus = tmp_path / 'corpus.txt'
	corpus.write_text('가나다 라마바 사아자 abc def\n' * 50, encoding='utf-8')
	vocab = train_tokenizer(corpus, tmp_path / 'final' / 'tokenizer.json', 300)
	torch.manual_seed(0)
	model = Gpt(ModelConfig.model_validate({**SIZE, **shape}), vocab)
	# 처음 값(0.02)은 너무 작아 점수 차이가 안 보여서, 정규화 층까지 크게 흔들어 둬요
	with torch.no_grad():
		for weight in model.parameters():
			weight.normal_(0, 0.3)
	save_model(model, tmp_path / 'final')
	return model.eval(), tmp_path / 'final'


@pytest.mark.parametrize('kind', SHAPES)
def test_standard_model_gives_the_same_scores(tmp_path: Path, kind: str) -> None:
	"""바꾼 표준 모델이 같은 토큰에 우리 모델과 같은 점수를 내고, 토크나이저도 같이 읽혀요."""
	model, folder = _folder(tmp_path, SHAPES[kind])
	assert is_gpt(folder)
	out = to_standard(folder, tmp_path / 'hf')
	standard = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
	assert standard.config.model_type == kind
	tokens = torch.randint(0, model.vocab_size, (2, 32))
	with torch.no_grad():
		ours, theirs = model(tokens), standard(tokens).logits
	assert torch.allclose(ours, theirs, atol=1e-4), (ours - theirs).abs().max()
	tokenizer = AutoTokenizer.from_pretrained(out)
	assert tokenizer.decode(tokenizer('가나다 abc')['input_ids']) == '가나다 abc'
	assert tokenizer.eos_token_id == standard.config.eos_token_id


def test_switches_and_mixed_shapes_are_refused() -> None:
	"""표준 모델에 없는 기법 스위치나, 요즘 방식 · GPT-2 방식이 섞인 구조는 멈춰요."""
	with pytest.raises(ValueError, match='MoE'):
		standard_of(ModelConfig.model_validate({**MODERN, 'moe': {'experts': 4}}))
	with pytest.raises(ValueError, match='Gated Attention'):
		standard_of(ModelConfig.model_validate({**MODERN, 'gated_attention': True}))
	with pytest.raises(ValueError, match='다 켜거나'):
		standard_of(ModelConfig.model_validate({'rope': True}))
	with pytest.raises(ValueError, match='다 켜거나'):
		standard_of(ModelConfig.model_validate({'heads': 4, 'kv_heads': 2}))
