"""SFT 결과를 쓸 곳에 맞는 모양으로 내보내요: 어댑터만 · 병합 모델 · GGUF.

GGUF 는 llama.cpp 의 변환 스크립트(convert_hf_to_gguf.py)와, K 양자화(Q4_K_M · Q5_K_M)면
llama-quantize 도 필요해요. llama.cpp 폴더는 HEIMDALL_LLAMA_CPP 나 데이터 폴더 tools/llama.cpp 예요.
베이스 모델의 라이선스 파일을 같이 넣어요.

이미지 학습(VLM, Qwen VL) 모델은 비전 인코더째 합치고, 베이스의 이미지 처리 설정을 같이 넣어요.
GGUF 는 언어 모델 한 파일 + 비전 쪽 mmproj-F16.gguf 두 파일이에요 (llama-server --mmproj).

처음부터 학습한 GPT 는 Llama · Qwen3 · GPT2 표준 모델 폴더로 바꿔서 병합 모델처럼
내보내요 (standard.py).
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Final, Literal

import peft
import torch
from huggingface_hub import snapshot_download
from transformers import (
	AutoConfig,
	AutoModelForCausalLM,
	AutoModelForImageTextToText,
	AutoTokenizer,
)

from heimdall.core.config import data_path
from heimdall.lm.standard import is_gpt, to_standard

Format = Literal['adapter', 'merged', 'gguf']
Quant = Literal['Q4_K_M', 'Q5_K_M', 'Q8_0', 'F16']

DIRECT: Final[dict[str, str]] = {'Q8_0': 'q8_0', 'F16': 'f16'}
"""변환 스크립트가 바로 만드는 양자화. 나머지는 f16 을 만든 뒤 llama-quantize 로 줄여요."""

CLONE: Final = 'git clone --depth 1 https://github.com/ggml-org/llama.cpp'

PROCESSOR_FILES: Final = (
	'preprocessor_config.json',
	'video_preprocessor_config.json',
	'chat_template.json',
	'chat_template.jinja',
)
"""VLM 베이스에서 병합 모델로 옮기는 이미지 처리 · 대화 틀 파일 (vLLM · llama.cpp 가 읽어요)."""

MMPROJ: Final = 'mmproj-F16.gguf'

GPT2_PRE: Final = """
import runpy, sys
from pathlib import Path
script = sys.argv.pop(1)
sys.argv[0] = script
sys.path.insert(0, str(Path(script).parent))
from conversion import TextModel
TextModel.get_vocab_base_pre = lambda self, tokenizer: 'gpt-2'
runpy.run_path(script, run_name='__main__')
"""
"""직접 학습한 토크나이저로 변환 스크립트를 돌리는 코드예요.

스크립트는 아는 토크나이저 목록(해시)에 없으면 멈춰요. 우리 토크나이저는 GPT-2 와 같은 바이트 BPE
쪼개기라 llama.cpp 의 gpt-2 쪼개기로 알려줘요.
shortcut: 한글 자모 합치기(NFC)는 GGUF 에 안 들어가요, 자모로 풀린 글을 넣는 곳이 생기면 고쳐요.
"""
"""VLM GGUF 의 비전 쪽 파일 이름. 작아서(수백 MB) 양자화하지 않아요."""


def llama_cpp() -> Path:
	"""llama.cpp 폴더예요.

	Returns:
		convert_hf_to_gguf.py 가 있는 폴더.

	Raises:
		FileNotFoundError: 폴더가 없을 때 (받는 명령을 알려줘요).
	"""
	folder = Path(os.environ.get('HEIMDALL_LLAMA_CPP') or data_path('tools/llama.cpp'))
	if not (folder / 'convert_hf_to_gguf.py').exists():
		raise FileNotFoundError(
			f'{folder} 에 llama.cpp 가 없어요. `{CLONE} {folder}` 로 받거나 '
			'HEIMDALL_LLAMA_CPP 를 정해요'
		)
	return folder


def _quantize_tool(folder: Path) -> str:
	"""llama-quantize 실행 파일이에요. llama.cpp 폴더에서 빌드한 것 → PATH 순서로 찾아요.

	Raises:
		FileNotFoundError: 없을 때 (빌드 명령을 알려줘요).
	"""
	built = folder / 'build' / 'bin' / 'llama-quantize'
	found = str(built) if built.exists() else shutil.which('llama-quantize')
	if not found:
		raise FileNotFoundError(
			f'llama-quantize 가 없어요. {folder} 에서 `cmake -B build && cmake --build build '
			'--target llama-quantize -j` 로 빌드해요 (cmake · C++ 컴파일러 필요). '
			'Q8_0 은 없어도 돼요'
		)
	return found


def _copy_license(base: str, out: Path) -> None:
	"""베이스 모델의 LICENSE 파일을 같이 넣어요. 모델이 라이선스를 따라가야 해서요."""
	folder = (
		Path(base)
		if Path(base).is_dir()
		else Path(snapshot_download(base, allow_patterns=['LICENSE*']))
	)
	for license_file in folder.glob('LICENSE*'):
		shutil.copyfile(license_file, out / license_file.name)


def is_full(folder: Path) -> bool:
	"""전체 파인튜닝 결과(어댑터 없이 모델 전체)인지예요."""
	return not (folder / 'adapter_config.json').exists()


def _is_vision(base: str) -> bool:
	"""베이스가 이미지를 보는 모델(VLM)인지예요."""
	return hasattr(AutoConfig.from_pretrained(base), 'vision_config')


def _copy_processor(base: str, out: Path) -> None:
	"""VLM 베이스의 이미지 처리 · 대화 틀 파일을 병합 모델에 넣어요 (이미 있으면 그대로)."""
	folder = (
		Path(base)
		if Path(base).is_dir()
		else Path(snapshot_download(base, allow_patterns=list(PROCESSOR_FILES)))
	)
	for name in PROCESSOR_FILES:
		if (folder / name).exists() and not (out / name).exists():
			shutil.copyfile(folder / name, out / name)


def merge(adapter: Path, out: Path) -> Path:
	"""어댑터를 베이스 가중치에 합쳐 모델 폴더로 저장해요 (Transformers · vLLM 이 바로 읽어요).

	Args:
		adapter: SFT final/ 이나 체크포인트 폴더.
		out: 저장할 폴더.

	Returns:
		out.
	"""
	full = is_full(adapter)
	if full:
		base = (adapter / 'base.txt').read_text(encoding='utf-8').strip()
	else:
		base = str(peft.PeftConfig.from_pretrained(str(adapter)).base_model_name_or_path)
	vision = _is_vision(base)
	auto = AutoModelForImageTextToText if vision else AutoModelForCausalLM
	if full:
		# 전체 파인튜닝은 32bit 로 학습해서, 병합 모델과 같게 16bit 로 줄여 저장해요
		merged = auto.from_pretrained(str(adapter), dtype=torch.bfloat16)
	else:
		# 베이스가 저장된 정밀도(Qwen3 는 bf16) 그대로 합쳐서 크기가 늘지 않게 해요
		model = auto.from_pretrained(base, dtype='auto')
		merged = peft.PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
	merged.save_pretrained(out)
	AutoTokenizer.from_pretrained(str(adapter)).save_pretrained(out)
	if vision:
		_copy_processor(base, out)
	_copy_license(base, out)
	return out


def _gguf(merged: Path, out: Path, quant: Quant, gpt: bool = False) -> Path:
	"""병합 모델 폴더를 GGUF 한 파일로 바꿔요.

	Args:
		merged: merge · to_standard 가 만든 폴더.
		out: GGUF · LICENSE 를 둘 폴더.
		quant: 양자화.
		gpt: 처음부터 학습한 GPT 라 우리 토크나이저예요.

	Returns:
		만든 GGUF 파일.
	"""
	folder = llama_cpp()
	target = out / f'model-{quant}.gguf'
	first = target if quant in DIRECT else out / 'model-F16.gguf'
	runner = ['-c', GPT2_PRE] if gpt else []
	convert = [sys.executable, *runner, str(folder / 'convert_hf_to_gguf.py'), str(merged)]
	options = ['--outfile', str(first), '--outtype', DIRECT.get(quant, 'f16')]
	subprocess.run([*convert, *options], check=True, stdout=sys.stderr)
	if (merged / PROCESSOR_FILES[0]).exists():
		# 이미지를 보는 모델은 비전 쪽을 따로 한 파일로 (llama-server --mmproj)
		vision = ['--mmproj', '--outfile', str(out / MMPROJ), '--outtype', 'f16']
		subprocess.run([*convert, *vision], check=True, stdout=sys.stderr)
	if first != target:
		subprocess.run(
			[_quantize_tool(folder), str(first), str(target), quant], check=True, stdout=sys.stderr
		)
		first.unlink()
	for license_file in merged.glob('LICENSE*'):
		shutil.copyfile(license_file, out / license_file.name)
	return target


def export(adapter: Path, out: Path, kind: Format, quant: Quant = 'Q4_K_M') -> Path:
	"""SFT · 처음부터 학습한 GPT 결과를 내보내요.

	Args:
		adapter: SFT · GPT 의 final/ 이나 체크포인트 폴더.
		out: 만들 폴더 (있으면 멈춰요).
		kind: adapter = 어댑터만 (수십 MB) · merged = 16bit 병합 모델 · gguf = 양자화한 한 파일.
		quant: gguf 일 때 양자화.

	Returns:
		만든 폴더 (gguf 면 GGUF 파일).

	Raises:
		FileExistsError: out 이 이미 있을 때.
		ValueError: 어댑터가 없는 결과(전체 파인튜닝 · GPT)를 어댑터로 내보낼 때.
	"""
	if out.exists():
		raise FileExistsError(f'{out} 이 이미 있어요. 다른 이름으로 내보내요')
	gpt = is_gpt(adapter)
	if kind == 'adapter' and (gpt or is_full(adapter)):
		raise ValueError(
			'전체 파인튜닝 · 처음부터 학습한 GPT 는 어댑터가 없어요. merged · gguf 로 내보내요'
		)
	if kind == 'adapter':
		shutil.copytree(adapter, out, ignore=shutil.ignore_patterns('trainer.pt'))
		return out
	build = to_standard if gpt else merge
	if kind == 'merged':
		return build(adapter, out)
	out.mkdir(parents=True)
	try:
		# 병합 모델(약 1.2GB)은 GGUF 를 만든 뒤 필요 없어서 같은 디스크의 임시 폴더에 둬요
		with tempfile.TemporaryDirectory(dir=out.parent) as work:
			return _gguf(build(adapter, Path(work) / 'merged'), out, quant, gpt)
	except BaseException:
		shutil.rmtree(out, ignore_errors=True)
		raise
