"""말뭉치로 BPE 토크나이저를 학습하고, 글을 토큰 번호로 바꾼 데이터셋 폴더를 만들어요.

말뭉치는 .txt(파일 하나가 글 하나)와 .parquet(`text` 열의 한 줄이 글 하나)를 담은 폴더나 파일이에요.
정리(clean_corpus)는 문서 · 위키 덤프를 글로 나눠 잡음 · 중복 · 다른 언어를 걸러 parquet 으로 써요.
"""

import hashlib
import json
import re
import shutil
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Final, TypedDict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

END: Final = '<|endoftext|>'
"""글과 글 사이에 넣는 특수 토큰."""

MAX_VOCAB: Final = 65536
"""토큰 번호를 2바이트(uint16)로 저장해서 넘을 수 없는 어휘 크기."""

VAL_EVERY: Final = 100
"""글 100개 중 1개는 학습하지 않고 검증 손실을 재는 데 써요."""

SOURCES: Final = ('.txt', '.md', '.pdf', '.docx', '.parquet')
"""정리할 수 있는 말뭉치 파일."""

DOC_CHARS: Final = 2000
"""문서 파일을 나눌 글 하나의 글자 수 (문단을 자르지 않고 모아요)."""

NOISE: Final = (
	re.compile(r'<ref[^>]*/>|<ref[^>]*>.*?</ref>', re.S),
	re.compile(r'\[\[(?:분류|Category|파일|File|그림|Image):[^\]]*\]\]'),
	re.compile(r'<[^>]+>'),
)
"""지울 위키 · HTML 잡음: 각주 · 분류 · 파일 링크 · 태그."""

TEMPLATE: Final = re.compile(r'\{\{[^{}]*\}\}')
"""위키 틀 {{...}} (안쪽부터 지워요)."""

LINK: Final = re.compile(r'\[\[(?:[^\]|]*\|)?([^\]]*)\]\]')
"""위키 링크 [[대상|글]] 은 글만 남겨요."""

SAMPLES: Final = 3
"""정리 보고서에 남길 남긴 글 · 버린 글 예시 수."""


def documents(corpus: Path) -> Iterator[str]:
	"""말뭉치의 글을 하나씩 돌려줘요. 빈 글은 건너뛰어요.

	Args:
		corpus: .txt · .parquet 파일, 또는 그런 파일이 든 폴더 (하위 폴더까지).

	Yields:
		글 하나.

	Raises:
		FileNotFoundError: 읽을 파일이 없을 때.
	"""
	found = [corpus] if corpus.is_file() else sorted(corpus.rglob('*'))
	files = [path for path in found if path.suffix in ('.txt', '.parquet')]
	if not files:
		raise FileNotFoundError(f'{corpus} 에 .txt · .parquet 파일이 없어요')
	for path in files:
		texts = [path.read_text(encoding='utf-8')] if path.suffix == '.txt' else _column(path)
		yield from (text for text in texts if text and text.strip())


def _column(path: Path) -> Iterator[str]:
	"""parquet 파일의 text 열을 조금씩 읽어요. 큰 파일을 메모리에 다 올리지 않으려고요."""
	for batch in pq.ParquetFile(path).iter_batches(batch_size=1000, columns=['text']):
		yield from batch.column(0).to_pylist()


def train_tokenizer(corpus: Path, out: Path, vocab_size: int) -> int:
	"""말뭉치에서 자주 붙어 나오는 바이트를 합쳐 가며 BPE 토크나이저를 학습해요.

	Args:
		corpus: 말뭉치 파일이나 폴더.
		out: 저장할 tokenizer.json 경로.
		vocab_size: 만들 어휘 크기.

	Returns:
		실제 어휘 크기. 말뭉치가 작으면 vocab_size 보다 작아요.

	Raises:
		ValueError: 어휘 크기가 너무 클 때.
	"""
	if vocab_size > MAX_VOCAB:
		raise ValueError(f'어휘 크기는 {MAX_VOCAB:,} 까지 돼요: {vocab_size:,}')
	tokenizer = Tokenizer(models.BPE())
	# Mac 에서 만든 글은 한글이 자모로 풀려 있어서(NFD) 한 글자로 합쳐요
	tokenizer.normalizer = normalizers.NFC()
	tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
	tokenizer.decoder = decoders.ByteLevel()
	trainer = trainers.BpeTrainer(
		vocab_size=vocab_size,
		special_tokens=[END],
		# 말뭉치에 없던 글자도 바이트로 쪼개 쓸 수 있게 256개 바이트를 모두 넣어 둬요
		initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
		show_progress=False,
	)
	tokenizer.train_from_iterator(documents(corpus), trainer)
	out.parent.mkdir(parents=True, exist_ok=True)
	tokenizer.save(str(out))
	return tokenizer.get_vocab_size()


def load_tokenizer(file: Path) -> Tokenizer:
	"""tokenizer.json 을 불러와요.

	Args:
		file: train_tokenizer 가 만든 파일이나 데이터셋 폴더 안의 파일.

	Returns:
		토크나이저.

	Raises:
		FileNotFoundError: 파일이 없을 때. 라이브러리 오류에는 경로가 없어서 먼저 봐요.
	"""
	if not file.is_file():
		raise FileNotFoundError(f'토크나이저가 없어요: {file}')
	return Tokenizer.from_file(str(file))


class Pieces(TypedDict):
	"""토크나이저 하나가 쪼갠 결과: 이름 · 어휘 크기 · 토큰마다 글(바이트가 잘리면 �) · 수."""

	name: str
	vocab: int
	pieces: list[str]
	count: int


def pieces(name: str, text: str) -> Pieces:
	"""토크나이저 하나가 글을 어떻게 쪼개는지예요.

	Args:
		name: train_tokenizer 가 만든 .json 파일이나 Hugging Face 모델 이름 (토크나이저만 받아요).
		text: 쪼갤 글.

	Returns:
		쪼갠 결과.
	"""
	if name.endswith('.json'):
		tokenizer = load_tokenizer(Path(name))
		ids, vocab = tokenizer.encode(text).ids, tokenizer.get_vocab_size()
		decode = tokenizer.decode
	else:
		from transformers import AutoTokenizer

		auto = AutoTokenizer.from_pretrained(name)
		ids, vocab = auto(text, add_special_tokens=False)['input_ids'], len(auto)
		decode = auto.decode
	return {
		'name': name,
		'vocab': vocab,
		'pieces': [decode([token]) for token in ids],
		'count': len(ids),
	}


@dataclass(frozen=True)
class CleanOptions:
	"""말뭉치 정리 설정.

	Attributes:
		dedupe: 띄어쓰기만 다른 같은 글을 하나만 남겨요.
		noise: 위키 · HTML 잡음(틀 · 각주 · 분류 · 태그)을 지워요.
		korean: 글자 중 한글이 절반 이상인 글만 남겨요.
		min_chars: 이보다 짧은 글은 버려요 (잡음을 지운 뒤).
	"""

	dedupe: bool = True
	noise: bool = True
	korean: bool = True
	min_chars: int = 50


def _source_texts(source: Path) -> Iterator[str]:
	"""정리할 글들이에요: parquet 은 text 열 한 줄, 문서는 2,000자 안팎 조각마다 글 하나.

	Raises:
		FileNotFoundError: 정리할 파일이 없을 때.
	"""
	from heimdall.lm.recipe import (
		chunks,
		read_doc,
	)  # 문서 읽기만 빌려요 (pypdf · torch 는 여기서만)

	found = [source] if source.is_file() else sorted(source.rglob('*'))
	files = [path for path in found if path.suffix in SOURCES]
	if not files:
		raise FileNotFoundError(f'{source} 에 {" · ".join(SOURCES)} 파일이 없어요')
	for path in files:
		texts = _column(path) if path.suffix == '.parquet' else chunks(read_doc(path), DOC_CHARS)
		yield from (text for text in texts if text and text.strip())


def strip_noise(text: str) -> str:
	"""위키 · HTML 잡음을 지우고 링크는 글만 남겨요. 빈 줄은 하나로 줄여요."""
	for pattern in NOISE:
		text = pattern.sub('', text)
	while (stripped := TEMPLATE.sub('', text)) != text:
		text = stripped
	text = LINK.sub(r'\1', text)
	return re.sub(r'\n\s*\n+', '\n\n', text).strip()


def korean_share(text: str) -> float:
	"""글자(숫자 · 기호 빼고) 중 한글 음절의 몫이에요. 글자가 없으면 0."""
	letters = len(re.findall(r'[^\W\d_]', text))
	return len(re.findall(r'[가-힣]', text)) / letters if letters else 0.0


class _Cleaner:
	"""글을 하나씩 정리하며 까닭별 수 · 예시 · 본 글(중복 검사)을 모아요."""

	def __init__(self, options: CleanOptions) -> None:
		"""빈 집계로 시작해요."""
		self.options = options
		self.counts: dict[str, int] = dict.fromkeys(
			('documents', 'kept', 'short', 'language', 'duplicate', 'stripped', 'characters'), 0
		)
		self.samples: dict[str, list] = {'kept': [], 'dropped': []}
		self.seen: set[bytes] = set()

	def _reason(self, text: str) -> str | None:
		"""버릴 까닭이에요 (남기면 None). 남기면 본 글에 더해요."""
		if len(text) < self.options.min_chars:
			return 'short'
		if self.options.korean and korean_share(text) < 0.5:
			return 'language'
		key = hashlib.blake2b(' '.join(text.split()).encode(), digest_size=8).digest()
		if self.options.dedupe and key in self.seen:
			return 'duplicate'
		self.seen.add(key)
		return None

	def take(self, raw: str) -> str | None:
		"""정리한 글이에요. 버리면 None."""
		self.counts['documents'] += 1
		text = strip_noise(raw) if self.options.noise else raw.strip()
		self.counts['stripped'] += text != raw.strip()
		reason = self._reason(text)
		kind = 'dropped' if reason else 'kept'
		if len(self.samples[kind]) < SAMPLES:
			self.samples[kind].append(
				{'reason': reason, 'text': raw[:200]} if reason else text[:200]
			)
		self.counts[reason or 'kept'] += 1
		if reason:
			return None
		self.counts['characters'] += len(text)
		return text


def clean_corpus(source: Path, out: Path, options: CleanOptions) -> dict[str, object]:
	"""말뭉치를 정리해 parquet(text 열) 하나로 써요. 다 쓴 뒤 이름을 바꿔서 반쪽 파일이 남지 않아요.

	Args:
		source: 말뭉치 파일이나 폴더 (.txt · .md · .pdf · .docx · .parquet).
		out: 쓸 parquet 파일.
		options: 정리 설정.

	Returns:
		보고서: 글 수 · 남긴 수 · 까닭별 버린 수 · 잡음을 지운 글 수 · 글자 수 · 예시.
	"""
	cleaner = _Cleaner(options)
	draft = out.with_name(out.name + '.tmp')
	out.parent.mkdir(parents=True, exist_ok=True)
	schema = pa.schema([('text', pa.string())])
	with pq.ParquetWriter(draft, schema) as writer:
		for texts in _batches(_source_texts(source), 1000):
			kept = [text for text in map(cleaner.take, texts) if text is not None]
			writer.write_table(pa.table({'text': kept}, schema=schema))
	draft.rename(out)
	return {'source': str(source), **cleaner.counts, 'samples': cleaner.samples}


def _batches(texts: Iterable[str], size: int) -> Iterator[list[str]]:
	"""글을 size 개씩 묶어요 (itertools.batched 는 Python 3.12 부터예요)."""
	rest = iter(texts)
	while batch := list(islice(rest, size)):
		yield batch


def build_dataset(corpus: Path, tokenizer_file: Path, out: Path) -> dict[str, object]:
	"""말뭉치를 토큰 번호로 바꿔 학습 · 검증으로 나눈 폴더를 만들어요. 만든 뒤에는 고치지 않아요.

	폴더에는 train.bin · val.bin(uint16 번호가 이어진 파일) · tokenizer.json · info.json 이 있어요.

	Args:
		corpus: 말뭉치 파일이나 폴더.
		tokenizer_file: train_tokenizer 가 만든 tokenizer.json.
		out: 만들 폴더.

	Returns:
		info.json 내용: 말뭉치 · 어휘 크기 · 글 수 · 글자 수 · 토큰 수.

	Raises:
		FileExistsError: out 이 이미 있을 때.
		ValueError: 토크나이저가 heimdall-lm 것이 아니거나 어휘가 너무 클 때, 글이 하나뿐일 때.
	"""
	if out.exists():
		raise FileExistsError(f'{out} 가 이미 있어요. 데이터셋은 고치지 않고 새 이름으로 만들어요')
	tokenizer = load_tokenizer(tokenizer_file)
	end = tokenizer.token_to_id(END)
	vocab_size = tokenizer.get_vocab_size()
	if end is None or vocab_size > MAX_VOCAB:
		raise ValueError(f'{END} 토큰이 있고 어휘가 {MAX_VOCAB:,} 이하인 토크나이저만 써요')
	counts = {'documents': 0, 'characters': 0, 'train_tokens': 0, 'val_tokens': 0}
	# 도중에 멈춰도 반쪽 데이터셋이 남지 않게, 다 만든 뒤 이름을 바꿔요
	draft = out.with_name(out.name + '.tmp')
	shutil.rmtree(draft, ignore_errors=True)
	draft.mkdir(parents=True)
	with (draft / 'train.bin').open('wb') as train, (draft / 'val.bin').open('wb') as val:
		for texts in _batches(documents(corpus), 1000):
			for text, encoding in zip(texts, tokenizer.encode_batch(texts), strict=True):
				held_out = counts['documents'] % VAL_EVERY == 0
				ids = np.array([*encoding.ids, end], dtype=np.uint16)
				(val if held_out else train).write(ids.tobytes())
				counts['val_tokens' if held_out else 'train_tokens'] += len(ids)
				counts['documents'] += 1
				counts['characters'] += len(text)
	if counts['train_tokens'] == 0:
		shutil.rmtree(draft)
		# 첫 글은 늘 검증으로 가요. .txt 파일 하나는 글 하나라서 학습에 남는 게 없어요
		raise ValueError(
			f'글이 {counts["documents"]}개뿐이라 학습에 남는 토큰이 없어요.'
			' .txt 를 여러 파일로 나누거나 heimdall-lm corpus 로 정리해서 글을 나눠 주세요'
		)
	info = {'corpus': str(corpus), 'vocab_size': vocab_size, **counts}
	(draft / 'info.json').write_text(
		json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8'
	)
	shutil.copyfile(tokenizer_file, draft / 'tokenizer.json')
	draft.rename(out)
	return info


def load_tokens(file: Path, context: int) -> np.ndarray:
	"""토큰 파일을 메모리에 다 올리지 않고 열어요.

	Args:
		file: train.bin 이나 val.bin.
		context: 학습 조각 길이.

	Returns:
		토큰 번호 배열.

	Raises:
		ValueError: 조각 하나도 못 자를 만큼 짧을 때.
	"""
	# 빈 파일은 memmap 이 열지 못해서 크기를 먼저 봐요
	length = file.stat().st_size // 2
	if length <= context:
		raise ValueError(
			f'{file.name} 이 {length:,} 토큰이라 context {context} 조각을 못 잘라요. '
			'글을 더 넣거나 context 를 줄여요'
		)
	return np.memmap(file, dtype=np.uint16, mode='r')
