"""heimdall-lm 명령: 학습 · 평가 · 내보내기 · 채팅 · 데이터 살펴보기 · 받기 · 레시피.

tokenizer · dataset · corpus · pretrain · sft · eval · export · chat · check · pieces · fetch ·
recipe · pairs.

결과는 표준 출력 마지막 줄에 JSON 하나로 내보내요. 실패하면 {"error": ...} 를 내고 1 로 끝나요.
말뭉치 · 토크나이저 · 데이터셋 경로는 데이터 폴더 기준이에요 (절대 경로도 돼요).
"""

import argparse
import json
import sys
import traceback
from pathlib import Path

from heimdall.core.config import data_path
from heimdall.lm import __version__

# 무거운 라이브러리(torch 등)는 명령을 고른 뒤에 불러서 --help 가 바로 뜨게 해요


def _tokenizer(args: argparse.Namespace) -> object:
	"""말뭉치로 BPE 토크나이저를 학습하고 파일 경로와 어휘 크기를 돌려줘요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값.
	"""
	from heimdall.lm.corpus import train_tokenizer

	out = data_path(args.out)
	return {
		'done': str(out),
		'vocab_size': train_tokenizer(data_path(args.corpus), out, args.vocab_size),
	}


def _dataset(args: argparse.Namespace) -> object:
	"""말뭉치를 토큰 번호로 바꾼 데이터셋 폴더를 만들고 크기를 돌려줘요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값.
	"""
	from heimdall.lm.corpus import build_dataset

	out = data_path(args.out)
	info = build_dataset(data_path(args.corpus), data_path(args.tokenizer), out)
	return {'done': str(out), **info}


def _stage(step: int, stage: str) -> None:
	"""말뭉치 만들기 진행 줄이에요 (워커가 step · of 를 진행률로 읽어요)."""
	print(json.dumps({'step': step, 'of': 3, 'stage': stage}), flush=True)


def _corpus(args: argparse.Namespace) -> object:
	"""말뭉치를 정리하고 (이미 정리했으면 그대로) 토크나이저 · 토큰 데이터셋을 만들어요.

	정리한 글은 lm/clean/<이름>.parquet, 토크나이저는 lm/tokenizers/<이름>-<어휘>.json, 데이터셋은
	lm/datasets/<이름>-<어휘>/ 예요. 같은 이름으로 어휘 크기만 바꿔 다시 부르면 정리는 건너뛰어요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값 (데이터 폴더 기준 경로 · 정리 보고서 · 데이터셋 크기).

	Raises:
		FileExistsError: 같은 어휘 크기의 데이터셋이 이미 있을 때.
	"""
	from heimdall.lm.corpus import CleanOptions, build_dataset, clean_corpus, train_tokenizer

	size = f'{args.vocab_size // 1000}k' if args.vocab_size % 1000 == 0 else str(args.vocab_size)
	clean = data_path(f'lm/clean/{args.name}.parquet')
	tokenizer = data_path(f'lm/tokenizers/{args.name}-{size}.json')
	dataset = data_path(f'lm/datasets/{args.name}-{size}')
	if dataset.exists():
		raise FileExistsError(f'{dataset} 가 이미 있어요. 다른 어휘 크기나 이름으로 만들어요')
	report_file = clean.with_suffix('.json')
	_stage(1, 'clean')
	if clean.exists():
		report = json.loads(report_file.read_text(encoding='utf-8'))
	else:
		options = CleanOptions(
			not args.keep_duplicates, not args.keep_noise, not args.any_language, args.min_chars
		)
		report = clean_corpus(data_path(args.source), clean, options)
		report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
	_stage(2, 'tokenizer')
	train_tokenizer(clean, tokenizer, args.vocab_size)
	_stage(3, 'dataset')
	info = build_dataset(clean, tokenizer, dataset)
	root = data_path('.')
	return {
		'done': str(dataset.relative_to(root)),
		'tokenizer': str(tokenizer.relative_to(root)),
		'clean': {key: value for key, value in report.items() if key != 'samples'},
		**info,
	}


def _pairs(args: argparse.Namespace) -> object:
	"""대화 파일의 질문에 로컬 모델 둘이 각각 답한 선호 쌍 후보를 써요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값.
	"""
	from heimdall.lm.recipe import pairs

	models = [str(data_path(m)) if data_path(m).exists() else m for m in args.models]
	return pairs(data_path(args.chats), data_path(args.out), models, args.limit, args.tokens) | {
		'models': args.models
	}


def _pretrain(args: argparse.Namespace) -> object:
	"""처음부터 학습하고 final 폴더를 돌려줘요. 결과는 <config 폴더>/runs/seed-N/ 에 생겨요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값.
	"""
	from heimdall.lm.config import PretrainConfig, load_config
	from heimdall.lm.pretrain import pretrain

	folder = args.config.parent / 'runs' / f'seed-{args.seed}'
	return {
		'done': str(
			pretrain(load_config(args.config, PretrainConfig), folder, args.seed, args.resume)
		)
	}


def _sft(args: argparse.Namespace) -> object:
	"""공개 모델을 대화로 다듬고 final(어댑터)을 돌려줘요. 결과는 <config 폴더>/runs/seed-N/.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값.
	"""
	from heimdall.lm.config import SftConfig, load_config
	from heimdall.lm.sft import sft

	folder = args.config.parent / 'runs' / f'seed-{args.seed}'
	return {'done': str(sft(load_config(args.config, SftConfig), folder, args.seed, args.resume))}


def _eval(args: argparse.Namespace) -> object:
	"""평가 대화로 모델을 채점해요. --out 이 있으면 결과를 그 파일에도 저장해요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값.
	"""
	from heimdall.lm.evaluate import evaluate

	model = str(data_path(args.model)) if data_path(args.model).exists() else args.model
	result = evaluate(model, data_path(args.data), args.answers)
	if args.out:
		text = json.dumps(result, indent=2, ensure_ascii=False)
		data_path(args.out).write_text(text, encoding='utf-8')
	return result


def _export(args: argparse.Namespace) -> object:
	"""SFT · GPT 결과를 어댑터 · 병합 모델 · GGUF 로 내보내요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값.
	"""
	from heimdall.lm.export import export

	out = export(data_path(args.adapter), data_path(args.out), args.format, args.quant)
	return {
		'done': str(out),
		'bytes': sum(f.stat().st_size for f in [out, *out.rglob('*')] if f.is_file()),
	}


def _chat(args: argparse.Namespace) -> object:
	"""표준 입력의 대화(ChatRequest JSON)에 답을 써요. 글 조각마다 한 줄씩 내고 요약을 돌려줘요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값 (글 전체 · 토큰 수 · 시간).
	"""
	from heimdall.lm.chat import ChatRequest, chat

	model = str(data_path(args.model)) if data_path(args.model).exists() else args.model
	request = ChatRequest.model_validate_json(sys.stdin.read())
	summary: dict = {}
	for event in chat(model, request, None if args.device == 'auto' else args.device):
		if 'token' not in event:
			summary = event
			break
		print(json.dumps(event, ensure_ascii=False), flush=True)
	return summary


def _chat_serve(args: argparse.Namespace) -> object:
	"""모델을 한 번 불러 두고, 표준 입력 한 줄(ChatRequest JSON)마다 답을 써요.

	요청마다 글 조각을 한 줄씩, 끝에 요약(text …) 이나 {"error"} 한 줄을 내요. 입력이 닫히면 끝나요.
	스튜디오가 채팅 모델을 띄워 둘 때 써요 (요청마다 모델을 다시 부르지 않게).

	Args:
		args: 명령줄 인자.

	Returns:
		{"done": 답한 요청 수}.
	"""
	from heimdall.core.device import accelerator
	from heimdall.lm.chat import ChatRequest, answer, load

	model = str(data_path(args.model)) if data_path(args.model).exists() else args.model
	device = accelerator() if args.device == 'auto' else args.device
	answerer = load(model, device)
	print(json.dumps({'ready': True}), flush=True)
	count = 0
	for line in sys.stdin:
		try:
			request = ChatRequest.model_validate_json(line)
			for event in answer(answerer, request, device, 0.0):
				print(json.dumps(event, ensure_ascii=False), flush=True)
		# 요청 하나가 틀려도 (이미지 · 모양 · 메모리) 불러 둔 모델은 다음 요청에 답해요
		except (ValueError, LookupError, RuntimeError, OSError) as e:
			print(json.dumps({'error': f'{type(e).__name__}: {e}'}, ensure_ascii=False), flush=True)
		count += 1
	return {'done': count}


def _check(args: argparse.Namespace) -> object:
	"""대화 파일의 형식 · 개수 · 토큰 길이 · 잘리는 대화 · 모델이 보는 글을 돌려줘요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값.
	"""
	from heimdall.lm.datacheck import check

	base = str(data_path(args.base)) if data_path(args.base).exists() else args.base
	columns = json.loads(args.columns) if args.columns else None
	return check(data_path(args.data), base, args.context, args.format, columns)


def _pieces(args: argparse.Namespace) -> object:
	"""표준 입력의 글을 토크나이저마다 쪼갠 조각 · 토큰 수예요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값.
	"""
	from heimdall.lm.corpus import pieces

	text = sys.stdin.read()
	found = [str(data_path(name)) if name.endswith('.json') else name for name in args.tokenizers]
	pairs = zip(args.tokenizers, found, strict=True)
	return [pieces(path, text) | {'name': name} for name, path in pairs]


def _fetch(args: argparse.Namespace) -> object:
	"""Hugging Face 데이터셋 줄을 받아 jsonl 로 쓰고 경로 · 줄 수를 돌려줘요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값.
	"""
	from heimdall.lm.fetch import fetch

	return fetch(args.repo, data_path(args.out), args.split, args.subset, args.limit)


def _recipe(args: argparse.Namespace) -> object:
	"""문서로 대화 초안(질문 · 답 · 확률)을 만들고 초안 파일 · 수를 돌려줘요.

	Args:
		args: 명령줄 인자.

	Returns:
		표준 출력에 JSON 으로 낼 값.
	"""
	from heimdall.lm.recipe import recipe

	model = str(data_path(args.model)) if data_path(args.model).exists() else args.model
	docs = [data_path(doc) for doc in args.docs]
	return recipe(docs, data_path(args.out), model, args.chunk, args.per_chunk, args.lang)


def _parser() -> argparse.ArgumentParser:
	"""명령줄 인자 규칙을 만들어요.

	Returns:
		고른 명령의 함수가 handler 에 들어가는 파서.
	"""
	parser = argparse.ArgumentParser(prog='heimdall-lm', description=__doc__)
	parser.add_argument('--version', action='version', version=f'heimdall-lm {__version__}')
	commands = parser.add_subparsers(required=True)

	tokenizer = commands.add_parser('tokenizer', help='말뭉치로 BPE 토크나이저 학습')
	tokenizer.add_argument('corpus', type=Path, help='.txt · .parquet(text 열) 파일이나 폴더')
	tokenizer.add_argument('out', type=Path, help='저장할 tokenizer.json')
	tokenizer.add_argument('--vocab-size', type=int, default=32000)
	tokenizer.set_defaults(handler=_tokenizer)

	dataset = commands.add_parser('dataset', help='말뭉치를 토큰 번호로 바꿔 학습 · 검증 나누기')
	dataset.add_argument('corpus', type=Path, help='.txt · .parquet(text 열) 파일이나 폴더')
	dataset.add_argument('tokenizer', type=Path, help='tokenizer 명령이 만든 파일')
	dataset.add_argument('out', type=Path, help='만들 폴더 (있으면 멈춰요)')
	dataset.set_defaults(handler=_dataset)

	corpus = commands.add_parser(
		'corpus', help='말뭉치 정리 → 토크나이저 → 토큰 데이터셋 (정리는 이름마다 한 번)'
	)
	corpus.add_argument(
		'source', type=Path, help='.txt · .md · .pdf · .docx · .parquet 파일이나 폴더'
	)
	corpus.add_argument('--name', required=True, help='정리한 말뭉치 이름')
	corpus.add_argument('--vocab-size', type=int, default=32000)
	corpus.add_argument('--keep-duplicates', action='store_true', help='같은 글도 남기기')
	corpus.add_argument('--keep-noise', action='store_true', help='위키 · HTML 잡음 남기기')
	corpus.add_argument('--any-language', action='store_true', help='한글이 적은 글도 남기기')
	corpus.add_argument('--min-chars', type=int, default=50, help='이보다 짧은 글은 버리기')
	corpus.set_defaults(handler=_corpus)

	pair = commands.add_parser(
		'pairs', help='질문마다 로컬 모델 둘의 답 (선호 쌍 후보, 사람이 골라요)'
	)
	pair.add_argument('chats', type=Path, help='대화 jsonl (첫 질문을 써요)')
	pair.add_argument('--models', nargs='+', required=True, help='답할 모델 둘 (이름 · 폴더)')
	pair.add_argument('--out', type=Path, required=True, help='만들 후보 jsonl')
	pair.add_argument('--limit', type=int, default=50, help='질문 수')
	pair.add_argument('--tokens', type=int, default=256, help='답마다 최대 토큰')
	pair.set_defaults(handler=_pairs)

	pretrain = commands.add_parser(
		'pretrain', help='작은 GPT 처음부터 학습 (결과: <config 폴더>/runs/seed-N/)'
	)
	pretrain.add_argument('config', type=Path)
	pretrain.add_argument('--seed', type=int, default=1)
	pretrain.add_argument('--resume', action='store_true', help='마지막 체크포인트에서 이어서 학습')
	pretrain.set_defaults(handler=_pretrain)

	sft = commands.add_parser(
		'sft',
		help='공개 모델을 대화 데이터로 다듬기 · LoRA/QLoRA (결과: <config 폴더>/runs/seed-N/)',
	)
	sft.add_argument('config', type=Path)
	sft.add_argument('--seed', type=int, default=1)
	sft.add_argument('--resume', action='store_true', help='마지막 체크포인트에서 이어서 학습')
	sft.set_defaults(handler=_sft)

	evaluate = commands.add_parser('eval', help='평가 대화로 perplexity · 답 채점')
	evaluate.add_argument('model', help='Hugging Face 이름 · 모델 폴더 · SFT 어댑터 폴더')
	evaluate.add_argument('data', type=Path, help='평가 대화 jsonl')
	evaluate.add_argument('--answers', type=int, default=20, help='답을 써 볼 질문 수')
	evaluate.add_argument('--out', type=Path, help='결과를 저장할 json')
	evaluate.set_defaults(handler=_eval)

	export = commands.add_parser(
		'export', help='SFT · GPT 결과를 어댑터 · 병합 모델 · GGUF 로 내보내기'
	)
	export.add_argument('adapter', type=Path, help='SFT · GPT final/ 이나 체크포인트 폴더')
	export.add_argument('out', type=Path, help='만들 폴더 (있으면 멈춰요)')
	export.add_argument('--format', choices=['adapter', 'merged', 'gguf'], default='gguf')
	export.add_argument('--quant', choices=['Q4_K_M', 'Q5_K_M', 'Q8_0', 'F16'], default='Q4_K_M')
	export.set_defaults(handler=_export)

	talk = commands.add_parser('chat', help='표준 입력의 대화에 답 쓰기 (글 조각 · 확률을 한 줄씩)')
	talk.add_argument('model', help='Hugging Face 이름 · 모델 폴더 · SFT 어댑터 · GPT final 폴더')
	talk.add_argument('--device', choices=['auto', 'cpu'], default='auto')
	talk.set_defaults(handler=_chat)

	held = commands.add_parser('chat-serve', help='모델을 불러 두고 표준 입력 한 줄마다 답 쓰기')
	held.add_argument('model', help='Hugging Face 이름 · 모델 폴더 · SFT 어댑터 · GPT final 폴더')
	held.add_argument('--device', choices=['auto', 'cpu'], default='auto')
	held.set_defaults(handler=_chat_serve)

	split = commands.add_parser('pieces', help='표준 입력의 글을 토크나이저마다 쪼개 보기')
	split.add_argument('tokenizers', nargs='+', help='tokenizer.json · Hugging Face 모델 이름')
	split.set_defaults(handler=_pieces)

	look = commands.add_parser('check', help='대화 파일 살펴보기 (형식 · 길이 · 모델이 보는 글)')
	look.add_argument('data', type=Path, help='대화 jsonl · json')
	look.add_argument('--base', default='Qwen/Qwen3-0.6B', help='대화 틀 · 토크나이저를 빌릴 모델')
	look.add_argument('--context', type=int, default=1024)
	look.add_argument(
		'--format', choices=['chatml', 'alpaca', 'sharegpt', 'columns'], help='비면 알아봐요'
	)
	look.add_argument(
		'--columns', help='columns 형식의 열: {"question": …, "answer": …, "system": …}'
	)
	look.set_defaults(handler=_check)

	hub = commands.add_parser('fetch', help='Hugging Face 데이터셋 줄을 jsonl 로 받기')
	hub.add_argument('repo', help='데이터셋 저장소 이름')
	hub.add_argument('out', type=Path, help='만들 jsonl (있으면 멈춰요)')
	hub.add_argument('--split', default='train')
	hub.add_argument('--subset', help='설정(config) 이름')
	hub.add_argument('--limit', type=int, default=5000)
	hub.set_defaults(handler=_fetch)

	draft = commands.add_parser(
		'recipe', help='문서로 대화 초안 만들기 (로컬 오픈 모델 · 사람이 검수)'
	)
	draft.add_argument('docs', type=Path, nargs='+', help='.txt · .md · .csv 문서')
	draft.add_argument('--out', type=Path, required=True, help='만들 초안 jsonl')
	draft.add_argument('--model', default='Qwen/Qwen3-1.7B', help='질문 · 답을 쓸 로컬 오픈 모델')
	draft.add_argument('--chunk', type=int, default=800, help='조각 글자 수')
	draft.add_argument('--per-chunk', type=int, default=2, help='조각마다 쓸 질문 수')
	draft.add_argument('--lang', choices=['ko', 'en'], default='ko', help='지시 언어')
	draft.set_defaults(handler=_recipe)
	return parser


def main() -> None:
	"""명령줄 진입점. 고른 명령을 실행하고 결과를 JSON 한 줄로 내보내요.

	Raises:
		SystemExit: 명령이 실패했을 때 (종료 코드 1).
	"""
	args = _parser().parse_args()
	try:
		result = args.handler(args)
	except Exception as e:  # CLI 진입점이라 모든 실패를 한 줄 JSON 으로 알려요
		traceback.print_exc()
		print(json.dumps({'error': f'{type(e).__name__}: {e}'}, ensure_ascii=False), flush=True)
		raise SystemExit(1) from e
	print(json.dumps(result, ensure_ascii=False), flush=True)
