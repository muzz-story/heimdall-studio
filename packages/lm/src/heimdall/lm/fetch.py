"""Hugging Face 공개 데이터셋에서 줄을 받아 jsonl 하나로 써요.

형식 알아보기 · 열 고르기는 check 가 해요. 이미지 열(Hugging Face Image: bytes · path)은
<out 이름>-images/ 에 파일로 풀고 그 자리에 데이터 폴더 기준 경로를 넣어요 (VLM 학습용).

datasets 라이브러리 없이 저장소의 parquet · jsonl · json 파일을 바로 받아요. split 이름(train 등)이
경로에 들어간 파일만 앞에서부터 읽고, limit 줄을 채우면 멈춰요.
"""

import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from heimdall.core.config import data_path
from heimdall.lm.formats import read_records

READABLE = ('.parquet', '.jsonl', '.json')
"""읽을 수 있는 데이터 파일."""


def pick_files(files: list[str], split: str, subset: str | None) -> list[str]:
	"""저장소 파일 중에서 읽을 데이터 파일이에요 (이름 순).

	Args:
		files: 저장소의 모든 파일 경로.
		split: 나눔 이름 (train · test …). 파일 이름이나 폴더 이름에 들어 있어야 해요.
		subset: 설정(config) 이름. 정하면 그 이름이 경로에 든 파일만 봐요.
	"""
	data = [
		path for path in files if path.endswith(READABLE) and not Path(path).name.startswith('.')
	]
	if subset:
		data = [path for path in data if subset in Path(path).parts]
	return sorted(path for path in data if split in Path(path).stem or split in Path(path).parts)


def _rows(path: Path, limit: int) -> list[dict]:
	"""파일 하나에서 limit 줄까지예요."""
	if path.suffix == '.parquet':
		table = pq.ParquetFile(path)
		rows: list[dict] = []
		for batch in table.iter_batches(batch_size=1000):
			rows.extend(batch.to_pylist())
			if len(rows) >= limit:
				break
		return rows[:limit]
	return read_records(path)[:limit]


def save_images(rows: list[dict], folder: Path) -> int:
	"""줄마다 이미지 값(bytes 가 든 객체)을 folder 에 파일로 쓰고 경로로 바꿔요.

	Returns:
		쓴 이미지 수.
	"""
	count = 0
	for number, row in enumerate(rows):
		for key, value in row.items():
			if _is_image(value):
				row[key] = _write_image(value, folder / f'{number:06d}-{key}')
				count += 1
			elif isinstance(value, list) and value and all(map(_is_image, value)):
				# 이미지 목록 열은 장마다 풀어 경로 목록으로 (학습 데이터로 바꿀 때 첫 장을 써요)
				row[key] = [
					_write_image(item, folder / f'{number:06d}-{key}-{index}')
					for index, item in enumerate(value)
				]
				count += len(value)
	return count


def _is_image(value: object) -> bool:
	"""datasets 의 이미지 값(bytes 가 든 객체)인지예요."""
	return isinstance(value, dict) and isinstance(value.get('bytes'), bytes)


def _write_image(value: dict, stem: Path) -> str:
	"""이미지 값 하나를 파일로 쓰고 데이터 폴더 기준 경로를 돌려줘요."""
	file = stem.with_name(stem.name + (Path(str(value.get('path') or '')).suffix or '.png'))
	file.parent.mkdir(parents=True, exist_ok=True)
	file.write_bytes(value['bytes'])
	return str(file.relative_to(data_path('.')))


def fetch(repo: str, out: Path, split: str, subset: str | None, limit: int) -> dict[str, object]:
	"""데이터셋 줄을 받아 out 에 jsonl 로 써요. 있는 파일이면 멈춰요.

	Args:
		repo: 데이터셋 저장소 (예: CarrotAI/ko-instruction-dataset).
		out: 만들 jsonl.
		split: 나눔 이름.
		subset: 설정 이름 (비면 전부).
		limit: 최대 줄 수.

	Returns:
		만든 파일 · 줄 수 · 읽은 저장소 파일들.

	Raises:
		FileExistsError: out 이 이미 있을 때.
		ValueError: 읽을 데이터 파일이 없을 때.
	"""
	if out.exists():
		raise FileExistsError(f'{out.name} 이 이미 있어요. 다른 이름으로 받아요')
	files = pick_files(HfApi().list_repo_files(repo, repo_type='dataset'), split, subset)
	if not files:
		raise ValueError(f'{repo} 에 {split} 데이터 파일(.parquet · .jsonl · .json)이 없어요')
	rows: list[dict] = []
	used = []
	for name in files:
		local = Path(hf_hub_download(repo, name, repo_type='dataset'))
		rows.extend(_rows(local, limit - len(rows)))
		used.append(name)
		print(json.dumps({'step': len(rows), 'of': limit}), flush=True)
		if len(rows) >= limit:
			break
	out.parent.mkdir(parents=True, exist_ok=True)
	images = save_images(rows, out.with_name(f'{out.stem}-images'))
	lines = [json.dumps(row, ensure_ascii=False, default=str) for row in rows]
	out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
	return {'done': str(out), 'rows': len(rows), 'images': images, 'files': used}
