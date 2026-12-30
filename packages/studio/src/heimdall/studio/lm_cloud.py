"""LM 클라우드 학습: LM 실험 하나를 zip 으로 묶고, 결과는 STT 와 같은 result.tgz 가져오기로 받아요.

패키지 안의 data/ 는 데이터 폴더와 같은 모양이라, 클라우드에서도 `heimdall-lm sft|pretrain` 을
그대로 불러요 (`HEIMDALL_DATA_ROOT=data`). 넣는 것: heimdall-core · heimdall-lm 소스, 실험
config.yaml (경로는 데이터 폴더 기준으로 바꿔서), config 가 가리키는 대화 · 선호 쌍 · 문제 파일 ·
시작 어댑터 · 토큰 데이터셋, 이 PC 와 같은 버전 목록(requirements.lock), run.sh · README.md ·
pack.json.
키 · 다른 실험 · 데이터 폴더의 나머지는 넣지 않아요. 베이스 모델은 클라우드에서 허깅페이스로 받아요.
"""

import hashlib
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, NamedTuple

import yaml
from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

import heimdall.core
import heimdall.lm
from heimdall.core.config import data_path
from heimdall.core.i18n import t
from heimdall.studio.cloud import (
	PACK_FILE,
	RESULT_FILE,
	core_source,
	export_file,
	write_core,
	write_text,
)
from heimdall.studio.db import connect
from heimdall.studio.experiments import env_lock
from heimdall.studio.jobs import HUB_MODEL, LmCloudPackInput, enqueue, lm_experiment_dir
from heimdall.studio.lm_routes import PATHS

RUN_SH: Final = """#!/usr/bin/env bash
# Heimdall LM 클라우드 학습 · {name}: 설치 → 학습 → result.tgz
set -euo pipefail
cd "$(dirname "$0")"
export HEIMDALL_DATA_ROOT="$PWD/data"
CONFIG=data/{folder}/config.yaml
RUN=data/{folder}/runs/seed-{seed}

if ! command -v heimdall-lm > /dev/null; then
	python3 -m venv .venv
	. .venv/bin/activate
	pip install -c requirements.lock ./heimdall-core ./heimdall-lm
fi

if [ ! -d "$RUN/final" ]; then
	resume=()
	if compgen -G "$RUN/checkpoints/step-*" > /dev/null; then
		resume=(--resume)
	fi
	heimdall-lm {command} "$CONFIG" --seed {seed} "${{resume[@]}}"
fi

cp pack.json data/{result}
tar czf result.tgz -C data --exclude=checkpoints {result} {folder}/runs
echo "끝났어요. result.tgz 를 받아 LM 6단계 '클라우드로 보내기' 에 넣고, 인스턴스를 꺼 주세요"
"""
"""run.sh 틀. 중간에 끊겨도 다시 돌리면 마지막 체크포인트부터 이어가요."""

README: Final = """# Heimdall LM 클라우드 학습 패키지 · {name}

리눅스 + NVIDIA GPU + CUDA 서버에서 돌아가요. 이 PC 의 heimdall-lm 과 같은 코드 · 같은 버전이에요.

```bash
unzip {name}.zip -d {name} && cd {name}
nohup bash run.sh > run.log 2>&1 &
tail -f run.log
```

- `unzip` 이 없으면 `python3 -m zipfile -e {name}.zip {name}` 으로 풀어요.
- 진행은 한 줄씩 JSON 으로 나와요 (step · loss · eta_s · vram_gb).
- 끊기면 `bash run.sh` 를 다시 돌려요. 마지막 체크포인트부터 이어가요.
- 끝나면 `result.tgz` 를 내려받아 스튜디오 LM 6단계 "클라우드로 보내기" 화면에 넣어요.
- 그다음 **인스턴스를 꺼요**. 켜 두면 계속 과금돼요.
- 토큰 · 키는 들어 있지 않아요. 게이트 모델(Gemma · Llama)만 `export HF_TOKEN=...` 을 직접 입력해요.
"""
"""README.md 틀."""


class Part(NamedTuple):
	"""패키지에 넣는 데이터 하나 (설정 칸 하나).

	Attributes:
		field: config 칸 이름 (train · eval · adapter · dataset).
		path: 데이터 폴더 기준 경로.
		files: 넣을 파일 (데이터 폴더 기준).
		bytes: 합한 크기.
	"""

	field: str
	path: str
	files: list[str]
	bytes: int


class LmPlan(NamedTuple):
	"""LM 패키지에 넣을 것.

	Attributes:
		experiment: LM 실험 id.
		kind: pretrain · sft.
		folder: 데이터 폴더 기준 실험 폴더 (lm/experiments/NNN).
		config: 패키지에 넣을 설정 (경로를 데이터 폴더 기준으로 바꾼 것).
		config_sha256: 이 PC 의 config.yaml sha256. 결과를 가져올 때 같은 실험인지 맞춰 봐요.
		parts: 넣을 데이터.
	"""

	experiment: int
	kind: str
	folder: str
	config: dict
	config_sha256: str
	parts: list[Part]


def _relative(field: str, value: str) -> Path:
	"""설정 칸의 경로를 데이터 폴더 안의 실제 경로로 확인해요.

	Raises:
		ValueError: 데이터 폴더 밖을 가리킬 때.
		FileNotFoundError: 없을 때.
	"""
	root = data_path('').resolve()
	path = data_path(value).resolve()
	if not path.is_relative_to(root):
		raise ValueError(
			t(
				f'{field} 가 데이터 폴더 밖이라 묶을 수 없어요: {value}',
				f"{field} is outside the data folder and can't be packed: {value}",
			)
		)
	if not path.exists():
		raise FileNotFoundError(t(f'{field} 가 없어요: {value}', f'{field} not found: {value}'))
	return path


def _part(field: str, value: str) -> Part:
	"""설정 칸 하나가 가리키는 파일 · 폴더를 모아요 (폴더면 안의 파일 전부)."""
	path = _relative(field, value)
	root = data_path('').resolve()
	found = sorted(item for item in path.rglob('*') if item.is_file()) if path.is_dir() else [path]
	files = [item.relative_to(root).as_posix() for item in found]
	size = sum(item.stat().st_size for item in found)
	return Part(field, path.relative_to(root).as_posix(), files, size)


def _images(chats: list[str]) -> Part:
	"""VLM 대화 파일들이 가리키는 이미지를 모아요 (user 말의 "image", 데이터 폴더 기준)."""
	names = set()
	for chat in chats:
		for line in data_path(chat).read_text(encoding='utf-8').splitlines():
			messages = json.loads(line).get('messages', []) if line.strip() else []
			names.update(message['image'] for message in messages if message.get('image'))
	root = data_path('').resolve()
	found = [_relative('image', name) for name in sorted(names)]
	files = [item.relative_to(root).as_posix() for item in found]
	return Part('images', f'{len(files)} files', files, sum(item.stat().st_size for item in found))


def plan_lm_pack(experiment: int) -> LmPlan:
	"""LM 실험에서 패키지에 넣을 것을 정해요.

	Raises:
		LookupError: 실험이 없을 때.
		ValueError: 베이스가 허깅페이스 이름이 아니거나 경로가 데이터 폴더 밖일 때.
		FileNotFoundError: 설정이 가리키는 파일이 없을 때.
	"""
	with connect() as conn:
		row = conn.execute('SELECT kind FROM lm_experiment WHERE id = %s', (experiment,)).fetchone()
	if row is None:
		raise LookupError(t(f'LM 실험 {experiment} 이 없어요', f'No LM experiment {experiment}'))
	folder = lm_experiment_dir(experiment)
	text = (folder / 'config.yaml').read_bytes()
	config = yaml.safe_load(text)
	base = config.get('base')
	# 'models/base' 처럼 허깅페이스 이름 모양인 이 PC 폴더도 있어서, 폴더가 있으면 이 PC 모델로 봐요
	if base and (not HUB_MODEL.match(base) or data_path(base).exists()):
		# shortcut: 이 PC 폴더의 베이스 모델은 묶지 않아요 (수 GB). 필요해지면 폴더째 넣어요
		raise ValueError(
			t(
				f'클라우드에는 허깅페이스 이름의 베이스 모델만 보내요: {base}',
				f'Only Hugging Face base models go to the cloud: {base}',
			)
		)
	parts = [_part(name, config[name]) for name in PATHS[row['kind']] if config.get(name)]
	config.update({part.field: part.path for part in parts})
	if config.get('vision'):
		# 이미지 학습(VLM)은 대화가 가리키는 이미지 파일도 같은 데이터 폴더 자리에 넣어요
		parts.append(_images([config[name] for name in ('train', 'eval') if config.get(name)]))
	return LmPlan(
		experiment=experiment,
		kind=row['kind'],
		folder=folder.relative_to(data_path('')).as_posix(),
		config=config,
		config_sha256=hashlib.sha256(text).hexdigest(),
		parts=parts,
	)


def pack_name(experiment: int, seed: int) -> str:
	"""패키지 이름이에요 (zip 이름 · README · run.sh 에 들어가요)."""
	return f'cloud-lm-{experiment:03d}-seed-{seed}'


def run_sh(plan: LmPlan, name: str, seed: int) -> str:
	"""클라우드에서 돌릴 run.sh 예요."""
	return RUN_SH.format(
		name=name, folder=plan.folder, seed=seed, command=plan.kind, result=RESULT_FILE
	)


def lm_source() -> Path:
	"""heimdall-lm 패키지 폴더 (pyproject.toml 이 있는 곳)예요.

	Raises:
		FileNotFoundError: 소스 폴더가 아니라 설치된 휠에서 돌 때.
	"""
	core_source()  # 코어가 소스 폴더인지 먼저 알려줘요 (같은 저장소라서)
	root = Path(heimdall.lm.__file__).resolve().parents[3]
	if not (root / 'pyproject.toml').exists():
		raise FileNotFoundError(t('heimdall-lm 소스 폴더가 없어요', 'No heimdall-lm source folder'))
	return root


def _write_lm(pack: zipfile.ZipFile) -> None:
	"""heimdall-lm 소스(pyproject.toml + 파이썬 · 기법 카드)를 heimdall-lm/ 에 넣어요."""
	root = lm_source()
	pack.write(root / 'pyproject.toml', 'heimdall-lm/pyproject.toml')
	for path in sorted((root / 'src').rglob('*')):
		if path.is_file() and path.suffix in ('.py', '.yaml'):
			pack.write(path, f'heimdall-lm/{path.relative_to(root).as_posix()}')


def build_lm_pack(experiment: int, seed: int, out: Path) -> dict:
	"""LM 실험을 클라우드 패키지 zip 으로 묶어요.

	Args:
		experiment: LM 실험 id.
		seed: 클라우드에서 학습할 시드.
		out: 만들 zip 경로.

	Returns:
		zip 경로(done) · 크기 · pack.json 내용.
	"""
	plan = plan_lm_pack(experiment)
	name = pack_name(experiment, seed)
	info = {
		'pack': name,
		'studio': 'lm',
		'experiment': experiment,
		'kind': plan.kind,
		'seed': seed,
		'config_sha256': plan.config_sha256,
		'heimdall_lm': heimdall.lm.__version__,
		'heimdall_core': heimdall.core.__version__,
		'made': datetime.now(UTC).isoformat(timespec='seconds'),
	}
	out.parent.mkdir(parents=True, exist_ok=True)
	part = out.with_suffix('.part')
	with zipfile.ZipFile(part, 'w', zipfile.ZIP_DEFLATED) as pack:
		write_core(pack)
		_write_lm(pack)
		config = yaml.safe_dump(plan.config, allow_unicode=True, sort_keys=False)
		write_text(pack, f'data/{plan.folder}/config.yaml', config)
		for item in plan.parts:
			for file in item.files:
				pack.write(data_path(file), f'data/{file}')
		write_text(pack, 'requirements.lock', env_lock())
		write_text(pack, 'run.sh', run_sh(plan, name, seed), 0o755)
		write_text(pack, 'README.md', README.format(name=name))
		write_text(pack, PACK_FILE, json.dumps(info, ensure_ascii=False, indent=2))
	part.replace(out)
	return {'done': str(out), 'bytes': out.stat().st_size, **info}


router = APIRouter(prefix='/api/lm')
"""LM 클라우드 패키지 엔드포인트 묶음. 결과 가져오기는 STT 와 같은 /api/cloud-results 예요."""


@router.get('/experiments/{experiment}/cloud-pack')
def preview_lm_pack(experiment: int, seed: int = Query(1, ge=0)) -> dict:
	"""묶기 전에 들어갈 데이터 · 크기와 run.sh · config.yaml 미리보기를 줘요."""
	plan = plan_lm_pack(experiment)
	return {
		'experiment': experiment,
		'kind': plan.kind,
		'name': pack_name(experiment, seed),
		'parts': [
			{'field': part.field, 'path': part.path, 'files': len(part.files), 'bytes': part.bytes}
			for part in plan.parts
		],
		'run_sh': run_sh(plan, pack_name(experiment, seed), seed),
		'config': yaml.safe_dump(plan.config, allow_unicode=True, sort_keys=False),
	}


@router.post('/experiments/{experiment}/cloud-pack')
def add_lm_pack(experiment: int, body: LmCloudPackInput) -> dict:
	"""LM 패키지 만들기 작업을 줄 세워요 (CPU). 실험 번호는 주소에서 읽어요."""
	plan_lm_pack(experiment)  # 묶을 수 없는 실험은 줄 세우기 전에 알려줘요
	request = body.model_copy(update={'experiment': experiment})
	with connect() as conn:
		return {'job': enqueue(conn, 'lm_cloud_pack', request)}


@router.get('/cloud-packs/{job_id}')
def download_lm_pack(job_id: int) -> FileResponse:
	"""만든 LM 클라우드 패키지 zip 을 내려받아요."""
	return export_file(job_id, 'lm_cloud_pack')
