"""기법 라이브러리: 논문에서 온 기법 카드(techniques/<번호>-<id>.yaml)를 읽어요.

카드 하나 = 기법 하나예요. switch 가 있으면 처음부터 학습 config 의 그 자리를 켜서 써 볼 수 있고,
없으면 설명 카드만 있어요. torch 를 부르지 않아서 스튜디오 API 도 써요.
"""

from functools import cache
from pathlib import Path
from typing import Final, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict

FOLDER: Final = Path(__file__).parent / 'techniques'
"""카드 폴더. 파일 이름 앞 번호가 보여 줄 순서예요."""


class Text(BaseModel):
	"""두 언어로 적은 글이에요."""

	model_config = ConfigDict(extra='forbid')

	ko: str
	en: str


class Technique(BaseModel):
	"""기법 카드예요.

	Attributes:
		id: 파일 이름에서 번호를 뺀 이름.
		name: 기법 이름.
		group: arch(모델 구조) · moe · train(학습) · post(사후학습).
		paper: 저자 · 논문 · 연도.
		url: 논문이나 글 주소.
		preset: 이 기법을 켜 둔 프리셋 (없으면 None).
		fits: ok = 8GB 에서 돼요, small = 0.6B 안팎까지만 돼요.
		switch: 켜는 자리. `model.rope` 는 그 값을 켜요, `optimizer=muon` 은 그 값으로 바꿔요.
			None 이면 카드만.
		title: 한 줄 요약.
		idea: 핵심 아이디어.
		metric: 비교할 지표.
		cautions: 주의할 점.
	"""

	model_config = ConfigDict(extra='forbid')

	id: str
	name: str
	group: Literal['arch', 'moe', 'train', 'post']
	paper: str
	url: str
	preset: str | None = None
	fits: Literal['ok', 'small'] = 'ok'
	switch: str | None = None
	title: Text
	idea: Text
	metric: Text
	cautions: list[Text] = []


@cache
def techniques() -> list[Technique]:
	"""모든 기법 카드예요 (파일 번호 순서).

	Returns:
		기법 카드 목록.
	"""
	cards = []
	for path in sorted(FOLDER.glob('*.yaml')):
		values = cast(dict[str, object], yaml.safe_load(path.read_text(encoding='utf-8')))
		cards.append(Technique.model_validate({'id': path.stem.split('-', 1)[1], **values}))
	return cards
