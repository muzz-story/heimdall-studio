"""설정의 모양을 정해요: 사전학습(GPT-2 · Modern) · SFT · DPO · GRPO config.yaml · 채팅 요청.

torch 를 부르지 않아서 스튜디오 API 가 요청을 검사할 때도 써요.
"""

from pathlib import Path
from typing import Final, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from heimdall.lm.reward import Reward

PRESETS: Final[dict[str, dict[str, object]]] = {
	'gpt2': {'model': {}, 'optimizer': 'adamw', 'schedule': 'cosine'},
	'modern': {
		'model': {
			'rope': True,
			'kv_heads': 2,
			'swiglu': True,
			'qk_norm': True,
			'rms_norm': True,
		},
		'optimizer': 'muon',
		'schedule': 'wsd',
	},
}
"""프리셋마다 켜는 기법. config.yaml 에 직접 적은 값이 프리셋보다 먼저예요."""


class MoeConfig(BaseModel):
	"""피드포워드를 여러 전문가로 나누고 토큰마다 몇 개만 쓰는 설정 (MoE).

	Attributes:
		experts: 고를 수 있는 전문가 수.
		top_k: 토큰마다 쓰는 전문가 수.
		shared: 모든 토큰이 늘 지나가는 공유 전문가 수 (DeepSeekMoE).
		balance: 전문가를 고르게 쓰게 하는 방식. bias = 많이 쓰인 전문가의 고르기 점수를 깎아요
			(보조 손실 없음), aux = 쏠리면 벌점 손실을 더해요, none = 안 막아요.
	"""

	model_config = ConfigDict(extra='forbid')

	experts: int = Field(default=8, ge=2, le=64)
	top_k: int = Field(default=2, ge=1, le=8)
	shared: int = Field(default=0, ge=0, le=4)
	balance: Literal['bias', 'aux', 'none'] = 'bias'

	@model_validator(mode='after')
	def _top_k_fits(self) -> 'MoeConfig':
		"""쓰는 전문가 수가 전체보다 많지 않은지 봐요.

		Returns:
			문제없으면 설정 그대로.

		Raises:
			ValueError: top_k 가 experts 보다 클 때.
		"""
		if self.top_k > self.experts:
			raise ValueError(f'top_k {self.top_k} 는 experts {self.experts} 이하여야 해요')
		return self


class MlaConfig(BaseModel):
	"""키 · 값을 작은 잠재 벡터 하나로 압축하는 어텐션 설정 (MLA, DeepSeek-V2).

	Attributes:
		latent: 잠재 벡터 길이 (토큰마다 캐시할 크기). None 이면 d_model 의 1/4.
	"""

	model_config = ConfigDict(extra='forbid')

	latent: PositiveInt | None = None


class ModelConfig(BaseModel):
	"""작은 GPT 의 크기와 구조. 기본값은 GPT-2 방식이고, 어휘 32,000 이면 약 23M 파라미터예요.

	Attributes:
		layers: 트랜스포머 블록 수.
		d_model: 토큰 하나를 나타내는 벡터의 길이.
		heads: 어텐션 헤드 수.
		kv_heads: 키 · 값 헤드 수. heads 보다 적으면 여러 쿼리가 나눠 써요 (GQA). None 이면 heads.
		context: 한 번에 보는 토큰 수.
		rope: 위치를 벡터 회전으로 알려줘요. 끄면 GPT-2 처럼 위치 임베딩을 학습해요.
		swiglu: 게이트가 있는 활성화 함수. 끄면 GELU 예요.
		qk_norm: 어텐션 전에 쿼리 · 키를 정규화해요.
		rms_norm: 평균을 빼지 않는 정규화. 끄면 LayerNorm 이에요.
		gated_attention: 어텐션 출력에 0 ~ 1 게이트를 곱해요 (Qwen 2025). True 는 헤드마다 값 하나,
			element 는 원소마다 (논문에서 가장 좋았던 판, 파라미터가 d_model × d_model 늘어요).
		mla: 켜면 키 · 값을 잠재 벡터에서 펼쳐요 (MLA). kv_heads 는 안 써요.
		deltanet: 켜면 4층마다 3층을 Gated DeltaNet(선형 어텐션)으로 바꿔요 (Qwen3-Next 처럼).
		moe: 켜면 피드포워드가 전문가 여럿으로 나뉘어요. None 이면 하나 (dense).
	"""

	model_config = ConfigDict(extra='forbid')

	layers: PositiveInt = 6
	d_model: PositiveInt = 384
	heads: PositiveInt = 6
	kv_heads: PositiveInt | None = None
	context: PositiveInt = 512
	rope: bool = False
	swiglu: bool = False
	qk_norm: bool = False
	rms_norm: bool = False
	gated_attention: bool | Literal['element'] = False
	mla: MlaConfig | None = None
	deltanet: bool = False
	moe: MoeConfig | None = None

	@model_validator(mode='after')
	def _heads_divide(self) -> 'ModelConfig':
		"""벡터를 헤드로 똑같이 나눌 수 있는지 봐요.

		Returns:
			문제없으면 설정 그대로.

		Raises:
			ValueError: 나누어떨어지지 않을 때.
		"""
		if self.d_model % (self.heads * 2):
			raise ValueError(
				f'd_model {self.d_model} 은 heads × 2 ({self.heads * 2}) 의 배수여야 해요'
			)
		if self.kv_heads and self.heads % self.kv_heads:
			raise ValueError(f'heads {self.heads} 는 kv_heads {self.kv_heads} 의 배수여야 해요')
		return self


class PretrainConfig(BaseModel):
	"""처음부터 학습하는 레시피 (config.yaml 한 파일).

	Attributes:
		dataset: `heimdall-lm dataset` 이 만든 폴더 (데이터 폴더 기준). 토크나이저도 들어 있어요.
		preset: 켜 둘 기법 묶음. gpt2 = 2019년 방식, modern = 요즘 방식.
		model: 모델 크기와 구조.
		optimizer: muon 이면 층 안의 행렬만 Muon 이고, 임베딩 · 정규화는 AdamW 예요.
		schedule: cosine = 끝까지 천천히 내려요. wsd = 유지하다가 마지막 20% 에서 내려요.
		learning_rate: 가장 높을 때의 학습률.
		weight_decay: 가중치를 조금씩 줄여 외우기를 막는 정도.
		warmup_steps: 학습률을 0 에서 올리는 스텝 수.
		steps: 전체 스텝 수.
		batch_size: GPU 에 한 번에 올리는 조각(context 길이) 수.
		grad_accum: 기울기를 모아서 한 번에 반영할 횟수. 실질 배치 = batch_size × grad_accum.
		log_every: 진행 줄을 내보내는 간격(스텝).
		save_every: 체크포인트를 저장하고 글을 써 보는 간격(스텝).
		keep: 남겨 둘 최근 체크포인트 수.
		prompts: 체크포인트마다 이어 쓰게 할 글.
		sample_tokens: 이어 쓸 토큰 수.
	"""

	model_config = ConfigDict(extra='forbid')

	dataset: str
	preset: Literal['gpt2', 'modern'] = 'modern'
	model: ModelConfig = ModelConfig()
	optimizer: Literal['adamw', 'muon'] = 'adamw'
	schedule: Literal['cosine', 'wsd'] = 'cosine'
	learning_rate: float = 6e-4
	weight_decay: float = 0.1
	warmup_steps: int = 200
	steps: PositiveInt = 8000
	batch_size: PositiveInt = 16
	grad_accum: PositiveInt = 4
	log_every: PositiveInt = 10
	save_every: PositiveInt = 1000
	keep: PositiveInt = 3
	prompts: list[str] = ['옛날 옛적에', '대한민국의 수도는', '오늘 아침에 일어나서']
	sample_tokens: PositiveInt = 64

	@model_validator(mode='before')
	@classmethod
	def _apply_preset(cls, data: dict[str, object]) -> dict[str, object]:
		"""적지 않은 값을 프리셋으로 채워요.

		Args:
			data: config.yaml 에 적은 값.

		Returns:
			프리셋을 바탕에 깔고 적은 값을 덮은 설정.
		"""
		# 모르는 프리셋 이름은 여기서 넘기고 필드 검사가 가능한 이름을 알려주게 해요
		preset = PRESETS.get(str(data.get('preset', 'modern')), {})
		model = data.get('model', {})
		if isinstance(model, dict):
			base = preset.get('model', {})
			model = {**(base if isinstance(base, dict) else {}), **model}
		return {**preset, **data, 'model': model}


class LoraSettings(BaseModel):
	"""LoRA 어댑터 모양. 원래 가중치 옆에 붙일 작은 행렬 두 개예요.

	Attributes:
		r: 행렬의 폭(rank). 키우면 더 배우지만 메모리 · 외우기 위험도 커져요.
		alpha: 어댑터 출력 배율. 보통 r 의 2배예요.
		dropout: 어댑터 입력을 일부 끄는 비율.
		targets: 어댑터를 붙일 층 이름.
	"""

	model_config = ConfigDict(extra='forbid')

	r: PositiveInt = 16
	alpha: PositiveInt = 32
	dropout: float = 0.05
	targets: list[str] = [
		'q_proj',
		'k_proj',
		'v_proj',
		'o_proj',
		'gate_proj',
		'up_proj',
		'down_proj',
	]


class SftConfig(BaseModel):
	"""공개 모델을 대화 데이터로 다듬는 레시피 (config.yaml 한 파일).

	SFT 대화 파일은 줄마다 {"messages": [{"role": "user", "content": ...},
	{"role": "assistant", ...}]} 인 jsonl 이에요. 손실은 assistant 답에서만 재요.
	DPO 선호 쌍 파일은 줄마다 {"prompt": [...], "chosen": [{"role": "assistant", ...}],
	"rejected": [...]} 이에요 (TRL 대화 모양). GRPO 문제 파일은 줄마다 {"prompt": [...] 또는
	"question": "...", "answer": "정답"} 이에요.

	Attributes:
		base: 베이스 모델 (Hugging Face 이름이나 폴더).
		vision: 이미지를 보고 답하는 모델(VLM, Qwen VL 계열)을 다듬어요. 대화 · 선호 쌍 · 문제의
			user 줄에 "image" 경로가 있어야 해요. 비전 인코더는 얼리고 언어 쪽에만 어댑터를 붙여요.
		image_pixels: 이미지 하나의 최대 화소 수 (vision). 기본 448×448 은 약 196 토큰이에요. 글씨가
			작은 문서 이미지는 올리고 (토큰 · 메모리가 같이 늘어요), 사진은 그대로 둬요.
		objective: sft = 좋은 답을 따라 써요. dpo = 같은 질문의 고른 답 쪽으로,
			안 고른 답에서 멀어지게 배워요 (Direct Preference Optimization). grpo = 한 문제에 답을
			여러 개 써 보고 검증기 점수가 평균보다 높은 답 쪽으로 배워요.
			rest = 자기 개선 (ReST-EM): 바퀴마다 지금 모델이 문제를 풀고, 검증기로 맞은 답만 남겨
			베이스에서 다시 SFT 해요. spin = 자기 대국 (SPIN): 바퀴마다 지금 모델이 학습
			대화의 질문에 답을 쓰고, 사람 답을 고른 답 · 모델 답을 안 고른 답으로 DPO 해요
			(기준 = 바퀴 시작 모델). self_reward = 자기 보상 (Self-Rewarding): 바퀴마다 질문에 답을
			group 개 써서 같은 모델이 1 ~ 5점을 매기고, 가장 높은 답 · 낮은 답 쌍으로 DPO 해요.
		adapter: 이전 학습의 LoRA 어댑터 폴더 (데이터 폴더 기준). 정하면 새 어댑터 대신
			이어서 고쳐요. DPO 의 기준 모델도 이 어댑터예요.
		preference: 선호 쌍 손실. dpo = 기준 모델과 비교해요. simpo = 기준 모델 없이 답 토큰
			평균 확률의 차이로 (SimPO). orpo = 기준 모델 없이 고른 답 SFT 손실 + 오즈비 손실 (ORPO).
		beta: DPO · spin 에서 기준 모델과 멀어지는 것을 얼마나 참을지. 작을수록 많이 바뀌어요.
			SimPO 에서는 보상 크기 (보통 2), ORPO 에서는 오즈비 손실의 무게 (보통 0.1) 예요.
			GRPO 에서는 KL 벌점의 무게예요 (기준 모델 = 학습 전 어댑터).
		gamma: SimPO 의 목표 보상 차이. 고른 답이 이만큼은 앞서야 손실이 작아져요.
		group: GRPO 에서 한 문제에 써 보는 답 수 (그룹 크기). rest · self_reward 도 질문마다 답 수.
		answer_tokens: GRPO 에서 써 보는 답의 최대 토큰 수.
		rewards: GRPO 검증기. answer = 정답이면 1점, format = <answer> 태그를 지키면 0.2점.
		updates: GRPO 에서 한 번 써 본 답 묶음으로 고치는 횟수. 2 이상이면 두 번째부터 확률 비율을
			1 ± clip 으로 잘라서 답을 쓴 모델에서 너무 멀어지지 않게 해요 (PPO 잘라내기).
		clip: 잘라낼 확률 비율의 폭 (updates 가 2 이상일 때만 써요).
		rounds: rest · spin 에서 되풀이할 바퀴 수 (답 쓰기 → 학습이 한 바퀴).
		round_steps: rest · spin 에서 한 바퀴에 학습하는 스텝 수. 전체 = rounds × round_steps 예요.
		round_problems: rest · spin 에서 한 바퀴에 답을 써 보는 학습 문제(spin 은 대화) 수.
		per_problem: rest 에서 문제 하나에 남길 맞은 답의 최대 수 (쉬운 문제가 데이터를 덮지 않게).
		past_rounds: rest · spin 에서 지난 몇 바퀴의 데이터(남긴 답 · 쌍)를 이번 바퀴에 같이 배울지.
			0 이면 바퀴마다 새로 모은 것만 (ReST-EM 논문), spin 은 논문처럼 1.
		judge_gap: self_reward 에서 가장 좋은 답 · 나쁜 답 점수 차가 이보다 작으면 쌍으로 안 써요
			(1 ~ 5점). 작은 심사위원은 점수가 몰려서 낮춰야 쌍이 남아요.
		new_questions: self_reward 에서 바퀴마다 모델이 학습 질문을 본떠 새로 만드는 질문 수
			(논문의 지시 만들기). 0 이면 학습 대화의 질문만 써요.
		vllm: GRPO · rest · spin 답을 vLLM 서버로 써요 (데이터 폴더 tools/vllm). 같은 GPU 에
			베이스를 한 벌 더 올리고, 스텝마다 지금 어댑터를 바꿔 끼워요. 이미지 문제는 아직 안
			돼요.
		vllm_memory: vLLM 이 쓸 GPU 메모리 비율 (가중치 + 답을 쓰는 캐시).
		eval_problems: GRPO · rest 에서 체크포인트마다 greedy 로 풀어 볼 평가 문제 수 (앞에서부터).
			많을수록 평가 정답 비율이 덜 흔들리지만 답을 써 봐서 느려져요.
		train: 학습 대화 jsonl (데이터 폴더 기준). DPO 면 선호 쌍, GRPO · rest 면 문제 jsonl 이에요.
		eval: 평가 대화 jsonl. 학습에 섞지 않고 체크포인트마다 손실만 재요.
		method: qlora = 베이스를 4bit 로 올려 VRAM 을 아껴요 (NVIDIA 만). lora = 16bit 그대로.
			full = 어댑터 없이 모든 가중치를 32bit 로 고쳐요 (메모리가 가장 많이 들어요).
		lora: 어댑터 모양 (full 이면 안 써요).
		epochs: 학습 대화를 몇 번 볼지.
		steps: 정하면 epochs 대신 이 스텝 수만큼 학습해요.
		context: 대화 하나의 최대 토큰 수. 넘는 부분은 잘라요.
		packing: 짧은 대화 여러 개를 context 길이 한 줄에 이어 붙여 빈칸 계산을 줄여요.
		learning_rate: 가장 높을 때의 학습률.
		weight_decay: 가중치를 조금씩 줄여 외우기를 막는 정도.
		warmup_steps: 학습률을 0 에서 올리는 스텝 수.
		schedule: cosine = 끝까지 천천히 내려요. wsd = 유지하다가 마지막 20% 에서 내려요.
		optimizer: adamw_8bit = 옵티마이저 상태를 8bit 로 둬요 (NVIDIA 만).
		batch_size: GPU 에 한 번에 올리는 대화 수. GRPO 는 한 번에 올리는 답 수예요.
		grad_accum: 기울기를 모아서 한 번에 반영할 횟수. 실질 배치 = batch_size × grad_accum.
			GRPO 는 한 스텝에 푸는 문제 수예요 (답은 문제 수 × group).
		gradient_checkpointing: 중간 계산을 버렸다가 다시 해서 메모리를 아껴요 (조금 느려져요).
		log_every: 진행 줄을 내보내는 간격(스텝).
		save_every: 체크포인트를 저장하고 답을 써 보는 간격(스텝).
		keep: 남겨 둘 최근 체크포인트 수.
		prompts: 체크포인트마다 답하게 할 질문.
		sample_tokens: 답의 최대 토큰 수.
	"""

	model_config = ConfigDict(extra='forbid')

	base: str = 'Qwen/Qwen3-0.6B'
	vision: bool = False
	image_pixels: int = Field(default=448 * 448, ge=64 * 64, le=1280 * 1280)
	objective: Literal['sft', 'dpo', 'grpo', 'rest', 'spin', 'self_reward'] = 'sft'
	adapter: str | None = None
	preference: Literal['dpo', 'simpo', 'orpo'] = 'dpo'
	beta: float = Field(default=0.1, gt=0, le=5)
	gamma: float = Field(default=0.5, ge=0, le=10)
	group: int = Field(default=8, ge=2, le=32)
	answer_tokens: PositiveInt = 256
	rewards: list[Reward] = Field(default=['answer'], min_length=1)
	updates: int = Field(default=1, ge=1, le=8)
	clip: float = Field(default=0.2, gt=0, le=1)
	rounds: int = Field(default=3, ge=1, le=10)
	round_steps: PositiveInt = 50
	round_problems: PositiveInt = 200
	per_problem: int = Field(default=2, ge=1, le=16)
	past_rounds: int = Field(default=0, ge=0, le=5)
	judge_gap: float = Field(default=0.5, ge=0, le=4)
	new_questions: int = Field(default=0, ge=0, le=2000)
	vllm: bool = False
	vllm_memory: float = Field(default=0.35, ge=0.1, le=0.9)
	eval_problems: int = Field(default=32, ge=1, le=2000)
	train: str
	eval: str | None = None
	method: Literal['lora', 'qlora', 'full'] = 'qlora'
	lora: LoraSettings = LoraSettings()
	epochs: PositiveInt = 3
	steps: PositiveInt | None = None
	context: PositiveInt = 1024
	packing: bool = False
	learning_rate: float = 2e-4
	weight_decay: float = 0.0
	warmup_steps: int = 20
	schedule: Literal['cosine', 'wsd'] = 'cosine'
	optimizer: Literal['adamw', 'adamw_8bit'] = 'adamw_8bit'
	# 어휘가 큰 모델(Qwen3 15만)은 로짓이 VRAM 을 가장 많이 먹어서, 한 번에 2개씩 올리고 4번 모아요
	batch_size: PositiveInt = 2
	grad_accum: PositiveInt = 4
	gradient_checkpointing: bool = True
	log_every: PositiveInt = 10
	save_every: PositiveInt = 100
	keep: PositiveInt = 3
	prompts: list[str] = ['대한민국의 수도는 어디예요?', '감기에 걸렸을 때 어떻게 해야 해요?']
	sample_tokens: PositiveInt = 200

	@model_validator(mode='after')
	def _fits(self) -> 'SftConfig':
		"""함께 쓸 수 없는 값을 막아요."""
		if self.adapter and self.method == 'full':
			raise ValueError('adapter 는 LoRA · QLoRA 에서만 이어서 고쳐요')
		if self.objective != 'sft' and self.packing:
			raise ValueError('DPO · GRPO 는 답을 따로 재서 packing 을 못 써요')
		writes = self.objective in ('grpo', 'rest', 'spin', 'self_reward')
		if writes and self.method == 'full':
			raise ValueError(
				'GRPO · rest · spin 은 어댑터를 바꿔 끼워 답을 써서 LoRA · QLoRA 만 써요'
			)
		if self.new_questions and self.vision:
			raise ValueError('새 질문 만들기(new_questions)는 글 대화에서만 돼요')
		if self.vision and (self.packing or self.method == 'full'):
			raise ValueError('이미지 학습(vision)은 LoRA · QLoRA 만, packing 없이 돼요')
		if self.vllm and (not writes or self.vision):
			raise ValueError('vLLM 으로 답 쓰기는 글만 보는 GRPO · rest · spin 에서만 돼요')
		return self


Config = TypeVar('Config', bound=BaseModel)


def load_config(path: Path, kind: type[Config]) -> Config:
	"""config.yaml 을 읽어 검사한 설정으로 돌려줘요.

	Args:
		path: config.yaml 경로.
		kind: 설정 종류 (PretrainConfig · SftConfig).

	Returns:
		검사한 설정. 사전학습이면 프리셋까지 채워요.

	Raises:
		pydantic.ValidationError: 필수 값이 없거나 모르는 이름 · 잘못된 값이 있을 때.
	"""
	return kind.model_validate(yaml.safe_load(path.read_text(encoding='utf-8')) or {})


MAX_IMAGES: Final = 4
"""대화 하나에 붙일 수 있는 이미지 수 (채팅 요청 · 저장한 답 · 투표)."""


class Message(BaseModel):
	"""대화의 말 하나.

	Attributes:
		role: 누구 말인지.
		content: 글.
		image: 이 user 말에 붙은 이미지 파일 내용 (base64). 이미지 학습(VLM) 모델만 봐요.
	"""

	role: Literal['system', 'user', 'assistant']
	content: str = Field(max_length=20000)
	# base64 는 원래 크기의 4/3 이라 이미지 파일 약 10MB 까지예요
	image: str | None = Field(None, max_length=14_000_000)


def check_images(messages: list[Message]) -> list[Message]:
	"""이미지가 user 말에만 · MAX_IMAGES 장까지 붙었는지 봐요 (pydantic 검사 안에서 불러요).

	Raises:
		ValueError: user 가 아닌 말에 이미지가 있거나 너무 많을 때.
	"""
	pictured = [message for message in messages if message.image]
	if any(message.role != 'user' for message in pictured):
		raise ValueError('이미지는 user 말에만 붙여요')
	if len(pictured) > MAX_IMAGES:
		raise ValueError(f'이미지는 대화 하나에 {MAX_IMAGES}장까지예요')
	return messages


class ChatRequest(BaseModel):
	"""답을 쓸 대화와 뽑기 설정.

	Attributes:
		messages: 지금까지의 대화. 마지막이 user 말이에요.
		temperature: 0 이면 늘 확률이 가장 높은 토큰 (greedy), 클수록 고르게 뽑아요.
		top_p: 확률을 높은 것부터 더해 이 값이 될 때까지의 후보에서만 뽑아요.
		max_tokens: 답의 최대 토큰 수.
		repetition_penalty: 이미 쓴 토큰의 점수를 이만큼 낮춰 같은 말 되풀이를 줄여요 (1 = 안 함).
		seed: 뽑기 시드. 비면 매번 달라요.
	"""

	messages: list[Message] = Field(min_length=1, max_length=100)
	temperature: float = Field(0.7, ge=0, le=2)
	top_p: float = Field(0.9, gt=0, le=1)
	max_tokens: int = Field(256, ge=1, le=2048)
	repetition_penalty: float = Field(1.1, ge=1, le=2)
	seed: int | None = None

	@model_validator(mode='after')
	def _images(self) -> 'ChatRequest':
		"""이미지는 user 말에만 · 대화 하나에 MAX_IMAGES 장까지예요."""
		check_images(self.messages)
		return self
