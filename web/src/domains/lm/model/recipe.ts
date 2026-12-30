// LM 학습 레시피 초안이에요: 3 모델 · 4 데이터셋 · 5 파라미터 · 빠른 시작이 같이 고치고,
// 마지막에 학습 코어 config.yaml 모양으로 바꿔 실험을 만들어요. 추정값은 대략이에요.

import { t } from '@/shared/i18n';

import type { LmKind } from './types';

export type Method = 'qlora' | 'lora' | 'full' | 'scratch';

/**
 * 파인튜닝 학습 단계예요: sft = 좋은 답 따라 쓰기, dpo = 고른 답 쪽으로 (선호 쌍), grpo = 답을 채점해 맞은 쪽으로,
 * rest = 자기 개선 (바퀴마다 스스로 풀고 맞은 답만 골라 다시 SFT, ReST-EM),
 * spin = 자기 대국 (바퀴마다 사람 답 · 지난 바퀴 모델 답을 쌍으로 DPO, SPIN),
 * self_reward = 자기 보상 (바퀴마다 답 여러 개를 스스로 매겨 가장 좋은 답 · 나쁜 답 쌍으로 DPO).
 */
export type Objective = 'sft' | 'dpo' | 'grpo' | 'rest' | 'spin' | 'self_reward';

/** 대화 파일로 바퀴마다 스스로 선호 쌍을 만들어 DPO 하는 단계예요 (자기 대국 · 자기 보상). */
export function selfPairs(objective: Objective): boolean
{
	return objective === 'spin' || objective === 'self_reward';
}

/** 정답이 있는 문제 파일로 배우는 단계예요 (GRPO · 자기 개선). 문제 파일 · 답 쓰기 설정을 같이 써요. */
export function solvesProblems(objective: Objective): boolean
{
	return objective === 'grpo' || objective === 'rest';
}

/** 바퀴(답 쓰기 → 배우기)를 되풀이하는 단계예요 (자기 개선 · 자기 대국). 길이를 바퀴 × 스텝으로 정해요. */
export function inRounds(objective: Objective): boolean
{
	return objective === 'rest' || selfPairs(objective);
}

/** 학습 중에 모델이 답을 쓰는 단계예요. 어댑터를 바꿔 끼워 써서 LoRA · QLoRA 만, vLLM 으로도 써요. */
export function writesAnswers(objective: Objective): boolean
{
	return solvesProblems(objective) || selfPairs(objective);
}

/** 선호 쌍 손실이에요: dpo = 기준 모델과 비교, simpo · orpo = 기준 모델 없이. */
export type Preference = 'dpo' | 'simpo' | 'orpo';

/** 손실마다 처음 beta 예요 (SimPO 는 보상 크기라 커요, ORPO 는 오즈비 손실의 무게). */
export const PREFERENCE_BETA: Record<Preference, number> = { dpo: 0.1, simpo: 2, orpo: 0.1 };

/** GRPO 검증기예요: answer = 정답이면 1점, format = <answer> 태그를 지키면 0.2점. */
export type Reward = 'answer' | 'format';

const STAGE_LABELS: Readonly<Record<string, string>> = {
	dpo: 'DPO', grpo: 'GRPO', rest: 'ReST-EM', spin: 'SPIN', self_reward: 'Self-Rewarding',
};

/** 학습 단계 이름이에요 (SFT · DPO · GRPO …, 모르면 SFT). */
export function stageLabel(objective: string | null | undefined): string
{
	return STAGE_LABELS[objective ?? ''] ?? 'SFT';
}

/** 처음부터 학습하는 작은 GPT 의 구조예요 (학습 코어 ModelConfig 와 같은 이름). */
export interface Arch
{
	layers: number;
	d_model: number;
	heads: number;
	kv_heads: number | null;
	context: number;
	rope: boolean;
	swiglu: boolean;
	qk_norm: boolean;
	rms_norm: boolean;
	/** true = 헤드마다 값 하나, element = 원소마다 게이트. */
	gated_attention: boolean | 'element';
	/** MLA: 키 · 값을 잠재 벡터에서 펼쳐요 (latent null 이면 d_model / 4). */
	mla: { latent: number | null } | null;
	/** 4층마다 3층을 Gated DeltaNet 으로 바꿔요. */
	deltanet: boolean;
	moe: Moe | null;
}

/** MoE 설정이에요 (학습 코어 MoeConfig 와 같은 이름). */
export interface Moe
{
	experts: number;
	top_k: number;
	shared: number;
	balance: 'bias' | 'aux' | 'none';
}

/** MoE 를 켤 때 처음 값이에요: 전문가 8개 중 2개 + 공유 1개, bias 부하 분산. */
export const DEFAULT_MOE: Moe = { experts: 8, top_k: 2, shared: 1, balance: 'bias' };

export interface Recipe
{
	method: Method;
	objective: Objective;
	base: string;
	/** 이어서 고칠 내 어댑터 폴더 (빈 글이면 새 어댑터). DPO 의 기준 모델도 이 어댑터예요. */
	adapter: string;
	/** 선호 쌍 손실 (DPO · SimPO · ORPO). */
	preference: Preference;
	/** DPO 가 기준 모델에서 멀어지는 것을 참는 정도 (작을수록 많이 바뀌어요). GRPO 는 KL 벌점의 무게예요. */
	beta: number;
	/** SimPO 의 목표 보상 차이예요. */
	gamma: number;
	/** GRPO 에서 한 문제에 써 보는 답 수예요. */
	group: number;
	/** GRPO 에서 써 보는 답의 최대 토큰 수예요. */
	answer_tokens: number;
	rewards: Reward[];
	/** GRPO 에서 써 본 답 묶음으로 고치는 횟수예요 (2 이상이면 두 번째부터 비율을 잘라요). */
	updates: number;
	/** 잘라낼 확률 비율의 폭이에요 (1 ± clip). */
	clip: number;
	/** GRPO · 자기 개선 답을 vLLM 서버로 빨리 써요 (글만 보는 문제). */
	vllm: boolean;
	/** 자기 개선: 되풀이할 바퀴 수 (풀기 → 맞은 답 고르기 → SFT). */
	rounds: number;
	/** 자기 개선: 바퀴마다 SFT 스텝 수. */
	round_steps: number;
	/** 자기 개선: 바퀴마다 풀어 보는 학습 문제 수. */
	round_problems: number;
	/** GRPO · 자기 개선: 체크포인트마다 greedy 로 풀어 볼 평가 문제 수. */
	eval_problems: number;
	/** 바퀴 단계: 지난 몇 바퀴의 데이터(남긴 답 · 쌍)를 같이 배울지 (SPIN 논문은 1). */
	past_rounds: number;
	/** 자기 보상: 가장 좋은 답 · 나쁜 답 점수 차가 이보다 작으면 쌍으로 안 써요 (1 ~ 5점). */
	judge_gap: number;
	/** 자기 보상: 바퀴마다 모델이 학습 질문을 본떠 새로 만드는 질문 수예요. */
	new_questions: number;
	/** 이미지 학습: 이미지 한 장의 최대 크기 (한 변 px, 넓이로는 그 제곱까지). 448 이면 약 196 토큰. */
	image_side: number;
	preset: 'gpt2' | 'modern';
	arch: Arch;
	/** SFT 학습 · 평가 대화 파일, DPO 면 선호 쌍 파일, GRPO 면 문제 파일 (데이터 폴더 기준). */
	train: string;
	eval: string;
	/** 처음부터 학습하는 토큰 데이터셋 폴더. */
	dataset: string;
	/** 4단계에서 살펴본 학습 대화 수 (GRPO 는 문제 수, 스텝 추정용). */
	count: number | null;
	/** 4단계에서 살펴본 대화 하나의 평균 토큰 수 (시간 추정용). */
	tokens: number | null;
	/** 짧은 대화를 컨텍스트 한 줄에 이어 붙여요. */
	packing: boolean;
	epochs: number;
	steps: number;
	context: number;
	learning_rate: number;
	lora_r: number;
	lora_alpha: number;
	batch_size: number;
	grad_accum: number;
	warmup_steps: number;
	optimizer: 'adamw' | 'adamw_8bit' | 'muon';
	schedule: 'cosine' | 'wsd';
	gradient_checkpointing: boolean;
	note: string;
}

/** 고를 수 있는 공개 베이스 모델이에요. params 는 10억 단위, commercial 은 상업 사용이에요. */
export interface BaseModel
{
	id: string;
	params: number;
	vocab: number;
	license: string;
	commercial: 'yes' | 'conditional';
	/** Hugging Face 에서 약관 승인 · 토큰이 있어야 받는 모델. */
	gated: boolean;
	/** 이미지를 보고 답하는 모델(VLM)이에요. 대화마다 이미지가 있어야 해요. */
	vision?: boolean;
}

export const CATALOG: readonly BaseModel[] = [
	{ id: 'Qwen/Qwen3-0.6B', params: 0.6, vocab: 151936, license: 'Apache-2.0', commercial: 'yes', gated: false },
	{ id: 'Qwen/Qwen3-1.7B', params: 1.7, vocab: 151936, license: 'Apache-2.0', commercial: 'yes', gated: false },
	{ id: 'HuggingFaceTB/SmolLM2-360M-Instruct', params: 0.36, vocab: 49152, license: 'Apache-2.0', commercial: 'yes', gated: false },
	{ id: 'google/gemma-3-1b-it', params: 1.0, vocab: 262144, license: 'Gemma', commercial: 'conditional', gated: true },
	{ id: 'meta-llama/Llama-3.2-1B-Instruct', params: 1.24, vocab: 128256, license: 'Llama 3.2', commercial: 'conditional', gated: true },
	{ id: 'Qwen/Qwen3-VL-2B-Instruct', params: 2.1, vocab: 151936, license: 'Apache-2.0', commercial: 'yes', gated: false, vision: true },
];

/** 구조 프리셋이에요 (학습 코어 PRESETS 와 같아요). */
export const ARCH_PRESETS: Readonly<Record<Recipe['preset'], Partial<Arch>>> = {
	gpt2: { rope: false, kv_heads: null, swiglu: false, qk_norm: false, rms_norm: false },
	modern: { rope: true, kv_heads: 2, swiglu: true, qk_norm: true, rms_norm: true },
};

/** 프리셋이 정하지 않는 기법 스위치의 꺼진 값이에요 (예전 config 에 칸이 없을 때). */
const ARCH_SWITCHES_OFF = {
	gated_attention: false, mla: null, deltanet: false, moe: null,
} as const;

const SMALL_GPT: Arch = {
	layers: 6, d_model: 384, heads: 6, context: 512, ...ARCH_SWITCHES_OFF, ...ARCH_PRESETS.modern,
} as Arch;

/** GQA 를 켤 때 K · V 헤드 수예요: 헤드를 나누어떨어지게 하는 가장 작은 2 이상 약수 (없으면 헤드 그대로). */
export function gqaHeads(heads: number): number
{
	const divisor = [2, 3, 4].find((size) => heads % size === 0 && heads > size);
	return divisor ? heads / divisor : heads;
}

export const DEFAULT_RECIPE: Recipe = {
	method: 'qlora',
	objective: 'sft',
	base: 'Qwen/Qwen3-0.6B',
	adapter: '',
	preference: 'dpo',
	beta: 0.1,
	gamma: 0.5,
	group: 8,
	answer_tokens: 256,
	rewards: ['answer'],
	updates: 1,
	clip: 0.2,
	vllm: false,
	rounds: 3,
	round_steps: 50,
	round_problems: 200,
	eval_problems: 32,
	past_rounds: 0,
	judge_gap: 0.5,
	new_questions: 0,
	image_side: 448,
	preset: 'modern',
	arch: SMALL_GPT,
	train: '',
	eval: '',
	dataset: '',
	count: null,
	tokens: null,
	packing: false,
	epochs: 3,
	steps: 8000,
	context: 1024,
	learning_rate: 2e-4,
	lora_r: 16,
	lora_alpha: 32,
	batch_size: 2,
	grad_accum: 4,
	warmup_steps: 20,
	optimizer: 'adamw_8bit',
	schedule: 'cosine',
	gradient_checkpointing: true,
	note: '',
};

/** 학습 방식을 바꿀 때 같이 바뀌는 기본값이에요. 어댑터를 이어 쓰기 · DPO 는 할 수 있는 방식에서만 남겨요. */
export function withMethod(recipe: Recipe, method: Method): Recipe
{
	const next = methodDefaults(recipe, method);
	if (method === 'scratch')
	{
		return { ...next, objective: 'sft', adapter: '' };
	}
	if (method !== 'full')
	{
		return next;
	}
	// GRPO · 자기 개선 · 자기 대국은 어댑터를 바꿔 끼워 답을 써서 전체 파인튜닝으로는 못 해요
	return writesAnswers(recipe.objective)
		? withObjective({ ...next, adapter: '' }, 'sft')
		: { ...next, adapter: '' };
}

/** 학습 단계를 바꿀 때 같이 바뀌는 기본값이에요. 데이터 모양(대화 · 선호 쌍)이 달라서 고른 파일을 비워요. */
export function withObjective(recipe: Recipe, objective: Objective): Recipe
{
	const cleared = { ...recipe, objective, train: '', eval: '', count: null, tokens: null };
	if (objective === 'sft')
	{
		// 처음부터 학습에서 파인튜닝으로 올 때와 같은 학습률 · 배치 기본값으로 돌려요
		return { ...methodDefaults({ ...cleared, method: 'scratch' }, recipe.method), epochs: 3 };
	}
	if (objective === 'grpo')
	{
		// 한 스텝에 문제 1개 × 답 group 개를 4개씩 올리고, KL 벌점은 DeepSeek 처럼 작게 둬요
		const grpo = { learning_rate: 1e-5, batch_size: 4, grad_accum: 1, epochs: 1, beta: 0.04 };
		return { ...cleared, ...grpo, packing: false };
	}
	if (objective === 'rest')
	{
		// 배우기는 맞은 답으로 하는 SFT 라 LoRA SFT 학습률 · 배치에, 답은 문제마다 4개만 써 봐요
		const rest = { learning_rate: 1e-4, batch_size: 2, grad_accum: 4, warmup_steps: 5 };
		return { ...cleared, ...rest, group: 4, packing: false };
	}
	if (selfPairs(objective))
	{
		// 배우기는 쌍으로 하는 DPO 라 DPO 배치 그대로, 학습률은 바퀴마다 이어서 배워 DPO(5e-5)보다 낮게 둬요
		// (Qwen3-0.6B 에서 5e-5 는 2바퀴부터 평가 손실이 오르고 답이 되풀이됐어요)
		const spin = { learning_rate: 1e-5, batch_size: 1, grad_accum: 8, warmup_steps: 5 };
		// 자기 보상은 질문마다 답을 4개 써서 심사해요
		// SPIN 논문처럼 지난 바퀴 쌍도 같이 배워요
		const past_rounds = objective === 'spin' ? 1 : 0;
		return { ...cleared, ...spin, beta: 0.1, packing: false, group: 4, past_rounds };
	}
	// 고른 답 · 안 고른 답을 같이 올려서 한 번에 1쌍씩, 기준 모델 근처에서 조금씩 움직이게 학습률을 낮춰요
	const learning_rate = recipe.method === 'full' ? 1e-6 : 5e-5;
	const beta = PREFERENCE_BETA[recipe.preference];
	const dpo = { learning_rate, batch_size: 1, grad_accum: 8, epochs: 2, beta };
	return { ...cleared, ...dpo, packing: false };
}

/** 단계마다 config 에만 있는 칸이에요. */
function stageConfig(recipe: Recipe): Record<string, unknown>
{
	if (recipe.objective === 'dpo')
	{
		const { preference, beta, gamma } = recipe;
		return { objective: 'dpo', preference, beta, ...(preference === 'simpo' ? { gamma } : {}) };
	}
	if (recipe.objective === 'grpo')
	{
		const { beta, group, answer_tokens, rewards, updates, clip, eval_problems } = recipe;
		return {
			objective: 'grpo', beta, group, answer_tokens, rewards, updates, eval_problems,
			...(updates > 1 ? { clip } : {}),
			...(recipe.vllm && !isVision(recipe) ? { vllm: true } : {}),
		};
	}
	return inRounds(recipe.objective) ? roundsConfig(recipe) : {};
}

/** 바퀴 단계 config 칸이에요 (자기 개선은 문제마다 답 수, 자기 대국은 DPO β, 자기 보상은 둘 다). */
function roundsConfig(recipe: Recipe): Record<string, unknown>
{
	const { objective, answer_tokens, rounds, round_steps, round_problems } = recipe;
	const { beta, group, past_rounds, judge_gap, new_questions } = recipe;
	const own = {
		rest: { group, eval_problems: recipe.eval_problems },
		spin: { beta },
		// 새 질문 만들기는 글 대화에서만 돼요
		self_reward: { beta, group, judge_gap, ...(isVision(recipe) ? {} : { new_questions }) },
	}[objective as 'rest' | 'spin' | 'self_reward'];
	// 바퀴 끝마다 저장 · 평가해야 바퀴마다 나아졌는지 보여요
	return {
		objective, ...own, answer_tokens, rounds, round_steps, round_problems, past_rounds,
		save_every: round_steps, ...(recipe.vllm && !isVision(recipe) ? { vllm: true } : {}),
	};
}

/** 학습 방식마다 학습률 · 배치 · 옵티마이저 기본값이에요 (처음부터 학습은 학습률 · 배치가 달라요). */
function methodDefaults(recipe: Recipe, method: Method): Recipe
{
	if (method === 'scratch')
	{
		return { ...recipe, method, learning_rate: 6e-4, batch_size: 16, grad_accum: 4, warmup_steps: 200, optimizer: 'muon', schedule: 'wsd' };
	}
	const sft = recipe.method === 'scratch'
		? { learning_rate: 2e-4, batch_size: 2, grad_accum: 4, warmup_steps: 20, optimizer: 'adamw_8bit' as const, schedule: 'cosine' as const }
		: {};
	if (method === 'full')
	{
		// 모든 가중치를 고쳐서 어댑터보다 학습률을 10배 낮춰요. 옵티마이저 상태가 커서 8bit 로 둬요
		return { ...recipe, ...sft, method, learning_rate: 2e-5, batch_size: 1, grad_accum: 8, optimizer: 'adamw_8bit' };
	}
	// 8bit 옵티마이저 · 4bit 는 bitsandbytes(NVIDIA) 기능이라 LoRA 16bit 는 보통 AdamW 를 써요
	const lr = recipe.method === 'full' ? { learning_rate: 2e-4, batch_size: 2, grad_accum: 4 } : {};
	return { ...recipe, ...sft, ...lr, method, optimizer: method === 'lora' ? 'adamw' : 'adamw_8bit' };
}

export function kindOf(recipe: Recipe): LmKind
{
	return recipe.method === 'scratch' ? 'pretrain' : 'sft';
}

export function catalogOf(id: string): BaseModel | undefined
{
	return CATALOG.find((model) => model.id === id);
}

/** 이미지를 보고 답하는 모델(VLM)을 다듬는지예요 (목록의 VLM 을 골랐을 때). */
export function isVision(recipe: Recipe): boolean
{
	return recipe.method !== 'scratch' && Boolean(catalogOf(recipe.base)?.vision);
}

/**
 * 선호 쌍으로 DPO 를 시작할 초안이에요. DPO 는 베이스가 있는 파인튜닝에서만 하고, 이미지 쌍(vision)은
 * 이미지를 보는 베이스 · 어댑터 방식이어야 해서 지금 베이스가 못 보면 목록의 VLM 으로 바꿔요.
 */
export function dpoStart(recipe: Recipe, vision: boolean): Recipe
{
	const adapterOnly = recipe.method === 'scratch' || (vision && recipe.method === 'full');
	const start = adapterOnly ? withMethod(recipe, 'qlora') : recipe;
	const seeing = CATALOG.find((model) => model.vision)?.id ?? start.base;
	const based = vision && !isVision(start) ? { ...start, base: seeing, adapter: '' } : start;
	return withObjective(based, 'dpo');
}

/** 실험 만들기에 보낼 config 예요 (학습 코어 config.yaml 모양, 안 적은 값은 기본값). */
export function toConfig(recipe: Recipe): Record<string, unknown>
{
	const shared = {
		learning_rate: recipe.learning_rate,
		warmup_steps: recipe.warmup_steps,
		batch_size: recipe.batch_size,
		grad_accum: recipe.grad_accum,
		schedule: recipe.schedule,
		optimizer: recipe.optimizer,
	};
	if (recipe.method === 'scratch')
	{
		const { dataset, preset, arch, steps } = recipe;
		return { dataset, preset, model: arch, steps, ...shared };
	}
	return {
		base: recipe.base,
		...(isVision(recipe) ? { vision: true, image_pixels: recipe.image_side ** 2 } : {}),
		...stageConfig(recipe),
		...(recipe.adapter ? { adapter: recipe.adapter } : {}),
		train: recipe.train,
		...(recipe.eval ? { eval: recipe.eval } : {}),
		method: recipe.method,
		...(recipe.method === 'full' ? {} : { lora: { r: recipe.lora_r, alpha: recipe.lora_alpha } }),
		// 자기 개선 · 자기 대국은 길이를 바퀴 × 바퀴마다 스텝으로 정해서 에폭을 안 써요
		...(inRounds(recipe.objective) ? {} : { epochs: recipe.epochs }),
		context: recipe.context,
		...(recipe.packing && recipe.objective === 'sft' && !isVision(recipe) ? { packing: true } : {}),
		gradient_checkpointing: recipe.gradient_checkpointing,
		...shared,
	};
}

/** 내 어댑터 폴더를 "#3 시드 1 어댑터" 처럼 불러요 (학습 기록 폴더 모양이 아니면 경로 그대로). */
export function adapterName(path: string): string
{
	const found = /experiments\/0*(\d+)\/runs\/seed-(\d+)/.exec(path);
	return found ? t(`#${found[1]} 시드 ${found[2]} 어댑터`, `#${found[1]} seed ${found[2]} adapter`) : path;
}

/** 지난 실험의 config 로 초안을 채워요 ("지난 학습 다시 하기"). */
export function fromConfig(kind: LmKind, config: Record<string, unknown>): Recipe
{
	const value = <T>(key: string, fallback: T): T => (config[key] as T | undefined) ?? fallback;
	const base = { ...DEFAULT_RECIPE, ...withMethod(DEFAULT_RECIPE, kind === 'pretrain' ? 'scratch' : value('method', 'qlora')) };
	const shared = {
		learning_rate: value('learning_rate', base.learning_rate),
		warmup_steps: value('warmup_steps', base.warmup_steps),
		batch_size: value('batch_size', base.batch_size),
		grad_accum: value('grad_accum', base.grad_accum),
		schedule: value('schedule', base.schedule),
		optimizer: value('optimizer', base.optimizer),
	};
	if (kind === 'pretrain')
	{
		return { ...base, ...shared, dataset: value('dataset', ''), preset: value('preset', 'modern'), arch: { ...ARCH_SWITCHES_OFF, ...value<Partial<Arch>>('model', SMALL_GPT) } as Arch, steps: value('steps', 8000) };
	}
	const lora = value<{ r?: number; alpha?: number }>('lora', {});
	return {
		...base,
		...shared,
		base: value('base', base.base),
		objective: value('objective', 'sft'),
		adapter: value('adapter', '') ?? '',
		preference: value<Preference>('preference', 'dpo'),
		beta: value('beta', 0.1),
		gamma: value('gamma', 0.5),
		group: value('group', 8),
		answer_tokens: value('answer_tokens', 256),
		rewards: value<Reward[]>('rewards', ['answer']),
		updates: value('updates', 1),
		clip: value('clip', 0.2),
		vllm: value('vllm', false),
		rounds: value('rounds', 3),
		round_steps: value('round_steps', 50),
		round_problems: value('round_problems', 200),
		eval_problems: value('eval_problems', 32),
		past_rounds: value('past_rounds', 0),
		judge_gap: value('judge_gap', 0.5),
		new_questions: value('new_questions', 0),
		image_side: Math.round(Math.sqrt(value('image_pixels', 448 ** 2))),
		train: value('train', ''),
		eval: value('eval', '') ?? '',
		epochs: value('epochs', 3),
		context: value('context', 1024),
		packing: value('packing', false),
		lora_r: lora.r ?? 16,
		lora_alpha: lora.alpha ?? 32,
		gradient_checkpointing: value('gradient_checkpointing', true),
	};
}

/** 학습 길이 한 줄이에요: 처음부터는 스텝, 자기 개선 · 자기 대국은 바퀴 × 스텝, 나머지는 에폭. */
export function lengthText(recipe: Recipe): string
{
	if (recipe.method === 'scratch')
	{
		return t(`${recipe.steps.toLocaleString()} 스텝`, `${recipe.steps.toLocaleString()} steps`);
	}
	if (inRounds(recipe.objective))
	{
		return t(`${recipe.rounds} 바퀴 × ${recipe.round_steps} 스텝`, `${recipe.rounds} rounds × ${recipe.round_steps} steps`);
	}
	return t(`${recipe.epochs} 에폭`, `${recipe.epochs} epochs`);
}

/** 피드포워드 하나의 파라미터 수예요. MoE 전문가는 폭을 (top_k + 공유) 로 나눠요 (학습 코어와 같아요). */
function feedForward(arch: Arch, split: number): number
{
	const d = arch.d_model;
	const hidden = arch.swiglu
		? 64 * Math.round(d * 8 / 3 / split / 64)
		: Math.floor(4 * d / split);
	return (arch.swiglu ? 3 : 2) * d * Math.max(hidden, 64);
}

/**
 * 작은 GPT 의 파라미터 수예요 (출력층은 임베딩과 같이 써요).
 * active 면 토큰 하나가 지나가는 것만 세요 (MoE 는 고른 전문가 + 공유 전문가).
 */
export function gptParams(arch: Arch, vocab = 32000, active = false): number
{
	const d = arch.d_model;
	const moe = arch.moe;
	const split = moe ? moe.top_k + moe.shared : 1;
	const count = moe ? (active ? moe.top_k : moe.experts) + moe.shared : 1;
	const ffn = count * feedForward(arch, split) + (moe ? d * moe.experts : 0);
	// 학습 코어처럼 4층마다 마지막 층만 어텐션이고 나머지는 DeltaNet 이에요
	const attentions = arch.deltanet ? Math.floor(arch.layers / 4) : arch.layers;
	const linear = arch.layers - attentions;
	const mixers = attentions * attentionParams(arch) + linear * deltaNetParams(arch);
	return vocab * d + (arch.rope ? 0 : arch.context * d) + mixers + arch.layers * ffn;
}

/** 어텐션 층 하나의 파라미터예요 (보통 · GQA · MLA, 출력 게이트 포함). */
function attentionParams(arch: Arch): number
{
	const d = arch.d_model;
	const head = d / arch.heads;
	const gate = arch.gated_attention === 'element' ? d * d : (arch.gated_attention ? d * arch.heads : 0);
	if (arch.mla)
	{
		// 쿼리(내용 + 위치) 2d² · 출력 d² · 잠재로 줄이고 키 · 값으로 펼치기 3dL · 나눠 쓰는 위치 키
		const latent = arch.mla.latent ?? d / 4;
		return 3 * d * d + 3 * d * latent + d * head + gate;
	}
	const kv = (arch.kv_heads ?? arch.heads) * head;
	return 2 * d * d + 2 * d * kv + gate;
}

/** Gated DeltaNet 층 하나예요: q · k · v 3d² · conv(4) · 쓰기 · 지우기(+bias) · 출력 게이트 · 출력. */
function deltaNetParams(arch: Arch): number
{
	const d = arch.d_model;
	return 5 * d * d + 12 * d + 2 * d * arch.heads + arch.heads;
}

/**
 * 학습에 필요한 VRAM(GB) 대략이에요. SFT 는 가중치 + 출력 점수(어휘 × 길이 × 배치, 가장 커요) + 여유,
 * 처음부터 학습은 가중치 · 기울기 · AdamW 상태(파라미터당 16바이트) + 활성값이에요.
 */
export function estimateVram(
	recipe: Recipe,
	// 목록에 없는 모델은 0.6B 크기 · Qwen 어휘로 어림해요
	model: Pick<BaseModel, 'params' | 'vocab'> = catalogOf(recipe.base) ?? { params: 0.6, vocab: 151936 },
): number
{
	const overhead = 0.8;
	if (recipe.method === 'scratch')
	{
		const params = gptParams(recipe.arch);
		const tokens = recipe.batch_size * recipe.arch.context;
		const { d_model, layers } = recipe.arch;
		const activations = tokens * d_model * layers * 34 + tokens * 32000 * 8;
		return (params * 16 + activations) / 1e9 + overhead;
	}
	// 전체 파인튜닝은 32bit 가중치 · 기울기(4 + 4) + 8bit AdamW 상태(2) = 파라미터당 10바이트예요
	const perBillion = { qlora: 0.7, lora: 2.1, full: 10 }[recipe.method];
	const weights = model.params * perBillion;
	// DPO · 자기 대국은 고른 답 · 안 고른 답을 같이 올려서 한 번에 올리는 줄이 두 배예요
	const paired = recipe.objective === 'dpo' || selfPairs(recipe.objective);
	const rows = recipe.batch_size * (paired ? 2 : 1);
	// GRPO 는 한 줄이 질문(어림 128토큰) + 답 길이라서 컨텍스트보다 짧아요
	const length = solvesProblems(recipe.objective)
		? Math.min(recipe.context, recipe.answer_tokens + 128)
		: recipe.context;
	// fp32 점수 · 기울기 · softmax 사본 = 12바이트. Qwen3-0.6B QLoRA 배치 2 에서 잰 최고 4.6GB 보다 조금 넉넉해요
	const logits = rows * length * model.vocab * 12 / 1e9;
	const kept = recipe.gradient_checkpointing ? 0.2 : 1.2;
	const activations = rows * length * model.params * kept / 1e3;
	return weights + logits + activations + overhead;
}

/** GRPO 답을 vLLM 으로 쓸 때 vLLM 서버가 먼저 잡는 GPU 몫이에요 (학습 코어 vllm_memory 기본값). */
export const VLLM_SHARE = 0.35;

/** vLLM 서버가 따로 잡는 GB 예요. 켜지 않았거나 GPU 를 모르면 0 이에요. */
export function rolloutVram(recipe: Recipe, vramGb: number | undefined): number
{
	const on = writesAnswers(recipe.objective) && recipe.vllm && !isVision(recipe);
	return on && vramGb ? vramGb * VLLM_SHARE : 0;
}

/** 이 GPU 에서 돌리기: 여유 · 빠듯함 · 모자람. */
export type Fit = 'ok' | 'tight' | 'no';

export function fitOf(needGb: number, vramGb: number | undefined): Fit | null
{
	if (!vramGb)
	{
		return null;
	}
	if (needGb <= vramGb * 0.8)
	{
		return 'ok';
	}
	return needGb <= vramGb ? 'tight' : 'no';
}

export const FIT_LABEL: Readonly<Record<Fit, string>> = {
	ok: t('여유', 'Fits'),
	tight: t('빠듯함', 'Tight'),
	no: t('모자람', 'Too big'),
};

/** 실질 배치예요 (한 번에 올리는 수 × 기울기 누적). */
export function effectiveBatch(recipe: Recipe): number
{
	return recipe.batch_size * recipe.grad_accum;
}

/** 전체 스텝 수예요. SFT 는 대화 수를 알아야 해요 (4단계에서 살펴보면 알아요). */
export function totalSteps(recipe: Recipe): number | null
{
	if (recipe.method === 'scratch')
	{
		return recipe.steps;
	}
	if (inRounds(recipe.objective))
	{
		return recipe.rounds * recipe.round_steps;
	}
	if (!recipe.count)
	{
		return null;
	}
	// GRPO 는 한 스텝에 문제를 기울기 누적 수만큼 풀어요 (배치는 한 번에 올리는 답 수)
	const perStep = recipe.objective === 'grpo' ? recipe.grad_accum : effectiveBatch(recipe);
	return Math.ceil(rowsOf(recipe, recipe.count) / perStep) * recipe.epochs;
}

/** 학습할 줄 수예요. packing 이면 평균 길이로 컨텍스트 한 줄에 들어가는 대화 수만큼 줄어요. */
function rowsOf(recipe: Recipe, count: number): number
{
	if (!recipe.packing || !recipe.tokens)
	{
		return count;
	}
	return Math.ceil(count / Math.max(1, Math.floor(recipe.context / recipe.tokens)));
}

/** 지난 학습 하나의 속도예요 (학습 기록의 tokens_per_s). */
export interface Pace
{
	kind: LmKind;
	config: Record<string, unknown>;
	tokens_per_s: number | null;
}

/** 같은 종류 · 베이스 · 방식으로 학습한 적 있으면 그 속도의 가운데 값이에요 (토큰/초). */
export function paceOf(recipe: Recipe, runs: readonly Pace[]): number | null
{
	// GRPO 속도는 답을 쓰는 속도라 학습 속도와 섞지 않아요
	const same = runs.filter((run) => run.tokens_per_s && run.kind === kindOf(recipe)
		&& (run.config.objective ?? 'sft') === (recipe.method === 'scratch' ? 'sft' : recipe.objective)
		&& (recipe.method === 'scratch' || (run.config.base === recipe.base && run.config.method === recipe.method)));
	const speeds = same.map((run) => run.tokens_per_s ?? 0).sort((a, b) => a - b);
	return speeds[Math.floor(speeds.length / 2)] ?? null;
}

/** 예상 학습 시간(초)이에요: 전체 스텝 × 스텝마다 보는 토큰 ÷ 지난 학습 속도. 모르면 null. */
export function estimateSeconds(recipe: Recipe, tokensPerS: number | null): number | null
{
	const steps = totalSteps(recipe);
	if (!steps || !tokensPerS)
	{
		return null;
	}
	if (recipe.objective === 'grpo' && recipe.method !== 'scratch')
	{
		// 답 토큰 수를 미리 몰라서 최대 길이로 어림해요 (짧게 끝나면 더 빨라요)
		return steps * recipe.grad_accum * recipe.group * recipe.answer_tokens / tokensPerS;
	}
	if (inRounds(recipe.objective) && recipe.method !== 'scratch')
	{
		return roundTokens(recipe, steps) / tokensPerS;
	}
	const perRow = recipe.method === 'scratch'
		? recipe.arch.context
		: recipe.packing ? recipe.context : recipe.tokens;
	return perRow ? steps * effectiveBatch(recipe) * perRow / tokensPerS : null;
}

/** 자기 개선 · 자기 대국에서 답 쓰기 + 배우기의 어림 토큰 수예요 (같은 속도로 어림해요). */
function roundTokens(recipe: Recipe, steps: number): number
{
	const batch = effectiveBatch(recipe);
	if (recipe.objective === 'rest')
	{
		// 풀기(바퀴마다 문제 × 답)와 배우기(남긴 답 SFT)
		const writing = recipe.rounds * recipe.round_problems * recipe.group * recipe.answer_tokens;
		return writing + steps * batch * (recipe.answer_tokens + 128);
	}
	// 답 쓰기(대화 하나에 답 하나)와 배우기(사람 답 · 모델 답 두 줄)
	const row = recipe.tokens ?? recipe.answer_tokens + 128;
	return recipe.rounds * recipe.round_problems * recipe.answer_tokens + steps * batch * 2 * row;
}

/** 초안이 학습을 시작할 수 있는지예요. 못 하면 무엇이 빠졌는지 알려줘요. */
export function missing(recipe: Recipe): string | null
{
	if (recipe.method === 'scratch')
	{
		return recipe.dataset ? null : t('4단계에서 토큰 데이터셋을 골라요', 'Pick a token dataset in step 4');
	}
	if (!recipe.base.trim())
	{
		return t('3단계에서 베이스 모델을 골라요', 'Pick a base model in step 3');
	}
	if (isVision(recipe) && recipe.method === 'full')
	{
		return t('이미지 모델(VLM)은 LoRA · QLoRA 로만 학습해요', 'Vision models (VLM) train with LoRA or QLoRA only');
	}
	if (recipe.train)
	{
		return null;
	}
	const words: Record<Objective, string> = {
		sft: t('4단계에서 학습 대화 파일을 골라요', 'Pick a training chat file in step 4'),
		dpo: t('4단계에서 선호 쌍 파일을 골라요', 'Pick a preference pair file in step 4'),
		grpo: t('4단계에서 문제 파일을 골라요', 'Pick a problem file in step 4'),
		rest: t('4단계에서 문제 파일을 골라요', 'Pick a problem file in step 4'),
		spin: t('4단계에서 학습 대화 파일을 골라요', 'Pick a training chat file in step 4'),
		self_reward: t('4단계에서 학습 대화 파일을 골라요', 'Pick a training chat file in step 4'),
	};
	return words[recipe.objective];
}

/** config 를 "a.b" 이름 → 글 로 펴요 (설정 비교용). */
export function flatten(config: Record<string, unknown>, prefix = ''): Record<string, string>
{
	return Object.entries(config).reduce<Record<string, string>>((flat, [key, value]) =>
	{
		const name = prefix + key;
		if (value && typeof value === 'object' && !Array.isArray(value))
		{
			return { ...flat, ...flatten(value as Record<string, unknown>, `${name}.`) };
		}
		return { ...flat, [name]: JSON.stringify(value) ?? '—' };
	}, {});
}

/** 여러 설정에서 값이 다른 이름들이에요. */
export function differing(configs: readonly Record<string, string>[]): string[]
{
	const names = [...new Set(configs.flatMap((config) => Object.keys(config)))].sort();
	return names.filter((name) => new Set(configs.map((config) => config[name] ?? '—')).size > 1);
}

/** config 를 YAML 글로 보여줘요 (config.yaml 미리보기, 짧은 목록은 한 줄). */
export function toYaml(value: unknown, indent = ''): string
{
	if (!value || typeof value !== 'object')
	{
		return `${JSON.stringify(value)}`;
	}
	if (Array.isArray(value))
	{
		return `[${value.map((item) => JSON.stringify(item)).join(', ')}]`;
	}
	return Object.entries(value as Record<string, unknown>)
		.map(([key, item]) => (item && typeof item === 'object' && !Array.isArray(item)
			? `${indent}${key}:\n${toYaml(item, `${indent}  `)}`
			: `${indent}${key}: ${toYaml(item)}`))
		.join('\n');
}

/** 토큰 길이 막대예요: 칸마다 [시작, 끝, 대화 수, 컨텍스트를 넘는 칸인지]. */
export interface Bin
{
	from: number;
	to: number;
	count: number;
	over: boolean;
}

/** 토큰 길이를 같은 폭 칸으로 세요. 칸은 컨텍스트까지 bins 개, 넘는 대화가 있으면 더 늘어요. */
export function histogram(lengths: readonly number[], context: number, bins = 8): Bin[]
{
	if (lengths.length === 0)
	{
		return [];
	}
	const width = Math.max(1, Math.ceil(context / bins));
	const last = Math.floor(Math.max(...lengths) / width);
	// 짧은 대화만 있어도 컨텍스트까지 칸을 다 보여서, 얼마나 여유 있는지 보여요
	const counts = Array.from({ length: Math.max(bins, last + 1) }, (_, i) =>
		lengths.filter((length) => Math.floor(length / width) === i).length);
	return counts.map((count, i) => ({
		from: i * width,
		to: (i + 1) * width,
		count,
		over: (i + 1) * width > context,
	}));
}
