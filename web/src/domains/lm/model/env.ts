import { t } from '@/shared/i18n';

import {
	DEFAULT_RECIPE,
	estimateVram,
	type Fit,
	fitOf,
	gptParams,
	type Method,
	type Recipe,
	withMethod,
} from './recipe';

/** 1단계 환경 점검의 LM 쪽이에요 (GET /api/lm/env). */
export interface LmEnv
{
	packages: Record<string, string | null>;
	/** torch 가 빌드된 CUDA 버전 (예: 13.0). CPU 빌드면 null. */
	cuda: string | null;
	cache: { path: string; models: number; bytes: number; free_gb: number };
	llama_cpp: boolean;
	vllm: boolean;
	queue: { ok: boolean; queued: number; running: number };
	hf_token: boolean;
	assistant: boolean;
}

/** 판정 표의 모델 크기예요 (B 파라미터, Qwen3 어휘). */
export const SIZES: readonly number[] = [0.6, 1.7, 4, 8];

/** 판정 표의 기준이에요: 기본 레시피 (컨텍스트 1,024 · 배치 2 · gradient checkpointing). */
export const BASIS: Recipe = DEFAULT_RECIPE;

export interface FitRow
{
	method: Method;
	name: string;
	/** 크기마다 판정 (SIZES 순서). 처음부터 학습은 한 칸이에요. */
	fits: (Fit | null)[];
	/** 처음부터 학습이면 기본 구조의 파라미터 수예요. */
	params?: number;
}

const NAMES: Readonly<Record<Method, string>> = {
	qlora: t('QLoRA 4bit', 'QLoRA 4-bit'),
	lora: t('LoRA 16bit', 'LoRA 16-bit'),
	full: t('전체 파인튜닝', 'Full fine-tuning'),
	scratch: t('처음부터 학습 (from scratch)', 'From scratch'),
};

/** 이 GPU 에서 학습 방식 × 모델 크기마다 되는지예요. vram 을 모르면 판정이 비어요. */
export function fitTable(vram: number | undefined): FitRow[]
{
	const tuned = (['qlora', 'lora', 'full'] as const).map((method): FitRow => ({
		method,
		name: NAMES[method],
		fits: SIZES.map((params) =>
			fitOf(estimateVram(withMethod(BASIS, method), { params, vocab: 151936 }), vram)),
	}));
	const scratch = withMethod(DEFAULT_RECIPE, 'scratch');
	return [
		...tuned,
		{
			method: 'scratch',
			name: NAMES.scratch,
			fits: [fitOf(estimateVram(scratch), vram)],
			params: gptParams(scratch.arch),
		},
	];
}
