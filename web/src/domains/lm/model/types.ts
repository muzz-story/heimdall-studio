// LM Studio 의 모양이에요. 이름은 API · DB 컬럼 · 학습 코어 파일 그대로 써요.

import type { JobStatus } from '@/shared/ui';

export type LmKind = 'pretrain' | 'sft';

export interface LmRun
{
	seed: number;
	status: string;
	final: string | null;
	/** 이 PC 학습 작업 없이 들어온 run (클라우드 결과 가져오기) 이에요. */
	cloud?: boolean;
}

/** LM 실험 한 줄이에요. config 는 학습 코어 config.yaml 전체예요. */
export interface LmExperiment
{
	id: number;
	kind: LmKind;
	config: Record<string, unknown>;
	note: string;
	created_by: string | null;
	created: string;
	runs: LmRun[];
	last_job: { id: number; status: JobStatus; seed: number } | null;
}

/** 학습 코어가 JSON 한 줄씩 내는 진행 기록이에요 (metrics.jsonl 과 같아요). */
export interface LmProgress
{
	step: number;
	of: number;
	eta_s: number;
	vram_gb: number;
	loss: number;
	learning_rate: number;
	grad_norm: number;
	tokens_per_s: number;
	/** MoE 면 지난 진행 줄 이후 레이어별 · 전문가별로 고른 비율이에요. */
	experts?: number[][];
	/** DPO 면 고른 답 쪽이 이긴 선호 쌍 비율이에요. */
	accuracy?: number;
	/** DPO 면 보상 차이 평균이에요 (클수록 고른 답 쪽으로 갔어요). */
	margin?: number;
	/** GRPO 면 써 본 답의 평균 점수 · 정답 비율 · 학습 전 어댑터와의 KL 이에요. */
	reward?: number;
	solved?: number;
	kl?: number;
	/** GRPO 두 번째 고치기부터 잘라낸 토큰 비율. */
	clipped?: number;
	/** 자기 개선이면 지금 바퀴 (1 부터) · 이번 바퀴에 남긴 맞은 답 수예요 (solved · reward 는 이번 바퀴 정답 비율). */
	round?: number;
	kept?: number;
	/** 자기 대국이면 이번 바퀴에 모델 답이 사람 답과 똑같았던 비율이에요 (1 에 가까우면 다 따라왔어요). */
	same?: number;
	/** 자기 보상에서 쌍을 못 만든 질문 비율이에요 (점수 차가 작거나 끝까지 쓴 답이 없어서). */
	skipped?: number;
	/** 자기 보상에서 스스로 매긴 점수 평균이에요 (1 ~ 5). */
	score?: number;
	/** 자기 보상: 이번 바퀴에 모델이 새로 만든 질문 수. */
	made?: number;
}

/** 체크포인트마다 첫 프롬프트 글의 토큰과, 레이어별로 토큰마다 1순위로 고른 전문가예요 (MoE). */
export interface LmRouting
{
	tokens: string[];
	experts: number[][];
}

/** 체크포인트마다 이어 쓴 글 (처음부터 학습은 다음 토큰 확률 상위 5개도). */
export interface LmSample
{
	prompt: string;
	text: string;
	next?: [string, number][];
	/** 이미지 학습(VLM)이면 본 이미지 경로 · 평가 데이터의 정답이에요. */
	image?: string;
	truth?: string;
}

/** samples.jsonl 한 줄: 체크포인트 스텝 · 평가 손실 · 쓴 글. */
export interface LmCheckpoint
{
	step: number;
	val_loss: number | null;
	/** DPO 면 평가 선호 쌍에서 고른 답 쪽이 이긴 비율이에요. */
	val_accuracy?: number;
	/** GRPO 면 평가 문제를 greedy 로 푼 정답 비율이에요. */
	val_solved?: number;
	samples: LmSample[];
	routing?: LmRouting;
}

export interface LmRunRecord
{
	env: Record<string, unknown> | null;
	samples: LmCheckpoint[];
	/** MoE 면 마지막 진행 줄의 레이어별 전문가 사용률이에요. */
	experts?: number[][] | null;
	/** 사람이 붙인 전문가 역할 이름이에요 {"레이어:전문가": 이름} (번호는 0 부터). */
	expert_names?: Record<string, string>;
}

/** 실험에 고를 수 있는 데이터예요 (데이터 폴더 기준 경로). */
export interface LmSources
{
	datasets: string[];
	/** 말뭉치로 학습한 토크나이저 (lm/tokenizers/*.json). */
	tokenizers: string[];
	chats: string[];
	/** DPO 선호 쌍 jsonl (lm/dpo/). */
	pairs: string[];
	/** GRPO 문제 jsonl (lm/grpo/). */
	problems: string[];
}

/** 학습 작업이에요 (/api/jobs/<id>). */
export interface LmJob
{
	id: number;
	kind: string;
	input: {
		experiment: number;
		seed: number;
		batch_size?: number | null;
		grad_accum?: number | null;
	};
	status: JobStatus;
	progress: LmProgress | null;
	result: { done?: string } | null;
	error: string | null;
	created: string;
	started: string | null;
	finished: string | null;
}
