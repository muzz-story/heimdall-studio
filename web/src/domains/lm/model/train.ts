// LM 학습 화면(6단계)의 순수 규칙이에요.

import type { ChartPoint } from '@/shared/charts';
import { t } from '@/shared/i18n';

import { stageLabel } from './recipe';
import type { LmCheckpoint, LmExperiment, LmJob, LmKind, LmProgress } from './types';

/** 학습 모니터가 보여줄 상태예요. */
export type Phase = 'queued' | 'running' | 'retrying' | 'oom' | 'failed' | 'canceled' | 'done';

/** 작업 상태에서 모니터 상태를 정해요. 메모리가 모자라 배치를 줄여 다시 도는 중이면 retrying 이에요. */
export function phaseOf(job: LmJob): Phase
{
	const smaller = typeof job.input.batch_size === 'number';
	if (job.status === 'failed')
	{
		return (job.error ?? '').includes('OutOfMemoryError') ? 'oom' : 'failed';
	}
	if (smaller && (job.status === 'queued' || job.status === 'running'))
	{
		return 'retrying';
	}
	return job.status;
}

/** 실험 이름이에요: 종류 · 데이터 · (처음부터면 프리셋 · SFT · DPO 면 베이스). */
export function experimentTitle(experiment: LmExperiment): string
{
	const config = experiment.config;
	if (experiment.kind === 'pretrain')
	{
		return `${t('처음부터', 'From scratch')} · ${String(config.preset)} · ${lastPart(config.dataset)}`;
	}
	const stage = stageLabel(config.objective as string | undefined);
	return `${stage} · ${String(config.base)} · ${lastPart(config.train)}`;
}

function lastPart(path: unknown): string
{
	const parts = String(path).split('/');
	return parts.at(-1) === 'train.jsonl' ? (parts.at(-2) ?? '') : (parts.at(-1) ?? '');
}

/** 그래프 선 둘: 학습 손실(진행 줄마다) · 평가 손실(체크포인트마다). */
export function lossSeries(
	rows: readonly LmProgress[],
	checkpoints: readonly LmCheckpoint[],
): ChartPoint[][]
{
	return [
		rows.map((row) => ({ x: row.step, y: row.loss })),
		checkpoints.flatMap((point) =>
			(point.val_loss === null ? [] : [{ x: point.step, y: point.val_loss }])),
	];
}

/** GRPO 그래프 선 둘: 써 본 답 점수(진행 줄마다) · 평가 정답 비율(체크포인트마다). GRPO 가 아니면 null. */
export function rewardSeries(
	rows: readonly LmProgress[],
	checkpoints: readonly LmCheckpoint[],
): ChartPoint[][] | null
{
	const scores = rows.flatMap((row) =>
		(row.reward === undefined ? [] : [{ x: row.step, y: row.reward }]));
	if (scores.length === 0)
	{
		return null;
	}
	return [
		scores,
		checkpoints.flatMap((point) =>
			(point.val_solved === undefined ? [] : [{ x: point.step, y: point.val_solved }])),
	];
}

/** DPO · 자기 대국 그래프 선 둘: 선호 맞힘 · margin (진행 줄마다). 선호 학습이 아니면 null. */
export function preferenceSeries(rows: readonly LmProgress[]): ChartPoint[][] | null
{
	const hits = rows.flatMap((row) =>
		(row.accuracy === undefined ? [] : [{ x: row.step, y: row.accuracy }]));
	if (hits.length === 0)
	{
		return null;
	}
	const margins = rows.flatMap((row) =>
		(row.margin === undefined ? [] : [{ x: row.step, y: row.margin }]));
	return [hits, margins];
}

/** 새 실험 입력이에요. 화면에서 고르는 칸만 있고 나머지는 학습 코어 기본값이에요. */
export interface NewRun
{
	kind: LmKind;
	data: string;
	evalData: string;
	preset: 'gpt2' | 'modern';
	base: string;
	/** 처음부터 = 스텝 수, SFT = 에폭 수. */
	length: number;
	note: string;
}

/** 새 실험 입력을 config.yaml 내용으로 바꿔요. */
export function configOf(run: NewRun): Record<string, unknown>
{
	if (run.kind === 'pretrain')
	{
		return { dataset: run.data, preset: run.preset, steps: run.length };
	}
	return { base: run.base, train: run.data, eval: run.evalData || null, epochs: run.length };
}

/** 대화 파일 목록에서 학습 파일 옆의 평가 파일을 찾아요 (train.jsonl → eval.jsonl). */
export function evalBeside(train: string, chats: readonly string[]): string
{
	const guess = train.replace(/train\.jsonl$/, 'eval.jsonl');
	return guess !== train && chats.includes(guess) ? guess : '';
}
