import { api } from '@/shared/api/http';

import type { LmEnv } from '../model/env';
import type { Technique } from '../model/techniques';
import type { LmExperiment, LmJob, LmKind, LmProgress, LmRunRecord, LmSources } from '../model/types';

/** LM 실험 목록이에요 (최근 것부터, 시드별 run · 가장 최근 학습 작업 포함). */
export function fetchLmExperiments(): Promise<LmExperiment[]>
{
	return api<LmExperiment[]>('/lm/experiments');
}

/** 실험에 고를 수 있는 토큰 데이터셋 · 대화 파일이에요. */
export function fetchLmSources(): Promise<LmSources>
{
	return api<LmSources>('/lm/sources');
}

/** 실험만 만들어요 (학습은 따로 줄 세워요). 실험 id 를 돌려줘요. */
export async function createLmExperiment(
	kind: LmKind,
	config: Record<string, unknown>,
	note: string,
): Promise<number>
{
	const { id } = await api<{ id: number }>('/lm/experiments', {
		method: 'POST',
		body: JSON.stringify({ kind, config, note }),
	});
	return id;
}

/** 실험을 만들고 시드 1 로 학습을 줄 세워요. 실험 id 를 돌려줘요. */
export async function createAndTrainLm(
	kind: LmKind,
	config: Record<string, unknown>,
	note: string,
): Promise<number>
{
	const id = await createLmExperiment(kind, config, note);
	await trainLm(id, false);
	return id;
}

/** 실험을 다시 줄 세워요. resume 이면 마지막 체크포인트에서 이어가요. */
export function trainLm(experiment: number, resume: boolean): Promise<{ job: number }>
{
	return api<{ job: number }>(`/lm/experiments/${experiment}/train`, {
		method: 'POST',
		body: JSON.stringify({ seed: 1, resume }),
	});
}

/** run 폴더 기록(실행 환경 · 체크포인트마다 쓴 글)이에요. */
export function fetchRunRecord(experiment: number, seed: number): Promise<LmRunRecord>
{
	return api<LmRunRecord>(`/lm/experiments/${experiment}/runs/${seed}`);
}

/** 전문가 하나에 역할 이름을 붙여요 (비우면 지워요). 바뀐 이름 전체를 돌려줘요. */
export function nameExpert(
	run: { experiment: number; seed: number },
	layer: number,
	expert: number,
	name: string,
): Promise<Record<string, string>>
{
	const path = `/lm/experiments/${run.experiment}/runs/${run.seed}/experts/${layer}/${expert}`;
	return api(path, { method: 'PUT', body: JSON.stringify({ name }) });
}

/** 기법 라이브러리 카드예요 (두 언어). */
export function fetchTechniques(): Promise<Technique[]>
{
	return api<Technique[]>('/lm/techniques');
}

/** 도우미가 논문 카드 초안을 만들어요 (저장 안 해요). text 를 비우면 arXiv 초록을 받아요. */
export function draftTechnique(url: string, text: string): Promise<Technique>
{
	return api<Technique>('/lm/techniques/draft', {
		method: 'POST',
		body: JSON.stringify({ url, text }),
	});
}

/** 고친 카드를 라이브러리에 저장해요 (설명만, 스위치 없음). */
export function saveTechnique(card: Technique): Promise<Technique>
{
	return api<Technique>('/lm/techniques', { method: 'POST', body: JSON.stringify(card) });
}

/** 내가 더한 카드를 지워요. */
export function deleteTechnique(id: string): Promise<unknown>
{
	return api(`/lm/techniques/${encodeURIComponent(id)}`, { method: 'DELETE' });
}

/** 학습 작업 하나예요. */
export function fetchLmJob(jobId: number): Promise<LmJob>
{
	return api<LmJob>(`/jobs/${jobId}`);
}

/** 작업 로그의 진행 줄들이에요 (그래프용). */
export function fetchLmMetrics(jobId: number): Promise<LmProgress[]>
{
	return api(`/jobs/${jobId}/metrics`);
}

type QueuedJob = LmJob & { resource: string };

/** GPU 줄에서 대기 순서 · 앞에서 도는 작업이에요. */
export async function fetchGpuLine(): Promise<{ running: LmJob[]; queued: LmJob[] }>
{
	const queue = await api<{ running: QueuedJob[]; queued: QueuedJob[] }>('/queue');
	const gpu = (jobs: QueuedJob[]): LmJob[] => jobs.filter((job) => job.resource === 'gpu');
	return { running: gpu(queue.running), queued: gpu(queue.queued) };
}

/** 작업을 멈춰요. */
export function cancelLmJob(jobId: number): Promise<unknown>
{
	return api(`/jobs/${jobId}/cancel`, { method: 'POST' });
}

/** 작업 상태가 바뀔 때마다 알려주는 SSE 주소예요. */
export function lmJobEventsUrl(jobId: number): string
{
	return `/api/jobs/${jobId}/events`;
}

/** 1단계 환경 점검의 LM 쪽이에요: 패키지 · CUDA · 모델 캐시 · 도구 · 작업 큐 · 토큰 · 도우미. */
export function fetchLmEnv(): Promise<LmEnv>
{
	return api<LmEnv>('/lm/env');
}
