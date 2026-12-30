// 작업 큐 화면(공통)의 모양과 규칙이에요. 이름은 API · DB 컬럼 그대로 써요.

import type { JobStatus } from '@/shared/ui';

/** 큐의 작업 한 줄이에요. */
export interface QueueJob
{
	id: number;
	kind: string;
	input: Record<string, unknown>;
	resource: 'cpu' | 'gpu';
	status: JobStatus;
	progress: { step: number; of: number; eta_s: number } | null;
	error: string | null;
	created_by: string | null;
	created: string;
	started: string | null;
	finished: string | null;
}

/** GET /api/queue: 도는 것 · 대기 순서대로 · 최근 하루 동안 끝난 것. */
export interface Queue
{
	running: QueueJob[];
	queued: QueueJob[];
	finished: QueueJob[];
}

/** 작업이 어느 스튜디오 것인지예요. LM 작업은 lm_ 로 시작해요. */
export function jobStudio(kind: string): 'LM' | 'STT'
{
	return kind.startsWith('lm_') ? 'LM' : 'STT';
}

/** 대기 작업마다 같은 자원(GPU · CPU) 줄에서 몇 번째인지예요 (1 부터). 큐는 이미 순서대로예요. */
export function queuePlaces(queued: readonly QueueJob[]): Map<number, number>
{
	const counts = { cpu: 0, gpu: 0 };
	return new Map(queued.map((job) =>
	{
		counts[job.resource] += 1;
		return [job.id, counts[job.resource]];
	}));
}

/** 같은 자원 줄에서 앞 · 뒤로 옮길 수 있는지예요. */
export function canMove(queued: readonly QueueJob[], job: QueueJob): { up: boolean; down: boolean }
{
	const line = queued.filter((other) => other.resource === job.resource);
	const at = line.findIndex((other) => other.id === job.id);
	return { up: at > 0, down: at >= 0 && at < line.length - 1 };
}

/** GPU 메모리가 모자라 실패했는지예요. */
export function outOfMemory(job: QueueJob): boolean
{
	return job.status === 'failed' && (job.error ?? '').includes('OutOfMemoryError');
}

/** 걸린 시간(초)이에요. 시작 · 끝 시각이 없으면 null 이에요. */
export function tookSeconds(job: QueueJob): number | null
{
	if (!job.started || !job.finished)
	{
		return null;
	}
	return Math.max(0, (Date.parse(job.finished) - Date.parse(job.started)) / 1000);
}
