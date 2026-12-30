import { api } from '@/shared/api/http';

import type { Queue } from '../model/queue';

/** 두 스튜디오의 작업 큐예요. */
export function fetchQueue(): Promise<Queue>
{
	return api<Queue>('/queue');
}

/** 대기 작업을 같은 자원 줄에서 한 칸 앞(up)이나 뒤로 옮겨요. */
export function moveJob(jobId: number, up: boolean): Promise<unknown>
{
	return api(`/jobs/${jobId}/move`, { method: 'POST', body: JSON.stringify({ up }) });
}

/** 작업을 멈춰요 (대기 중이면 줄에서 빠져요). */
export function cancelQueued(jobId: number): Promise<unknown>
{
	return api(`/jobs/${jobId}/cancel`, { method: 'POST' });
}
