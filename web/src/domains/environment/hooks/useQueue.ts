import { useCallback, useEffect, useState } from 'react';

import { errorText } from '@/shared/api/http';

import { cancelQueued, fetchQueue, moveJob } from '../api/queueApi';
import type { Queue } from '../model/queue';

/** 큐를 다시 읽는 간격(밀리초). 진행률 · 순서가 바뀌는 걸 따라가요. */
const POLL_MS = 3000;

export interface QueueState
{
	queue: Queue | null;
	error: string;
	move: (jobId: number, up: boolean) => void;
	cancel: (jobId: number) => void;
}

/** 작업 큐를 몇 초마다 읽고, 순서 바꾸기 · 멈추기를 한 뒤 바로 다시 읽어요. */
export function useQueue(): QueueState
{
	const [queue, setQueue] = useState<Queue | null>(null);
	const [error, setError] = useState('');
	const load = useCallback(() =>
	{
		fetchQueue()
			.then((next) =>
			{
				setQueue(next);
				setError('');
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	}, []);
	useEffect(() =>
	{
		load();
		const timer = window.setInterval(load, POLL_MS);
		return () => window.clearInterval(timer);
	}, [load]);
	const after = (action: Promise<unknown>): void =>
	{
		action.then(load).catch((reason: unknown) => setError(errorText(reason)));
	};
	return {
		queue,
		error,
		move: (jobId, up) => after(moveJob(jobId, up)),
		cancel: (jobId) => after(cancelQueued(jobId)),
	};
}
