import { useEffect, useRef, useState } from 'react';

import { fetchLmJob } from '../api/lmApi';
import type { LmJob } from '../model/types';

/** 다시 읽는 간격이에요. */
const POLL_MS = 3000;

/**
 * 작업 하나를 끝날 때까지 다시 읽어요 (대기 · 진행 → 끝 · 실패 · 취소).
 * @param jobId 작업 id. null 이면 안 읽어요.
 * @param onEnd 끝났을 때 한 번 불러요.
 */
export function useJobWatch(jobId: number | null, onEnd: (job: LmJob) => void): LmJob | null
{
	const [job, setJob] = useState<LmJob | null>(null);
	// onEnd 는 화면이 그릴 때마다 새로 만들어져서, 마지막 것을 기억해 두고 작업이 바뀔 때만 다시 읽어요
	const end = useRef(onEnd);
	useEffect(() =>
	{
		end.current = onEnd;
	});
	useEffect(() =>
	{
		if (jobId === null)
		{
			return undefined;
		}
		let alive = true;
		let timer = 0;
		const read = (): void =>
		{
			fetchLmJob(jobId)
				.then((next) =>
				{
					if (!alive)
					{
						return;
					}
					setJob(next);
					if (next.status === 'queued' || next.status === 'running')
					{
						timer = window.setTimeout(read, POLL_MS);
					}
					else
					{
						end.current(next);
					}
				})
				.catch(() => undefined);
		};
		read();
		return () =>
		{
			alive = false;
			window.clearTimeout(timer);
		};
	}, [jobId]);
	return job;
}
