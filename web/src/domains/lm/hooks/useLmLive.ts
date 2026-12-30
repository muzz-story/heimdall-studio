import { useEffect, useState } from 'react';

import { fetchLmJob, fetchLmMetrics, fetchRunRecord, lmJobEventsUrl } from '../api/lmApi';
import type { LmJob, LmProgress, LmRunRecord } from '../model/types';

export interface LmLive
{
	job: LmJob | null;
	rows: LmProgress[];
	record: LmRunRecord;
}

const NOTHING: LmLive = { job: null, rows: [], record: { env: null, samples: [], experts: null } };

/**
 * 학습 작업을 SSE 로 따라가요. 알림이 올 때마다 작업 · 진행 줄(그래프) · run 기록(체크포인트마다 쓴 글)을
 * 다시 읽어요.
 */
export function useLmLive(jobId: number | null, experiment: number | null): LmLive
{
	// 다른 작업으로 바꾸면 그 작업의 첫 응답이 올 때까지 빈 화면이에요 (지난 작업 값을 보이지 않게)
	const [live, setLive] = useState<LmLive & { key: number | null }>({ ...NOTHING, key: null });
	useEffect(() =>
	{
		if (jobId === null || experiment === null)
		{
			return undefined;
		}
		let alive = true;
		const refresh = (): void =>
		{
			void fetchLmJob(jobId).then(async (job) =>
			{
				const [rows, record] = await Promise.all([
					fetchLmMetrics(jobId),
					fetchRunRecord(experiment, job.input.seed),
				]);
				if (alive)
				{
					setLive({ job, rows, record, key: jobId });
				}
			});
		};
		refresh();
		const events = new EventSource(lmJobEventsUrl(jobId));
		events.onmessage = refresh;
		// 작업이 끝나면 서버가 스트림을 닫아요. 브라우저가 다시 붙지 않게 닫아 둬요
		events.onerror = (): void => events.close();
		return () =>
		{
			alive = false;
			events.close();
		};
	}, [jobId, experiment]);
	return live.key === jobId && jobId !== null ? live : NOTHING;
}
