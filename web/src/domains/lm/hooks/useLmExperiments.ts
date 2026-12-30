import { useCallback, useEffect, useState } from 'react';

import { errorText } from '@/shared/api/http';

import { fetchLmExperiments, fetchLmSources } from '../api/lmApi';
import type { LmExperiment, LmSources } from '../model/types';

/** 실험 목록을 다시 읽는 간격(밀리초). 메모리 부족으로 새로 줄 선 작업을 따라가요. */
const POLL_MS = 5000;

export interface LmExperiments
{
	experiments: LmExperiment[] | null;
	sources: LmSources | null;
	error: string;
	reload: () => void;
}

/** LM 실험 목록(몇 초마다)과 고를 수 있는 데이터를 읽어요. */
export function useLmExperiments(): LmExperiments
{
	const [experiments, setExperiments] = useState<LmExperiment[] | null>(null);
	const [sources, setSources] = useState<LmSources | null>(null);
	const [error, setError] = useState('');
	const reload = useCallback(() =>
	{
		fetchLmExperiments()
			.then((rows) =>
			{
				setExperiments(rows);
				setError('');
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	}, []);
	useEffect(() =>
	{
		reload();
		fetchLmSources().then(setSources).catch((reason: unknown) => setError(errorText(reason)));
		const timer = window.setInterval(reload, POLL_MS);
		return () => window.clearInterval(timer);
	}, [reload]);
	return { experiments, sources, error, reload };
}
