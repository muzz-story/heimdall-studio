import { useCallback, useEffect, useState } from 'react';

import { errorText } from '@/shared/api/http';

/** 한 번 읽어 오는 값이에요. reload 로 다시 읽어요. load 는 바뀌지 않는 함수여야 해요. */
export interface Fetched<T>
{
	data: T | null;
	error: string;
	reload: () => void;
}

export function useFetched<T>(load: () => Promise<T>): Fetched<T>
{
	const [data, setData] = useState<T | null>(null);
	const [error, setError] = useState('');
	const reload = useCallback(() =>
	{
		load()
			.then((value) =>
			{
				setData(value);
				setError('');
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	}, [load]);
	useEffect(reload, [reload]);
	return { data, error, reload };
}

/** active 인 동안 every 밀리초마다 reload 를 불러요 (작업이 도는 동안 표를 새로 읽게). */
export function usePoll(active: boolean, reload: () => void, every = 3000): void
{
	useEffect(() =>
	{
		if (!active)
		{
			return undefined;
		}
		const timer = window.setInterval(reload, every);
		return () => window.clearInterval(timer);
	}, [active, reload, every]);
}
