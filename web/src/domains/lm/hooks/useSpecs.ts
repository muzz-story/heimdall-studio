import { useEffect, useState } from 'react';

import { errorText } from '@/shared/api/http';

import { fetchSpec } from '../api/benchApi';
import type { Spec } from '../model/bench';

/** 모델 하나의 구조를 읽은 결과예요 (읽는 중이면 spec · error 가 다 비어요). */
export interface SpecState
{
	spec: Spec | null;
	error: string;
}

/** 여러 모델의 구조를 따로따로 읽어요. 느린 모델이 다른 모델을 막지 않고, 오는 대로 채워요. */
export function useSpecs(names: readonly string[]): ReadonlyMap<string, SpecState>
{
	const [specs, setSpecs] = useState<ReadonlyMap<string, SpecState>>(new Map());
	const key = names.join('\n');
	useEffect(() =>
	{
		let alive = true;
		const put = (name: string, state: SpecState): void =>
		{
			if (alive)
			{
				setSpecs((old) => new Map(old).set(name, state));
			}
		};
		for (const name of key.split('\n').filter(Boolean))
		{
			fetchSpec(name)
				.then((spec) => put(name, { spec, error: '' }))
				.catch((reason: unknown) => put(name, { spec: null, error: errorText(reason) }));
		}
		return () =>
		{
			alive = false;
		};
	}, [key]);
	return specs;
}
