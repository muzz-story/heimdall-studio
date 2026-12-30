import { useEffect, useState } from 'react';

import { t } from '@/shared/i18n';

/**
 * 화면이 있는 주소 이름이에요.
 * #/ 스튜디오 선택, #/lm/<단계> LM Studio,
 * STT Studio: #/env, #/import, #/preprocess, #/review, #/evalset, #/models,
 * #/train/<작업> (· new · cloud/<실험>), #/evaluate/<실험>, #/deploy/<모델>, #/test, #/experiments,
 * 두 스튜디오 공통: #/settings, #/logs, #/queue
 */
export type Route =
	| 'home' | 'lm'
	| 'env' | 'import' | 'preprocess' | 'review' | 'evalset' | 'models' | 'train' | 'evaluate' | 'deploy' | 'test'
	| 'experiments' | 'settings' | 'logs' | 'queue';

const ROUTES: readonly Route[] = [
	'home', 'lm',
	'env', 'import', 'preprocess', 'review', 'evalset', 'models', 'train', 'evaluate', 'deploy', 'test', 'experiments',
	'settings', 'logs', 'queue',
];

/** 스튜디오예요. 계정 · GPU · 작업 큐 · 설정은 같이 써요. */
export type Studio = 'stt' | 'lm';

/** 두 스튜디오가 같이 쓰는 화면이에요. 마지막에 쓴 스튜디오의 메뉴로 보여요. */
const COMMON: readonly Route[] = ['settings', 'logs', 'queue'];

/** 마지막에 쓴 스튜디오 · 스튜디오마다 마지막 주소를 이 브라우저에 기억해요. */
const LAST_STUDIO = 'heimdall.studio';
const LAST_HASH = 'heimdall.last.';
const FIRST_HASH: Record<Studio, string> = { stt: '#/review', lm: '#/lm' };

/** 이 화면이 어느 스튜디오 것인지예요. 스튜디오 선택 화면은 null 이에요. */
export function studioOf(route: Route): Studio | null
{
	if (route === 'home')
	{
		return null;
	}
	if (COMMON.includes(route))
	{
		return localStorage.getItem(LAST_STUDIO) === 'lm' ? 'lm' : 'stt';
	}
	return route === 'lm' ? 'lm' : 'stt';
}

/** 스튜디오를 열 주소예요: 그 스튜디오에서 마지막으로 본 화면, 처음이면 첫 화면. */
export function studioHash(studio: Studio): string
{
	return localStorage.getItem(LAST_HASH + studio) ?? FIRST_HASH[studio];
}

export interface Step
{
	number: number;
	label: string;
	/** 화면이 아직 없으면 비워 둬요. */
	route?: Route;
	/** 주소의 두 번째 칸 (#/lm/train 의 train). */
	arg?: string;
}

/** 단계 · 바로가기 화면의 주소예요. */
export function stepHash(route: Route, arg?: string): string
{
	return arg ? `#/${route}/${arg}` : `#/${route}`;
}

/** LM Studio 파이프라인 8단계예요. 화면은 M1 부터 차례로 생겨요 (docs/lm-studio.md). */
export const LM_STEPS: readonly Step[] = [
	{ number: 1, label: t('환경 점검', 'Environment'), route: 'lm', arg: 'env' },
	{ number: 2, label: t('데이터 레시피', 'Data recipe'), route: 'lm', arg: 'recipe' },
	{ number: 3, label: t('모델', 'Model'), route: 'lm', arg: 'model' },
	{ number: 4, label: t('데이터셋', 'Dataset'), route: 'lm', arg: 'dataset' },
	{ number: 5, label: t('파라미터', 'Parameters'), route: 'lm', arg: 'params' },
	{ number: 6, label: t('학습', 'Train'), route: 'lm', arg: 'train' },
	{ number: 7, label: t('채팅 · 비교', 'Chat · compare'), route: 'lm', arg: 'chat' },
	{ number: 8, label: t('내보내기', 'Export'), route: 'lm', arg: 'export' },
];

/** STT Studio 파이프라인 10단계예요. 단계 메뉴에 이 순서로 보여요. */
export const STEPS: readonly Step[] = [
	{ number: 1, label: t('환경 점검', 'Environment'), route: 'env' },
	{ number: 2, label: t('데이터 가져오기', 'Import data'), route: 'import' },
	{ number: 3, label: t('전처리', 'Preprocess'), route: 'preprocess' },
	{ number: 4, label: t('전사 · 검수', 'Transcribe · review'), route: 'review' },
	{ number: 5, label: t('평가셋 만들기', 'Eval set'), route: 'evalset' },
	{ number: 6, label: t('모델 선택', 'Choose a model'), route: 'models' },
	{ number: 7, label: t('학습', 'Train'), route: 'train' },
	{ number: 8, label: t('평가', 'Evaluate'), route: 'evaluate' },
	{ number: 9, label: t('변환 · 배포', 'Convert · deploy'), route: 'deploy' },
	{ number: 10, label: t('테스트', 'Test'), route: 'test' },
];

/** 주소의 #/<단계>/<값> 을 읽어요. 빈 주소 · 모르는 주소는 스튜디오 선택 화면이에요. */
export function useRoute(): { route: Route; arg: string | undefined; extra: string }
{
	const [hash, setHash] = useState(window.location.hash);
	useEffect(() =>
	{
		const update = (): void => setHash(window.location.hash);
		window.addEventListener('hashchange', update);
		return () => window.removeEventListener('hashchange', update);
	}, []);
	const [, name, arg, extra = ''] = hash.split('/');
	const route = ROUTES.find((known) => known === name) ?? 'home';
	useEffect(() =>
	{
		if (route !== 'home' && !COMMON.includes(route))
		{
			const studio = route === 'lm' ? 'lm' : 'stt';
			localStorage.setItem(LAST_STUDIO, studio);
			localStorage.setItem(LAST_HASH + studio, hash);
		}
	}, [route, hash]);
	return { route, arg, extra: decodeURIComponent(extra) };
}
