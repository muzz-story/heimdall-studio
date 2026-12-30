// 데이터 레시피 초안 검수 규칙이에요: 확인이 필요한 초안 · 고르기 · 세기.

import { t } from '@/shared/i18n';
import type { Tone } from '@/shared/ui';

import type { Draft } from '../api/recipeApi';

/** 답 토큰 확률의 평균이 이보다 낮으면 모델이 자신 없게 쓴 답이에요. */
export const UNSURE_BELOW = 0.6;

/** 모델이 글에 없다고 답한 표시예요 (지시한 말). */
const NOT_IN_TEXT = ['글에 없어요', 'Not in the text'];

/** 사람이 다시 봐야 하는 초안이에요: 자신 없게 썼거나, 글에 없다고 했거나. */
export function unsure(draft: Draft): boolean
{
	return draft.prob < UNSURE_BELOW || NOT_IN_TEXT.some((mark) => draft.answer.includes(mark));
}

export type DraftFilter = 'all' | 'todo' | 'unsure' | 'ok' | 'dropped';

export const FILTERS: readonly [DraftFilter, string][] = [
	['all', t('전부', 'All')],
	['todo', t('검수 전', 'To review')],
	['unsure', t('확인 필요', 'Check')],
	['ok', t('승인', 'Approved')],
	['dropped', t('버림', 'Dropped')],
];

export function matches(draft: Draft, filter: DraftFilter): boolean
{
	if (filter === 'all')
	{
		return true;
	}
	if (filter === 'todo')
	{
		return draft.state === 'draft';
	}
	if (filter === 'unsure')
	{
		return draft.state === 'draft' && unsure(draft);
	}
	return draft.state === filter;
}

/** 초안 상태 배지예요 (글 · 색). */
export function badgeOf(draft: Draft): [string, Tone]
{
	if (draft.state === 'ok')
	{
		return [draft.edited ? t('고쳐서 승인', 'Edited') : t('승인', 'Approved'), 'success'];
	}
	if (draft.state === 'dropped')
	{
		return [t('버림', 'Dropped'), 'neutral'];
	}
	return unsure(draft) ? [t('확인 필요', 'Check'), 'warning'] : [t('AI 초안', 'AI draft'), 'dev'];
}

/** 필터마다 초안 수예요. */
export function counts(drafts: readonly Draft[]): Record<DraftFilter, number>
{
	const tally = { all: 0, todo: 0, unsure: 0, ok: 0, dropped: 0 };
	for (const [filter] of FILTERS)
	{
		tally[filter] = drafts.filter((draft) => matches(draft, filter)).length;
	}
	return tally;
}
