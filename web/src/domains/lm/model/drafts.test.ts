import { describe, expect, it } from 'vitest';

import type { Draft } from '../api/recipeApi';
import { badgeOf, counts, unsure } from './drafts';

const draft = (values: Partial<Draft>): Draft => ({
	id: 1, recipe: 1, source: 'a.md', chunk_no: 1, chunk: '', question: 'q', answer: 'a', prob: 0.9, state: 'draft', edited: false, ...values,
});

describe('recipe draft review', () =>
{
	it('flags low-confidence answers and answers that say the text has none', () =>
	{
		expect(unsure(draft({}))).toBe(false);
		expect(unsure(draft({ prob: 0.4 }))).toBe(true);
		expect(unsure(draft({ answer: '글에 없어요' }))).toBe(true);
		expect(badgeOf(draft({ prob: 0.4 }))[1]).toBe('warning');
		expect(badgeOf(draft({ state: 'ok', edited: true }))[1]).toBe('success');
	});

	it('counts drafts per filter', () =>
	{
		const all = [draft({}), draft({ prob: 0.1 }), draft({ state: 'ok' }), draft({ state: 'dropped', prob: 0.1 })];
		expect(counts(all)).toEqual({ all: 4, todo: 2, unsure: 1, ok: 1, dropped: 1 });
	});
});
