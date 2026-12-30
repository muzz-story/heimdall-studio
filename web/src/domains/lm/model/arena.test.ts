import { describe, expect, it } from 'vitest';

import { firstPlayers, playable, shuffled, tallyName } from './arena';
import type { ChatModel } from './chat';

const MODELS: ChatModel[] = [
	{ id: 'Qwen/Qwen3-0.6B', kind: 'base', base: 'Qwen/Qwen3-0.6B' },
	{ id: '/d/lm/experiments/002/runs/seed-1/final', kind: 'pretrain', base: null, experiment: 2 },
	{ id: '/d/lm/experiments/003/runs/seed-1/final', kind: 'sft', base: 'Qwen/Qwen3-0.6B', experiment: 3 },
];

describe('blind vote', () =>
{
	it('leaves out continue-only models and starts with my model against the original', () =>
	{
		const players = playable(MODELS);
		expect(players.map((model) => model.kind)).toEqual(['base', 'sft']);
		expect(firstPlayers(players)).toEqual([MODELS[2]?.id, MODELS[0]?.id]);
	});

	it('shuffles every item exactly once', () =>
	{
		const numbers = [0.9, 0.1, 0.5];
		const random = (): number => numbers.shift() ?? 0;
		const out = shuffled(['a', 'b', 'c', 'd'], random);
		expect(out).toHaveLength(4);
		expect([...out].sort()).toEqual(['a', 'b', 'c', 'd']);
		expect(out).not.toEqual(['a', 'b', 'c', 'd']);
	});

	it('names tally rows by model, or by path when the model is gone', () =>
	{
		expect(tallyName(MODELS, MODELS[2]?.id ?? '')).toContain('#3');
		expect(tallyName(MODELS, '/gone/final')).toBe('/gone/final');
	});
});
