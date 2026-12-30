import { describe, expect, it } from 'vitest';

import {
	apiMessages,
	type ChatModel,
	firstOf,
	imageBase64,
	leastSure,
	modelLabel,
	oneQuestion,
	seesImages,
	splitLines,
	withSystem,
} from './chat';

describe('splitLines', () =>
{
	it('keeps a half-received line for the next chunk', () =>
	{
		const first = splitLines('{"cpu":false}\n{"token":"안","p":0.4,"top":[]}\n{"tok');
		expect(first.lines).toEqual([{ cpu: false }, { token: '안', p: 0.4, top: [] }]);
		expect(first.rest).toBe('{"tok');
		const second = splitLines(`${first.rest}en":"녕","p":1,"top":[]}\n`);
		expect(second.lines).toEqual([{ token: '녕', p: 1, top: [] }]);
		expect(second.rest).toBe('');
	});
});

describe('withSystem', () =>
{
	it('puts a non-empty system prompt first', () =>
	{
		const turns = [{ role: 'user' as const, content: '안녕' }];
		expect(withSystem('  ', turns)).toEqual(turns);
		expect(withSystem(' 짧게 ', turns)[0]).toEqual({ role: 'system', content: '짧게' });
	});
});

describe('leastSure', () =>
{
	it('finds the lowest probability among unsure visible pieces', () =>
	{
		const pieces = [
			{ token: '약', p: 0.9, top: [] },
			{ token: ' ', p: 0.1, top: [] },
			{ token: '11만', p: 0.31, top: [] },
			{ token: '원', p: 0.45, top: [] },
		];
		expect(leastSure(pieces)?.token).toBe('11만');
		expect(leastSure([{ token: '네', p: 0.8, top: [] }])).toBeUndefined();
	});
});

describe('modelLabel', () =>
{
	it('names runs by experiment and originals by hub name', () =>
	{
		const run: ChatModel = { id: '/d/f', kind: 'sft', base: 'Qwen/Qwen3-0.6B', experiment: 3, note: '상담' };
		expect(modelLabel(run)).toBe('#3 SFT · Qwen/Qwen3-0.6B · 상담');
		expect(modelLabel({ ...run, objective: 'dpo' })).toBe('#3 DPO · Qwen/Qwen3-0.6B · 상담');
		expect(modelLabel({ id: 'Qwen/Qwen3-0.6B', kind: 'base', base: 'Qwen/Qwen3-0.6B' })).toContain('Qwen/Qwen3-0.6B');
	});
});

describe('firstOf', () =>
{
	it('picks the first model of a kind, or the first model', () =>
	{
		const models: ChatModel[] = [
			{ id: 'a', kind: 'pretrain', base: null },
			{ id: 'b', kind: 'sft', base: 'q' },
		];
		expect(firstOf(models, 'sft')).toBe('b');
		expect(firstOf(models, 'base')).toBe('a');
		expect(firstOf([], 'sft')).toBe('');
	});
});

describe('imageBase64', () =>
{
	it('keeps only the base64 part of a data URL', () =>
	{
		expect(imageBase64('data:image/png;base64,iVBORw0K')).toBe('iVBORw0K');
	});
});

describe('seesImages', () =>
{
	it('is true only when every picked model sees images', () =>
	{
		const models: ChatModel[] = [
			{ id: 'vl', kind: 'sft', base: 'q', vision: true },
			{ id: 'vl-base', kind: 'base', base: 'q', vision: true },
			{ id: 'text', kind: 'sft', base: 'q' },
		];
		expect(seesImages(models, ['vl', 'vl-base'])).toBe(true);
		expect(seesImages(models, ['vl', 'text'])).toBe(false);
		expect(seesImages(models, ['vl', 'gone'])).toBe(false);
		expect(seesImages(models, [])).toBe(false);
	});
});

describe('apiMessages', () =>
{
	it('sends only the base64 part of each attached image', () =>
	{
		const chat = [
			...oneQuestion(' 이건? ', 'data:image/png;base64,AAAA'),
			{ role: 'assistant' as const, content: '사과' },
			...oneQuestion('그럼 이건?', null),
		];
		expect(apiMessages(chat)).toEqual([
			{ role: 'user', content: '이건?', image: 'AAAA' },
			{ role: 'assistant', content: '사과' },
			{ role: 'user', content: '그럼 이건?' },
		]);
	});
});
