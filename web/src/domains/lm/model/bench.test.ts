import { describe, expect, it } from 'vitest';

import {
	type BenchScore,
	benchList,
	boardBenchmarks,
	boardGrid,
	type CardTable,
	cardRows,
	DEFAULT_BENCH,
	fitsOf,
	guessNameColumn,
	guessScoreColumn,
	lowerIsBetter,
	measured,
	MUSE_GLIMMER,
	parseScore,
	rankBy,
	scoreGrid,
	type Spec,
	startsOn,
} from './bench';

const SPEC: Spec = {
	name: 'x', author: 'x', created: null, license: 'apache-2.0', gated: false, pipeline: null, downloads: null, params: 751_632_384,
	bytes: 1_503_300_328, config: true, model_type: 'qwen3', vision: false, layers: 28, hidden: 1024, heads: 16,
	kv_heads: 8, context: 40960, vocab: 151936, experts: null, experts_per_token: null,
};

const score = (id: number, model: string, benchmark: string, value: number): BenchScore => ({
	id, model, benchmark, score: value, source: 'https://a.b/c', note: '', created_by: null, created: '',
});

describe('model bench', () =>
{
	it('keeps the default list first and adds models once', () =>
	{
		expect(DEFAULT_BENCH).toContain(MUSE_GLIMMER);
		const list = benchList(['org/new', MUSE_GLIMMER]);
		expect(list.slice(-1)).toEqual(['org/new']);
		expect(list.filter((name) => name === MUSE_GLIMMER)).toHaveLength(1);
	});

	it('fits a 0.6B model on 8GB but not a 30B one, and judges CPU chat by RAM', () =>
	{
		expect(fitsOf(SPEC, 8, 15)).toEqual({ qlora: 'ok', lora: 'tight', gguf: 'ok' });
		const big = fitsOf({ ...SPEC, params: 29.8e9, vocab: 202048 }, 8, 15);
		expect(big).toEqual({ qlora: 'no', lora: 'no', gguf: 'no' });
		expect(fitsOf({ ...SPEC, params: null }, 8, 15)).toBeNull();
		expect(fitsOf(SPEC, undefined, 15)?.qlora).toBeNull();
	});

	it('groups scores by benchmark and model, later ones winning', () =>
	{
		const grid = scoreGrid([score(1, 'a', 'KMMLU', 40), score(2, 'b', 'KMMLU', 50), score(3, 'a', 'KMMLU', 41)]);
		expect(grid.get('KMMLU')?.get('a')?.score).toBe(41);
		expect(grid.get('KMMLU')?.size).toBe(2);
	});
});

// 실제 모델 카드 표 모양 그대로예요 (Gemma 3 · Llama 3.2 · SmolLM2, 12-28)
const GEMMA: CardTable = {
	title: 'Reasoning and factuality',
	headers: ['Benchmark', 'Metric', 'Gemma 3 PT 1B', 'Gemma 3 PT 4B', 'Gemma 3 PT 12B'],
	rows: [['HellaSwag', '10-shot', '62.3', '77.2', '84.2'], ['BoolQ', '0-shot', '63.2', '72.3', '78.8']],
};
const GEMMA_STEM: CardTable = {
	title: 'STEM and code',
	headers: ['Benchmark', 'Metric', 'Gemma 3 PT 4B', 'Gemma 3 PT 12B'],
	rows: [['MMLU', '5-shot', '59.6', '74.5']],
};
const LLAMA: CardTable = {
	title: 'Multilingual Benchmarks',
	headers: ['Category', 'Benchmark', 'Language', 'Llama 3.2 1B', 'Llama 3.2 1B Vanilla PTQ', 'Llama 3.2 3B'],
	rows: [
		['General', 'MMLU (5-shot)', 'Portuguese', '39.8', '34.9', '54.5'],
		['', '', 'Spanish', '41.5', '36.0', '55.1'],
		['', '', 'Thai', 'N/A', '31.2', '44.5'],
	],
};
const SMOL: CardTable = {
	title: 'Instruction Model',
	headers: ['Metric', 'SmolLM2-360M-Instruct', 'Qwen2.5-0.5B-Instruct', 'SmolLM-360M-Instruct'],
	rows: [['IFEval', '41.0', '31.6', '19.8'], ['MT-Bench', '3.66', '4.16', '3.37'], ['IFEval', '1', '2', '3']],
};

describe('model card tables', () =>
{
	it('reads plain numbers and percents only', () =>
	{
		expect([parseScore('41.0'), parseScore('93.0%'), parseScore('1,816'), parseScore('~29.6')])
			.toEqual([41, 93, 1816, 29.6]);
		expect([parseScore('N/A'), parseScore('50.2 (2.6x)'), parseScore('—'), parseScore('')])
			.toEqual([null, null, null, null]);
	});

	it('picks the column of this model and skips other sizes', () =>
	{
		expect(guessScoreColumn(GEMMA, 'google/gemma-3-1b-it')).toBe(2);
		expect(guessScoreColumn(GEMMA_STEM, 'google/gemma-3-1b-it')).toBeNull();
		expect(guessScoreColumn(LLAMA, 'meta-llama/Llama-3.2-1B-Instruct')).toBe(3);
		expect(guessScoreColumn(SMOL, 'HuggingFaceTB/SmolLM2-360M-Instruct')).toBe(1);
		expect([GEMMA, LLAMA, SMOL].map(guessNameColumn)).toEqual([0, 1, 0]);
	});

	it('leaves base-model tables off for an instruct model', () =>
	{
		const base = { ...SMOL, title: 'Base Pre-Trained Model' };
		expect(startsOn(base, 'HuggingFaceTB/SmolLM2-360M-Instruct', 1)).toBe(false);
		expect(startsOn(SMOL, 'HuggingFaceTB/SmolLM2-360M-Instruct', 1)).toBe(true);
		expect(startsOn(base, 'HuggingFaceTB/SmolLM2-360M', 1)).toBe(true);
		expect(startsOn(SMOL, 'HuggingFaceTB/SmolLM2-360M-Instruct', null)).toBe(false);
	});

	it('fills merged name cells, keeps shots as a note and drops repeats', () =>
	{
		expect(cardRows(GEMMA, 0, 2)).toEqual([
			{ benchmark: 'HellaSwag', score: 62.3, note: 'Metric 10-shot' },
			{ benchmark: 'BoolQ', score: 63.2, note: 'Metric 0-shot' },
		]);
		expect(cardRows(LLAMA, 1, 3).map((row) => [row.benchmark, row.score])).toEqual([
			['MMLU (5-shot) (Portuguese)', 39.8],
			['MMLU (5-shot) (Spanish)', 41.5],
		]);
		expect(cardRows(SMOL, 0, 1).map((row) => row.benchmark)).toEqual(['IFEval', 'MT-Bench']);
	});
});

describe('leaderboard', () =>
{
	const scores = [
		score(1, 'a/one', 'MMLU', 50),
		score(2, 'a/two', 'MMLU', 70),
		score(3, 'b/three', 'MMLU', 70),
		score(4, 'a/one', 'GSM8K', 30),
	];

	it('orders benchmarks by how many models have them, ignoring case and spaces', () =>
	{
		const more = [...scores, score(5, 'b/three', 'gsm8k ', 40), score(6, 'c/x', 'MATH', 1)];
		expect(boardBenchmarks(more)).toEqual([
			{ key: 'mmlu', label: 'MMLU', models: 3 },
			{ key: 'gsm8k', label: 'GSM8K', models: 2 },
			{ key: 'math', label: 'MATH', models: 1 },
		]);
		expect(boardGrid(more).get('gsm8k')?.get('b/three')?.score).toBe(40);
	});

	it('ranks ties together and puts models without a score last', () =>
	{
		const ranked = rankBy(['a/one', 'a/two', 'b/three', 'c/none'], boardGrid(scores), 'mmlu');
		expect(ranked.map((row) => [row.model, row.rank])).toEqual([
			['a/two', 1], ['b/three', 1], ['a/one', 3], ['c/none', null],
		]);
	});

	it('merges aliased names into one benchmark under the chosen name', () =>
	{
		const more = [...scores, score(5, 'b/three', 'MMLU (5-shot)', 66)];
		const aliases = { 'mmlu (5-shot)': 'MMLU' };
		expect(boardBenchmarks(more, aliases)[0]).toEqual({ key: 'mmlu', label: 'MMLU', models: 3 });
		expect(boardGrid(more, aliases).get('mmlu')?.get('b/three')?.score).toBe(66);
		expect(boardBenchmarks(more).map((bench) => bench.key)).toContain('mmlu (5-shot)');
	});

	it('ranks lower-is-better benchmarks from the smallest score', () =>
	{
		const bits = [score(1, 'a/one', 'Bits per byte (aya-ko/eval)', 0.9), score(2, 'a/two', 'Bits per byte (aya-ko/eval)', 1.2)];
		expect(lowerIsBetter('Bits per byte (aya-ko/eval)')).toBe(true);
		expect(lowerIsBetter('MMLU')).toBe(false);
		const ranked = rankBy(['a/two', 'a/one', 'c/none'], boardGrid(bits), 'bits per byte (aya-ko/eval)', true);
		expect(ranked.map((row) => [row.model, row.rank])).toEqual([['a/one', 1], ['a/two', 2], ['c/none', null]]);
		expect(measured(score(3, 'a/one', 'x', 1))).toBe(false);
		expect(measured({ ...score(3, 'a/one', 'x', 1), source: 'heimdall:job/3' })).toBe(true);
	});
});
