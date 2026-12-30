import { describe, expect, it } from 'vitest';

import type { LmRunRow } from '../api/storeApi';
import { DEFAULT_RECIPE, gptParams, withMethod } from './recipe';
import { findTechniques, isOn, type Technique, triedRuns, turnOn } from './techniques';

const card = (id: string, name: string, group: Technique['group']): Technique => ({
	id, name, group, paper: 'p', url: 'u', preset: null, fits: 'ok', switch: null,
	title: { ko: `${name} 요약`, en: `${name} summary` },
	idea: { ko: '', en: '' }, metric: { ko: '', en: '' }, cautions: [],
});

type Config = Record<string, unknown>;

const run = (experiment: number, config: Config, val: number | null): LmRunRow => ({
	experiment, seed: 1, status: 'done', final: null, kind: 'pretrain', note: '', config,
	created: '', loss: null, steps: null, val_loss: val, tokens_per_s: null,
});

describe('technique switches', () =>
{
	it('reads presets under the written config', () =>
	{
		expect(isOn({ preset: 'modern' }, 'model.rope')).toBe(true);
		expect(isOn({ preset: 'gpt2' }, 'model.rope')).toBe(false);
		expect(isOn({ preset: 'modern', optimizer: 'adamw' }, 'optimizer=muon')).toBe(false);
		expect(isOn({ preset: 'gpt2', model: { moe: { balance: 'bias' } } }, 'model.moe.balance=bias')).toBe(true);
		expect(isOn({ preset: 'gpt2', model: { moe: null } }, 'model.moe')).toBe(false);
	});

	it('turns a switch on in the draft and moves SFT drafts to scratch', () =>
	{
		const sft = DEFAULT_RECIPE;
		expect(turnOn(sft, 'model.mla').arch.mla).toEqual({ latent: null });
		expect(turnOn(sft, 'model.gated_attention=element').arch.gated_attention).toBe('element');
		const gated = turnOn(sft, 'model.gated_attention');
		expect(gated.method).toBe('scratch');
		expect(gated.arch.gated_attention).toBe(true);
		expect(turnOn(gated, 'model.moe').arch.moe?.experts).toBe(8);
		expect(turnOn(gated, 'model.moe.balance=aux').arch.moe?.balance).toBe('aux');
		const plain = withMethod(sft, 'scratch');
		expect(turnOn({ ...plain, arch: { ...plain.arch, kv_heads: null } }, 'model.kv_heads').arch.kv_heads).toBe(3);
		expect(turnOn(plain, 'schedule=cosine').schedule).toBe('cosine');
	});

	it('splits finished scratch runs by the switch, best first', () =>
	{
		const runs = [
			run(1, { preset: 'gpt2' }, 3.6),
			run(2, { preset: 'modern' }, 3.4),
			run(3, { preset: 'modern' }, 3.2),
			run(4, { preset: 'modern' }, null),
			{ ...run(6, { preset: 'modern' }, 3.0), status: 'running' },
			{ ...run(5, {}, 2.1), kind: 'sft' as const },
		];
		const { on, off } = triedRuns(runs, 'model.rope');
		expect(on.map((row) => row.experiment)).toEqual([3, 2]);
		expect(off.map((row) => row.experiment)).toEqual([1]);
	});

	it('finds cards by name, summary and group', () =>
	{
		const cards = [card('rope', 'RoPE', 'arch'), card('muon', 'Muon', 'train')];
		expect(findTechniques(cards, 'mu', null).map((one) => one.id)).toEqual(['muon']);
		expect(findTechniques(cards, '요약', 'arch').map((one) => one.id)).toEqual(['rope']);
		expect(findTechniques(cards, '', 'moe')).toEqual([]);
	});
});

describe('MoE parameters', () =>
{
	it('grows total parameters but keeps per-token parameters near dense', () =>
	{
		const arch = withMethod(DEFAULT_RECIPE, 'scratch').arch;
		const moe = { ...arch, moe: { experts: 8, top_k: 2, shared: 0, balance: 'bias' as const } };
		expect(gptParams(moe)).toBeGreaterThan(gptParams(arch) * 1.5);
		expect(gptParams(moe, 32000, true) / gptParams(arch)).toBeCloseTo(1, 1);
		const gate = gptParams({ ...arch, gated_attention: true }) - gptParams(arch);
		expect(gate).toBe(arch.layers * 384 * 6);
		// 학습 코어 Gpt 의 파라미터 수에서 정규화 층 배율 5,760 개(13 × 384 + 6 × 2 × 64)만 빼고 같아요
		const norms = 5760;
		expect(gptParams(arch)).toBe(21730944 - norms);
		const big = { experts: 8, top_k: 2, shared: 1, balance: 'bias' as const };
		expect(gptParams({ ...arch, gated_attention: true, moe: big })).toBe(34591872 - norms);
		const one = { experts: 4, top_k: 1, shared: 0, balance: 'bias' as const };
		expect(gptParams({ ...arch, moe: one })).toBe(42973824 - norms);
	});

	it('counts element gates, MLA and Gated DeltaNet like the core', () =>
	{
		const arch = withMethod(DEFAULT_RECIPE, 'scratch').arch;
		// 학습 코어 Gpt 의 파라미터 수에서 정규화 층 배율만 뺀 값이에요
		expect(gptParams({ ...arch, gated_attention: 'element' })).toBe(22609920);
		expect(gptParams({ ...arch, mla: { latent: null } })).toBe(22831104);
		expect(gptParams({ ...arch, mla: { latent: 64 }, gated_attention: true })).toBe(22623744);
		expect(gptParams({ ...arch, deltanet: true })).toBe(23491614);
		expect(gptParams({ ...arch, deltanet: true, layers: 8 })).toBe(26990628);
	});
});
