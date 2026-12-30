import { describe, expect, it } from 'vitest';

import {
	configOf, evalBeside, experimentTitle, lossSeries, phaseOf, preferenceSeries, rewardSeries,
} from './train';
import type { LmExperiment, LmJob } from './types';

function job(values: Partial<LmJob>): LmJob
{
	return {
		id: 1, kind: 'lm_sft', input: { experiment: 1, seed: 1 }, status: 'running', progress: null,
		result: null, error: null, created: '', started: null, finished: null, ...values,
	};
}

describe('lm train', () =>
{
	it('tells memory failures and smaller-batch retries apart', () =>
	{
		expect(phaseOf(job({ status: 'failed', error: 'OutOfMemoryError: CUDA out of memory' }))).toBe('oom');
		expect(phaseOf(job({ status: 'failed', error: 'ValueError' }))).toBe('failed');
		expect(phaseOf(job({ input: { experiment: 1, seed: 1, batch_size: 1 } }))).toBe('retrying');
		expect(phaseOf(job({ status: 'queued' }))).toBe('queued');
		expect(phaseOf(job({ status: 'done', input: { experiment: 1, seed: 1, batch_size: 1 } }))).toBe('done');
	});

	it('names experiments by kind and data', () =>
	{
		const base = { id: 1, note: '', created_by: null, created: '', runs: [], last_job: null };
		const sftConfig = { base: 'Qwen/Qwen3-0.6B', train: 'lm/sft/aya-ko/train.jsonl' };
		const sft: LmExperiment = { ...base, kind: 'sft', config: sftConfig };
		const scratchConfig = { preset: 'modern', dataset: 'lm/datasets/kowiki-32k' };
		const scratch: LmExperiment = { ...base, kind: 'pretrain', config: scratchConfig };
		expect(experimentTitle(sft)).toBe('SFT · Qwen/Qwen3-0.6B · aya-ko');
		const dpo = { ...sft, config: { ...sft.config, objective: 'dpo' } };
		expect(experimentTitle(dpo)).toBe('DPO · Qwen/Qwen3-0.6B · aya-ko');
		expect(experimentTitle(scratch)).toBe('처음부터 · modern · kowiki-32k');
	});

	it('draws training loss per log line and eval loss per checkpoint', () =>
	{
		const rows = [
			{ step: 10, of: 20, eta_s: 1, vram_gb: 1, loss: 3 },
		];
		const extra = { learning_rate: 1, grad_norm: 1, tokens_per_s: 1 };
		const full = rows.map((row) => ({ ...row, ...extra }));
		const checkpoints = [
			{ step: 0, val_loss: 4, samples: [] },
			{ step: 10, val_loss: null, samples: [] },
		];
		expect(lossSeries(full, checkpoints)).toEqual([[{ x: 10, y: 3 }], [{ x: 0, y: 4 }]]);
		expect(rewardSeries(full, checkpoints)).toBeNull();
		const grpo = full.map((row) => ({ ...row, reward: 0.4 }));
		const solved = [{ step: 10, val_loss: null, val_solved: 0.5, samples: [] }];
		expect(rewardSeries(grpo, solved)).toEqual([[{ x: 10, y: 0.4 }], [{ x: 10, y: 0.5 }]]);
		expect(preferenceSeries(full)).toBeNull();
		const dpo = full.map((row) => ({ ...row, accuracy: 0.75, margin: 1.5 }));
		expect(preferenceSeries(dpo)).toEqual([[{ x: 10, y: 0.75 }], [{ x: 10, y: 1.5 }]]);
	});

	it('turns the form into a config and finds the eval file', () =>
	{
		const form = { kind: 'sft' as const, data: 'a/train.jsonl', evalData: '', preset: 'modern' as const, base: 'Q/q', length: 2, note: '' };
		expect(configOf(form)).toEqual({ base: 'Q/q', train: 'a/train.jsonl', eval: null, epochs: 2 });
		expect(configOf({ ...form, kind: 'pretrain', data: 'd' })).toEqual({ dataset: 'd', preset: 'modern', steps: 2 });
		expect(evalBeside('a/train.jsonl', ['a/train.jsonl', 'a/eval.jsonl'])).toBe('a/eval.jsonl');
		expect(evalBeside('a/train.jsonl', ['a/train.jsonl'])).toBe('');
	});
});
