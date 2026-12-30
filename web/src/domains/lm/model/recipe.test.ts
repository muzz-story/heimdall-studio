import { describe, expect, it } from 'vitest';

import {
	adapterName,
	DEFAULT_RECIPE,
	differing,
	estimateSeconds,
	estimateVram,
	fitOf,
	flatten,
	fromConfig,
	gptParams,
	histogram,
	missing,
	paceOf,
	rolloutVram,
	stageLabel,
	toConfig,
	dpoStart,
	withObjective,
	totalSteps,
	toYaml,
	withMethod,
} from './recipe';
import { toCsv, toggle } from './runs';

describe('recipe', () =>
{
	it('SFT 초안은 학습 코어 config 모양이고 다시 읽으면 같은 값이에요', () =>
	{
		const recipe = { ...DEFAULT_RECIPE, train: 'lm/sft/a/train.jsonl', eval: 'lm/sft/a/eval.jsonl' };
		const config = toConfig(recipe);
		expect(config).toMatchObject({ base: 'Qwen/Qwen3-0.6B', method: 'qlora', lora: { r: 16, alpha: 32 }, epochs: 3 });
		expect(config).not.toHaveProperty('steps');
		expect(toConfig(fromConfig('sft', config))).toEqual(config);
	});

	it('목록의 VLM 을 고르면 config 에 vision 이 들어가고 어댑터로만 학습해요', () =>
	{
		const recipe = { ...DEFAULT_RECIPE, base: 'Qwen/Qwen3-VL-2B-Instruct', train: 'x', packing: true };
		const config = toConfig(recipe);
		expect(config).toMatchObject({ vision: true });
		expect(config).not.toHaveProperty('packing');
		expect(missing(recipe)).toBeNull();
		expect(missing({ ...withObjective(recipe, 'dpo'), train: 'votes-images.jsonl' })).toBeNull();
		expect(missing({ ...recipe, method: 'full' })).toContain('VLM');
		// 이미지 투표는 이미지를 보는 베이스 · 어댑터로, 글 투표는 그대로 DPO 를 준비해요
		const full = { ...DEFAULT_RECIPE, method: 'full' as const, adapter: 'x' };
		expect(dpoStart(full, true)).toMatchObject({ base: 'Qwen/Qwen3-VL-2B-Instruct', method: 'qlora', objective: 'dpo', adapter: '' });
		expect(dpoStart(DEFAULT_RECIPE, false)).toMatchObject({ base: 'Qwen/Qwen3-0.6B', objective: 'dpo' });
		// 이미지 문제의 GRPO 는 vLLM 을 못 써요
		expect(toConfig({ ...withObjective(recipe, 'grpo'), vllm: true })).not.toHaveProperty('vllm');
		expect(toConfig(DEFAULT_RECIPE)).not.toHaveProperty('vision');
	});

	it('처음부터 학습으로 바꾸면 학습률 · 배치가 바뀌고 config 에 구조가 들어가요', () =>
	{
		const recipe = { ...withMethod(DEFAULT_RECIPE, 'scratch'), dataset: 'lm/datasets/ko' };
		const config = toConfig(recipe);
		expect(config).toMatchObject({ dataset: 'lm/datasets/ko', preset: 'modern', learning_rate: 6e-4, optimizer: 'muon' });
		expect(config).not.toHaveProperty('base');
		expect(toConfig(fromConfig('pretrain', config))).toEqual(config);
		expect(withMethod(recipe, 'qlora').learning_rate).toBe(2e-4);
	});

	it('빠진 데이터 · 스텝 수를 알려줘요', () =>
	{
		expect(missing(DEFAULT_RECIPE)).toContain('4');
		expect(missing({ ...DEFAULT_RECIPE, train: 'x' })).toBeNull();
		expect(totalSteps(DEFAULT_RECIPE)).toBeNull();
		expect(totalSteps({ ...DEFAULT_RECIPE, count: 100 })).toBe(13 * 3);
	});

	it('작은 GPT 파라미터 · VRAM 을 어림해요', () =>
	{
		const scratch = withMethod(DEFAULT_RECIPE, 'scratch');
		// 6층 384폭 Modern + 어휘 32,000 은 약 21.7M 이에요
		expect(gptParams(scratch.arch) / 1e6).toBeCloseTo(21.7, 1);
		expect(estimateVram(DEFAULT_RECIPE)).toBeLessThan(estimateVram({ ...DEFAULT_RECIPE, method: 'lora' }));
		expect([fitOf(4, 8), fitOf(7, 8), fitOf(9, 8), fitOf(1, undefined)]).toEqual(['ok', 'tight', 'no', null]);
	});

	it('토큰 길이를 컨텍스트 경계로 나눠 세요', () =>
	{
		const bins = histogram([10, 120, 130, 300], 256, 2);
		expect(bins.map((bin) => [bin.from, bin.count, bin.over]))
			.toEqual([[0, 2, false], [128, 1, false], [256, 1, true]]);
		expect(histogram([], 256)).toEqual([]);
		expect(histogram([10], 256, 2).map((bin) => bin.count)).toEqual([1, 0]);
	});

	it('설정 차이 · YAML · CSV', () =>
	{
		const a = flatten({ lora: { r: 16 }, lr: 1 });
		const b = flatten({ lora: { r: 32 }, lr: 1 });
		expect(differing([a, b])).toEqual(['lora.r']);
		expect(toYaml({ lora: { r: 16, targets: ['q', 'k'] } })).toBe('lora:\n  r: 16\n  targets: ["q", "k"]');
		expect(toggle(['1-1'], '1-1')).toEqual([]);
		expect(toggle(['a', 'b', 'c', 'd', 'e'], 'f')).toHaveLength(5);
		const row = { experiment: 1, seed: 1, kind: 'sft' as const, status: 'done', final: null, note: 'a, "b"', config: { train: 't' }, created: '', loss: 1, steps: 2, val_loss: null, tokens_per_s: null };
		expect(toCsv([row]).split('\n')[1]).toBe('1,1,sft,done,,t,1,,2,"a, ""b""",');
	});
});

describe('full fine-tuning · packing · time', () =>
{
	it('full drops the adapter, lowers the rate and needs far more memory', () =>
	{
		const full = withMethod(DEFAULT_RECIPE, 'full');
		expect([full.learning_rate, full.batch_size]).toEqual([2e-5, 1]);
		expect(toConfig(full)).not.toHaveProperty('lora');
		const lora = { ...withMethod(DEFAULT_RECIPE, 'lora'), batch_size: 1 };
		expect(estimateVram(full)).toBeGreaterThan(estimateVram(lora) + 3);
		expect(withMethod(full, 'qlora').learning_rate).toBe(2e-4);
	});

	it('adds the vLLM share only for text GRPO with vLLM on', () =>
	{
		const grpo = { ...withObjective(DEFAULT_RECIPE, 'grpo'), vllm: true };
		expect(rolloutVram(grpo, 8)).toBeCloseTo(2.8);
		expect(rolloutVram({ ...grpo, vllm: false }, 8)).toBe(0);
		expect(rolloutVram({ ...grpo, base: 'Qwen/Qwen3-VL-2B-Instruct' }, 8)).toBe(0);
		expect(rolloutVram(grpo, undefined)).toBe(0);
	});

	it('packing fits several short chats in one row', () =>
	{
		const recipe = { ...DEFAULT_RECIPE, count: 800, tokens: 100 };
		expect(totalSteps(recipe)).toBe(100 * 3);
		expect(totalSteps({ ...recipe, packing: true })).toBe(10 * 3);
		expect(toConfig({ ...recipe, packing: true })).toHaveProperty('packing', true);
	});

	it('time comes from a past run with the same base and method', () =>
	{
		const recipe = { ...DEFAULT_RECIPE, count: 800, tokens: 100 };
		const runs = [
			{ kind: 'sft' as const, config: { base: recipe.base, method: 'qlora' }, tokens_per_s: 1000 },
			{ kind: 'sft' as const, config: { base: recipe.base, method: 'lora' }, tokens_per_s: 9 },
		];
		expect(paceOf(recipe, runs)).toBe(1000);
		expect(estimateSeconds(recipe, 1000)).toBe(300 * 8 * 100 / 1000);
		expect(estimateSeconds({ ...recipe, tokens: null }, 1000)).toBeNull();
		expect(paceOf({ ...recipe, base: 'x/y' }, runs)).toBeNull();
	});
});

describe('DPO · continuing an adapter', () =>
{
	const adapter = '/data/heimdall/lm/experiments/003/runs/seed-1/final';

	it('switching to DPO clears chat data, halves the rows and writes objective · beta · adapter', () =>
	{
		const sft = { ...DEFAULT_RECIPE, train: 'lm/sft/a/train.jsonl', packing: true, adapter };
		const dpo = { ...withObjective(sft, 'dpo'), train: 'lm/dpo/votes-1.jsonl' };
		expect([dpo.train, dpo.eval, dpo.packing, dpo.batch_size])
			.toEqual(['lm/dpo/votes-1.jsonl', '', false, 1]);
		const config = toConfig(dpo);
		expect([config.objective, config.beta, config.adapter, config.packing])
			.toEqual(['dpo', 0.1, adapter, undefined]);
		expect(fromConfig('sft', config)).toMatchObject({ objective: 'dpo', adapter, beta: 0.1 });
		const pairs = estimateVram({ ...dpo, batch_size: 2 });
		expect(pairs).toBeGreaterThan(estimateVram({ ...sft, batch_size: 2 }));
		expect(missing({ ...dpo, train: '' })).toContain('선호 쌍');
		expect(withObjective(dpo, 'sft')).toMatchObject({ objective: 'sft', train: '', learning_rate: 2e-4 });
	});

	it('SimPO writes its gamma and reads back; DPO leaves gamma out', () =>
	{
		const simpo = { ...withObjective(DEFAULT_RECIPE, 'dpo'), preference: 'simpo' as const, beta: 2 };
		const config = toConfig(simpo);
		expect([config.preference, config.beta, config.gamma]).toEqual(['simpo', 2, 0.5]);
		expect(fromConfig('sft', config)).toMatchObject({ preference: 'simpo', beta: 2, gamma: 0.5 });
		expect(toConfig(withObjective(DEFAULT_RECIPE, 'dpo')).gamma).toBeUndefined();
	});

	it('full fine-tuning and from scratch drop the adapter; scratch is never DPO', () =>
	{
		const dpo = { ...withObjective(DEFAULT_RECIPE, 'dpo'), adapter };
		expect(withMethod(dpo, 'full')).toMatchObject({ adapter: '', objective: 'dpo' });
		expect(withMethod(dpo, 'scratch')).toMatchObject({ adapter: '', objective: 'sft' });
		expect(withMethod(dpo, 'lora').adapter).toBe(adapter);
		expect(adapterName(adapter)).toContain('#3');
		expect(adapterName('/x/y')).toBe('/x/y');
	});
});

describe('GRPO', () =>
{
	const adapter = 'lm/experiments/003/runs/seed-1/final';
	const grpo = {
		...withObjective({ ...DEFAULT_RECIPE, adapter }, 'grpo'),
		train: 'lm/grpo/arithmetic/train.jsonl',
		count: 400,
	};

	it('writes the checkers, group and answer length; steps count problems per step', () =>
	{
		expect([grpo.batch_size, grpo.grad_accum, grpo.beta, grpo.packing])
			.toEqual([4, 1, 0.04, false]);
		const config = toConfig({ ...grpo, rewards: ['answer', 'format'], packing: true });
		expect(config).toMatchObject({
			objective: 'grpo', beta: 0.04, group: 8, answer_tokens: 256, rewards: ['answer', 'format'], adapter,
		});
		expect(config.packing).toBeUndefined();
		expect(config).not.toHaveProperty('clip');
		expect(fromConfig('sft', config)).toMatchObject({ objective: 'grpo', group: 8, rewards: ['answer', 'format'] });
		const fast = toConfig({ ...grpo, updates: 2, clip: 0.1, vllm: true });
		expect(fast).toMatchObject({ updates: 2, clip: 0.1, vllm: true });
		expect(toConfig(fromConfig('sft', fast))).toEqual(fast);
		expect(totalSteps({ ...grpo, grad_accum: 2 })).toBe(200);
		// 문제 400 × 답 8 × 256 토큰 ÷ 1000 tok/s
		expect(estimateSeconds(grpo, 1000)).toBe(400 * 8 * 256 / 1000);
		expect(missing({ ...grpo, train: '' })).toContain('문제');
	});

	it('full fine-tuning falls back to SFT; stage names', () =>
	{
		expect(withMethod(grpo, 'full')).toMatchObject({ method: 'full', objective: 'sft', adapter: '', train: '' });
		expect(withMethod(grpo, 'lora')).toMatchObject({ objective: 'grpo', adapter });
		expect([stageLabel('grpo'), stageLabel('dpo'), stageLabel(null), stageLabel('sft')])
			.toEqual(['GRPO', 'DPO', 'SFT', 'SFT']);
	});

	it('pace only comes from runs of the same stage', () =>
	{
		const runs = [
			{ kind: 'sft' as const, config: { base: grpo.base, method: 'qlora' }, tokens_per_s: 3000 },
			{ kind: 'sft' as const, config: { base: grpo.base, method: 'qlora', objective: 'grpo' }, tokens_per_s: 90 },
		];
		expect(paceOf(grpo, runs)).toBe(90);
		expect(paceOf({ ...grpo, objective: 'sft' }, runs)).toBe(3000);
	});
});

describe('자기 개선 (ReST-EM)', () =>
{
	const rest = {
		...withObjective({ ...DEFAULT_RECIPE, train: 'lm/grpo/arithmetic/train.jsonl' }, 'rest'),
		count: 400,
	};

	it('writes rounds; steps are rounds × round steps; saves at each round end', () =>
	{
		expect([rest.learning_rate, rest.group, rest.packing]).toEqual([1e-4, 4, false]);
		const config = toConfig({ ...rest, rounds: 2, round_steps: 30, vllm: true });
		expect(config).toMatchObject({
			objective: 'rest', rounds: 2, round_steps: 30, round_problems: 200, group: 4, save_every: 30, vllm: true, eval_problems: 32,
		});
		expect(config).not.toHaveProperty('rewards');
		expect(config).not.toHaveProperty('epochs');
		expect(toConfig(fromConfig('sft', config))).toEqual(config);
		expect(totalSteps(rest)).toBe(150);
		// 풀기 3바퀴 × 200문제 × 답 4 × 256 + 배우기 150스텝 × 실질 배치 8 × (256 + 128)
		expect(estimateSeconds(rest, 1000)).toBe((3 * 200 * 4 * 256 + 150 * 8 * 384) / 1000);
		expect(missing({ ...rest, train: '' })).toContain('문제');
		expect(withMethod(rest, 'full')).toMatchObject({ objective: 'sft' });
		expect(stageLabel('rest')).toBe('ReST-EM');
	});
});

describe('자기 대국 (SPIN)', () =>
{
	const spin = {
		...withObjective({ ...DEFAULT_RECIPE, train: 'lm/sft/mine/train.jsonl' }, 'spin'),
		count: 400,
		tokens: 300,
	};

	it('writes DPO rounds from chat files; no epochs; full falls back to SFT', () =>
	{
		const { learning_rate, beta, batch_size, packing } = spin;
		expect([learning_rate, beta, batch_size, packing]).toEqual([1e-5, 0.1, 1, false]);
		const config = toConfig({ ...spin, rounds: 2, round_steps: 20, vllm: true });
		expect(config).toMatchObject({
			objective: 'spin', beta: 0.1, rounds: 2, round_steps: 20, round_problems: 200, save_every: 20, vllm: true,
		});
		expect(config).not.toHaveProperty('group');
		expect(config).not.toHaveProperty('eval_problems');
		expect(config).not.toHaveProperty('epochs');
		expect(toConfig(fromConfig('sft', config))).toEqual(config);
		expect(totalSteps(spin)).toBe(150);
		// 답 쓰기 3바퀴 × 200대화 × 256 + 배우기 150스텝 × 실질 배치 8 × 쌍 2줄 × 대화 300토큰
		expect(estimateSeconds(spin, 1000)).toBe((3 * 200 * 256 + 150 * 8 * 2 * 300) / 1000);
		expect(missing({ ...spin, train: '' })).toContain('대화');
		expect(withMethod(spin, 'full')).toMatchObject({ objective: 'sft' });
		expect(stageLabel('spin')).toBe('SPIN');
	});
});

describe('자기 보상 (Self-Rewarding)', () =>
{
	it('writes judged DPO rounds with answers per question', () =>
	{
		const judged = withObjective({ ...DEFAULT_RECIPE, train: 'lm/sft/mine/train.jsonl' }, 'self_reward');
		expect([judged.learning_rate, judged.beta, judged.group]).toEqual([1e-5, 0.1, 4]);
		const config = toConfig({ ...judged, rounds: 2, round_steps: 20 });
		expect(config).toMatchObject({ objective: 'self_reward', beta: 0.1, group: 4, rounds: 2, save_every: 20 });
		expect(config).not.toHaveProperty('eval_problems');
		expect(toConfig(fromConfig('sft', config))).toEqual(config);
		expect(missing({ ...judged, train: '' })).toContain('대화');
		expect(withMethod(judged, 'full')).toMatchObject({ objective: 'sft' });
		expect(stageLabel('self_reward')).toBe('Self-Rewarding');
	});

	it('carries the judge gap, new questions and past rounds', () =>
	{
		const judged = withObjective({ ...DEFAULT_RECIPE, train: 'x.jsonl' }, 'self_reward');
		const config = toConfig({ ...judged, judge_gap: 0.2, new_questions: 16, past_rounds: 1 });
		expect(config).toMatchObject({ judge_gap: 0.2, new_questions: 16, past_rounds: 1 });
		expect(toConfig(fromConfig('sft', config))).toEqual(config);
		const spin = toConfig(withObjective({ ...DEFAULT_RECIPE, train: 'x.jsonl' }, 'spin'));
		expect(spin).toMatchObject({ past_rounds: 1 });
		expect(spin).not.toHaveProperty('judge_gap');
	});

	it('sends the image size only for image models', () =>
	{
		const seeing = { ...DEFAULT_RECIPE, base: 'Qwen/Qwen3-VL-2B-Instruct', train: 'v.jsonl' };
		const config = toConfig({ ...seeing, image_side: 896 });
		expect(config).toMatchObject({ vision: true, image_pixels: 896 * 896 });
		expect(fromConfig('sft', config).image_side).toBe(896);
		expect(toConfig({ ...DEFAULT_RECIPE, train: 'x.jsonl' })).not.toHaveProperty('image_pixels');
	});
});
