import { describe, expect, it } from 'vitest';

import { callSnippet, defaultName, type ExportRow, servable, tryCommand } from './export';

const ROW: ExportRow = {
	name: 'qwen3-0.6b-exp3-q4_k_m',
	state: 'done',
	error: null,
	format: 'gguf',
	quant: 'Q4_K_M',
	experiment: 3,
	seed: 1,
	size: 400,
	path: '/d/lm/exports/qwen3-0.6b-exp3-q4_k_m',
	gguf: '/d/lm/exports/qwen3-0.6b-exp3-q4_k_m/model-Q4_K_M.gguf',
	vision: false,
	licenses: ['LICENSE'],
	upload: null,
};

describe('export', () =>
{
	it('names an export from the base, experiment and quantization', () =>
	{
		expect(defaultName('Qwen/Qwen3-0.6B', 3, 'gguf', 'Q4_K_M')).toBe('qwen3-0.6b-exp3-q4_k_m');
		expect(defaultName('Qwen/Qwen3-0.6B', 3, 'adapter', 'Q4_K_M')).toBe('qwen3-0.6b-exp3-adapter');
		expect(defaultName(null, 1, 'merged', 'Q8_0')).toBe('model-exp1-merged');
		expect(defaultName(null, 1, 'gguf', 'Q8_0', 40)).toBe('model-exp1-step40-q8_0');
	});

	it('gives a command to try each format', () =>
	{
		expect(tryCommand(ROW)).toContain(`llama-cli -m ${ROW.gguf}`);
		expect(tryCommand({ ...ROW, format: 'adapter', gguf: null })).toContain('AutoPeftModelForCausalLM');
		expect(tryCommand({ ...ROW, format: 'merged', gguf: null })).toContain('AutoModelForCausalLM.from_pretrained');
		expect(tryCommand({ ...ROW, vision: true })).toContain(`--mmproj ${ROW.path}/mmproj-F16.gguf`);
		expect(tryCommand({ ...ROW, format: 'merged', gguf: null, vision: true })).toContain('AutoProcessor');
	});

	it('writes the key as an environment variable, never a value', () =>
	{
		const url = 'http://127.0.0.1:8501/v1';
		expect(callSnippet('curl', url, 'm', true)).toContain('Bearer $HEIMDALL_LM_SERVE_KEY');
		expect(callSnippet('curl', url, 'm', false)).not.toContain('Authorization');
		expect(callSnippet('python', url, 'm', true)).toContain('os.environ["HEIMDALL_LM_SERVE_KEY"]');
		expect(callSnippet('js', url, 'm', false)).toContain("apiKey: 'none'");
	});

	it('serves GGUF on the CPU and merged models or adapters on the GPU', () =>
	{
		const merged: ExportRow = { ...ROW, name: 'full', format: 'merged', quant: null, gguf: null };
		const adapter: ExportRow = { ...merged, name: 'lora', format: 'adapter' };
		const rows = [ROW, merged, adapter];
		expect(servable(rows, 'cpu')).toEqual([ROW]);
		expect(servable(rows, 'gpu')).toEqual([merged, adapter]);
		expect(servable([{ ...merged, state: 'running' }], 'gpu')).toEqual([]);
	});
});
