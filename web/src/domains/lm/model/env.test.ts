import { describe, expect, it } from 'vitest';

import { fitTable, SIZES } from './env';

describe('fitTable', () =>
{
	it('fits small QLoRA and rules out big full fine-tuning on 8GB', () =>
	{
		const rows = fitTable(8);
		const qlora = rows.find((row) => row.method === 'qlora');
		const full = rows.find((row) => row.method === 'full');
		expect(qlora?.fits[0]).toBe('ok');
		expect(full?.fits.at(-1)).toBe('no');
		const sizes = SIZES.length;
		expect(rows.map((row) => row.fits.length)).toEqual([sizes, sizes, sizes, 1]);
		expect(rows.at(-1)?.params).toBeGreaterThan(1e6);
	});

	it('leaves verdicts empty without a GPU', () =>
	{
		const fits = fitTable(undefined).flatMap((row) => row.fits);
		expect(fits.every((fit) => fit === null)).toBe(true);
	});
});
