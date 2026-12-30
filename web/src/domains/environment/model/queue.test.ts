import { describe, expect, it } from 'vitest';

import { canMove, jobStudio, outOfMemory, type QueueJob, queuePlaces, tookSeconds } from './queue';

function job(id: number, resource: 'cpu' | 'gpu', values: Partial<QueueJob> = {}): QueueJob
{
	return {
		id, kind: 'train', input: {}, resource, status: 'queued', progress: null, error: null,
		created_by: null, created: '', started: null, finished: null, ...values,
	};
}

describe('queue', () =>
{
	const [first, second, third] = [job(3, 'gpu'), job(1, 'cpu'), job(2, 'gpu')];
	const queued = [first, second, third];

	it('numbers each resource line on its own', () =>
	{
		expect([...queuePlaces(queued)]).toEqual([[3, 1], [1, 1], [2, 2]]);
	});

	it('moves only inside the same resource line', () =>
	{
		expect(canMove(queued, first)).toEqual({ up: false, down: true });
		expect(canMove(queued, second)).toEqual({ up: false, down: false });
		expect(canMove(queued, third)).toEqual({ up: true, down: false });
	});

	it('tells studios, memory failures and duration', () =>
	{
		expect(jobStudio('lm_sft')).toBe('LM');
		expect(jobStudio('train')).toBe('STT');
		expect(outOfMemory(job(1, 'gpu', { status: 'failed', error: 'OutOfMemoryError: CUDA' }))).toBe(true);
		expect(outOfMemory(job(1, 'gpu', { status: 'failed', error: 'ValueError' }))).toBe(false);
		const ran = job(1, 'gpu', { started: '2026-12-24T10:00:00Z', finished: '2026-12-24T10:02:30Z' });
		expect(tookSeconds(ran)).toBe(150);
		expect(tookSeconds(job(1, 'gpu'))).toBeNull();
	});
});
