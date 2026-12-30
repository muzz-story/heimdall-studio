import { describe, expect, it } from 'vitest';

import { studioOf } from './routes';

describe('studioOf', () =>
{
	it('puts each screen in its studio and the launcher in none', () =>
	{
		expect(studioOf('home')).toBeNull();
		expect(studioOf('lm')).toBe('lm');
		expect(studioOf('review')).toBe('stt');
		expect(studioOf('train')).toBe('stt');
	});
});
