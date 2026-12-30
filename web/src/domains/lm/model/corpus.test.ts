import { describe, expect, it } from 'vitest';

import type { CorpusDataset } from '../api/recipeApi';
import { cleanName, corpusName, embeddingParams, vocabGroups } from './corpus';

function row(path: string, corpus: string, vocab: number): CorpusDataset
{
	return { path, tokenizer: `${path}/tokenizer.json`, corpus, vocab_size: vocab, documents: 1, characters: 10, tokens_per_char: 0.5 };
}

describe('corpus', () =>
{
	it('groups datasets by corpus and lists sizes still to build for cleaned corpora', () =>
	{
		const groups = vocabGroups([
			row('lm/datasets/wiki-32k', 'lm/clean/wiki.parquet', 32000),
			row('lm/datasets/kowiki-32k', 'lm/corpora/kowiki', 32000),
			row('lm/datasets/wiki-8k', 'lm/clean/wiki.parquet', 8000),
		]);
		type Group = (typeof groups)[number];
		const sizes = (group: Group): number[] => group.rows.map((one) => one.vocab_size);
		expect(groups.map((group) => [group.name, sizes(group), group.missing])).toEqual([
			['wiki', [8000, 32000], [16000, 64000]],
			[null, [32000], []],
		]);
	});

	it('names corpora and counts embedding parameters', () =>
	{
		expect(cleanName('lm/clean/a-b.parquet')).toBe('a-b');
		expect(cleanName('/abs/x.parquet')).toBeNull();
		expect(corpusName('lm/corpora/한국 위키')).toBe('한국-위키');
		expect(corpusName('lm/corpora/kowiki')).toBe('kowiki');
		expect(embeddingParams(32000)).toBe(12288000);
	});
});
