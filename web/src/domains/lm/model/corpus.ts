// 말뭉치 화면 규칙이에요: 데이터셋을 말뭉치마다 묶어 어휘 크기를 견주고, 아직 안 만든 크기를 골라요.

import type { CorpusDataset } from '../api/recipeApi';

/** 비교해 볼 어휘 크기예요 (설계의 8k · 32k · 64k + 16k). */
export const VOCAB_SIZES: readonly number[] = [8000, 16000, 32000, 64000];

/** 임베딩 파라미터를 셀 때 쓰는 폭이에요 (기본 작은 GPT 의 d_model). */
export const EMBED_WIDTH = 384;

/** 말뭉치 하나에서 만든 데이터셋들이에요. name 이 있으면 정리한 말뭉치라 다른 크기로 다시 만들 수 있어요. */
export interface VocabGroup
{
	corpus: string;
	name: string | null;
	rows: CorpusDataset[];
	missing: number[];
}

/** 정리한 말뭉치 경로(lm/clean/<이름>.parquet)의 이름이에요. 아니면 null. */
export function cleanName(corpus: string): string | null
{
	return /^lm\/clean\/([\w.-]+)\.parquet$/.exec(corpus)?.[1] ?? null;
}

/** 데이터셋을 말뭉치마다 묶어요 (어휘 크기 순). */
export function vocabGroups(datasets: CorpusDataset[]): VocabGroup[]
{
	const groups = new Map<string, CorpusDataset[]>();
	for (const row of datasets)
	{
		groups.set(row.corpus, [...(groups.get(row.corpus) ?? []), row]);
	}
	return [...groups].map(([corpus, rows]) =>
	{
		const sorted = rows.toSorted((left, right) => left.vocab_size - right.vocab_size);
		const name = cleanName(corpus);
		const made = new Set(sorted.map((row) => row.vocab_size));
		const missing = name ? VOCAB_SIZES.filter((size) => !made.has(size)) : [];
		return { corpus, name, rows: sorted, missing };
	});
}

/** 어휘 크기 → 작은 GPT 의 임베딩 파라미터 수예요 (출력층과 같이 써요). */
export function embeddingParams(vocab: number, width = EMBED_WIDTH): number
{
	return vocab * width;
}

/** 원본 폴더 이름에서 말뭉치 이름을 만들어요 (lm/corpora/kowiki → kowiki). */
export function corpusName(source: string): string
{
	return (source.split('/').pop() ?? '').replace(/[^\p{L}\p{N}_.-]/gu, '-').slice(0, 60);
}
