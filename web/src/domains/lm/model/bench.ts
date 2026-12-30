import { BASIS } from './env';
import { CATALOG, estimateVram, type Fit, fitOf, type Method, withMethod } from './recipe';

/** 공개 모델 하나의 구조 · 라이선스 · 크기예요 (GET /api/lm/bench/spec, Hugging Face 에서 읽어요). */
export interface Spec
{
	name: string;
	/** 만든 곳 (Hugging Face 조직). */
	author: string;
	/** Hugging Face 에 올린 날 (ISO). 출시일로 봐요. */
	created: string | null;
	license: string | null;
	/** 약관 승인 · 토큰이 있어야 받는 모델이에요. 토큰이 없으면 config 가 false 라 구조 칸이 비어요. */
	gated: boolean;
	pipeline: string | null;
	downloads: number | null;
	/** 가중치 파라미터 수 (safetensors 기준, 임베딩 포함). */
	params: number | null;
	/** safetensors 파일 크기 합 (받는 크기). */
	bytes: number | null;
	config: boolean;
	model_type: string | null;
	vision: boolean;
	layers: number | null;
	hidden: number | null;
	heads: number | null;
	kv_heads: number | null;
	context: number | null;
	vocab: number | null;
	/** MoE 전문가 수 (dense 면 null). */
	experts: number | null;
	experts_per_token: number | null;
}

/** 사람이 모델 카드 · 리더보드에서 옮겨 적은 점수예요. 출처 주소가 꼭 있어요. */
export interface BenchScore
{
	id: number;
	model: string;
	benchmark: string;
	score: number;
	source: string;
	note: string;
	created_by: string | null;
	created: string;
}

/** 이 PC 에서 재는 작업이에요 (lm_bench_eval). */
export interface BenchJob
{
	id: number;
	status: string;
	input: { model: string; data: string };
	error: string | null;
	created: string;
}

/** 묶은 벤치마크 이름이에요: 견줄 열쇠(benchKey) → 대표 이름. */
export type Aliases = Readonly<Record<string, string>>;

export interface Bench
{
	/** 화면에서 더한 모델 (기본 목록 말고). */
	models: string[];
	scores: BenchScore[];
	aliases: Aliases;
	jobs: BenchJob[];
	/** 이 PC(WSL) 메모리. CPU 로 GGUF 채팅이 되는지 판정에 써요. */
	ram_gb: number;
}

export const MUSE_GLIMMER = 'meta-models/Muse-Glimmer-1.5-30B';

/** 늘 보이는 모델이에요: 3단계에서 고를 수 있는 베이스 + 견줘 볼 큰 공개 모델 하나 (클라우드 기준). */
export const DEFAULT_BENCH: readonly string[] = [...CATALOG.map((model) => model.id), MUSE_GLIMMER];

/** 비교 목록이에요: 기본 목록 뒤에 더한 모델 (겹치면 한 번). */
export function benchList(added: readonly string[]): string[]
{
	return [...new Set([...DEFAULT_BENCH, ...added])];
}

/** GGUF Q4_K_M 크기 어림이에요 (파라미터당 약 4.85bit). */
export function ggufGb(params: number): number
{
	return params * 4.85 / 8 / 1e9;
}

export interface Fits
{
	qlora: Fit | null;
	lora: Fit | null;
	/** CPU 로 GGUF Q4_K_M 채팅 (llama.cpp, 메모리에 올려요). */
	gguf: Fit | null;
}

/** 이 PC 에서 되는지예요. 학습은 6단계 예상 VRAM 과 같은 계산을 기본 레시피로, 채팅은 메모리로 재요. */
export function fitsOf(
	spec: Spec,
	vramGb: number | undefined,
	ramGb: number | undefined,
): Fits | null
{
	if (!spec.params)
	{
		return null;
	}
	// 어휘를 모르면(승인 모델 · 토큰 없음) Qwen3 어휘로 어림해요
	const model = { params: spec.params / 1e9, vocab: spec.vocab ?? 151936 };
	const train = (method: Method): Fit | null =>
		fitOf(estimateVram(withMethod(BASIS, method), model), vramGb);
	// 대화 길이만큼의 KV 캐시 · 프로그램 몫으로 1GB 를 더해요
	return { qlora: train('qlora'), lora: train('lora'), gguf: fitOf(ggufGb(spec.params) + 1, ramGb) };
}

/** 점수 표예요: 벤치마크마다 모델별 점수 (같은 칸에 여럿이면 나중 것). */
export function scoreGrid(scores: readonly BenchScore[]): Map<string, Map<string, BenchScore>>
{
	const grid = new Map<string, Map<string, BenchScore>>();
	for (const score of scores)
	{
		const row = grid.get(score.benchmark) ?? new Map<string, BenchScore>();
		row.set(score.model, score);
		grid.set(score.benchmark, row);
	}
	return grid;
}

/** 모델 카드(README.md)의 표 하나예요 (GET /api/lm/bench/card). */
export interface CardTable
{
	title: string;
	headers: string[];
	rows: string[][];
}

export interface ModelCard
{
	/** 승인 모델에 HF 토큰이 없어서 카드를 못 읽었어요. */
	gated: boolean;
	tables: CardTable[];
}

/** 표에서 가져올 점수 한 줄이에요. */
export interface CardRow
{
	benchmark: string;
	score: number;
	note: string;
}

/** 칸 글이 숫자 하나(뒤에 % 는 돼요)일 때만 점수로 읽어요. "50.2 (2.6x)" · "N/A" 는 아니에요. */
export function parseScore(cell: string): number | null
{
	const match = /^[~≈]?\s*(-?\d+(?:\.\d+)?)\s*%?$/.exec(cell.replaceAll(',', '').trim());
	return match ? Number(match[1]) : null;
}

const tokens = (text: string): string[] => text.toLowerCase().split(/[^a-z0-9.]+/).filter(Boolean);
const SIZE = /^\d+(?:\.\d+)?[bm]$/;

function hasNumbers(table: CardTable, column: number): boolean
{
	return table.rows.some((row) => parseScore(row[column] ?? '') !== null);
}

/**
 * 이 모델의 점수 열을 어림해요: 머리 글이 모델 이름과 가장 많이 겹치는 숫자 열이에요.
 * 크기(1b · 360m)가 다른 열은 다른 모델이라 빼요. 두 낱말 넘게 겹치는 열이 없으면 null 이에요.
 */
export function guessScoreColumn(table: CardTable, model: string): number | null
{
	const want = tokens(model.split('/').pop() ?? model);
	const size = want.find((word) => SIZE.test(word));
	let best: number | null = null;
	let bestValue = 0;
	table.headers.forEach((header, index) =>
	{
		const have = tokens(header);
		const other = have.find((word) => SIZE.test(word));
		const overlap = have.filter((word) => want.includes(word)).length;
		// 겹치는 낱말이 같으면 덧붙은 낱말(bf16 · PTQ)이 적은 열이에요
		const value = overlap - 0.1 * (have.length - overlap);
		const sameSize = !size || !other || other === size;
		if (sameSize && overlap >= 2 && value > bestValue && hasNumbers(table, index))
		{
			best = index;
			bestValue = value;
		}
	});
	return best;
}

const TUNED = /(?:^|[-_])(?:instruct|it|chat)(?:[-_]|$)/i;
const BASE_TABLE = /\bbase\b|pre-?trained/i;

/**
 * 처음에 가져오기로 골라 둘 표인지예요: 이 모델 열이 있고, 대화용(Instruct · it) 모델이면 베이스 모델
 * 점수 표(제목에 Base · Pre-trained)는 빼요. 같은 카드에 둘 다 있으면 이름이 겹쳐서 베이스 값이 앞서요.
 */
export function startsOn(table: CardTable, model: string, scoreColumn: number | null): boolean
{
	return scoreColumn !== null && !(TUNED.test(model.split('/').pop() ?? '') && BASE_TABLE.test(table.title));
}

/** 벤치마크 이름 열이에요: 머리 글이 Benchmark → Metric · Task · Dataset 인 열, 없으면 첫 열이에요. */
export function guessNameColumn(table: CardTable): number
{
	const find = (pattern: RegExp): number =>
		table.headers.findIndex((header) => pattern.test(header));
	const named = find(/benchmark/i);
	const other = find(/^(metrics?|tasks?|datasets?|evaluation)$/i);
	return named >= 0 ? named : Math.max(other, 0);
}

const NOTE = /shot|metric|setting|mode/i;
const PART = /language|lang|subset|split/i;

/** 이름 · 점수 열 말고 메모(shot · metric) 나 이름 뒤에 붙일 것(언어)이 든 열이에요. */
function extraColumns(table: CardTable, skip: number[]): { notes: number[]; parts: number[] }
{
	const rest = table.headers.map((header, index) => ({ header, index }))
		.filter(({ index }) => !skip.includes(index));
	return {
		notes: rest.filter(({ header }) => NOTE.test(header)).map(({ index }) => index),
		parts: rest.filter(({ header }) => PART.test(header)).map(({ index }) => index),
	};
}

/**
 * 고른 열로 가져올 점수들이에요. 이름 칸이 비면 위 줄 이름을 이어 써요 (합친 칸).
 * 숫자가 아닌 칸 · 같은 이름이 두 번째 나온 줄은 빼요.
 */
export function cardRows(table: CardTable, nameColumn: number, scoreColumn: number): CardRow[]
{
	const { notes, parts } = extraColumns(table, [nameColumn, scoreColumn]);
	const rows: CardRow[] = [];
	let name = '';
	for (const row of table.rows)
	{
		name = row[nameColumn] || name;
		const score = parseScore(row[scoreColumn] ?? '');
		const extra = parts.map((index) => row[index]).filter(Boolean).join(' · ');
		const benchmark = (extra ? `${name} (${extra})` : name).slice(0, 80);
		if (score !== null && name && !rows.some((done) => done.benchmark === benchmark))
		{
			const note = notes.map((index) => `${table.headers[index]} ${row[index] ?? ''}`.trim());
			rows.push({ benchmark, score, note: note.filter(Boolean).join(' · ') });
		}
	}
	return rows;
}

/** 이름을 견줄 열쇠예요: 대소문자 · 띄어쓰기만 다른 이름(HellaSwag · Hellaswag)은 같은 벤치마크로 봐요. */
export const benchKey = (name: string): string => name.trim().toLowerCase().split(/\s+/).join(' ');

/** 묶은 이름까지 본 이름이에요 (묶었으면 대표 이름). */
export const aliasName = (name: string, aliases: Aliases): string =>
	aliases[benchKey(name)] ?? name;

/** 이 PC 에서 잰 점수예요 (출처가 작업이에요, 주소가 아니에요). */
export const measured = (score: BenchScore): boolean => score.source.startsWith('heimdall:');

/** 낮을수록 좋은 벤치마크예요 (bits per byte · perplexity · loss). */
export const lowerIsBetter = (label: string): boolean =>
	/bits per byte|perplexity|\bloss\b/i.test(label);

/** 리더보드의 벤치마크 하나예요. */
export interface BoardBench
{
	key: string;
	/** 처음 적힌 이름 그대로. */
	label: string;
	/** 점수가 있는 모델 수. */
	models: number;
}

/** 리더보드에 쓸 벤치마크예요: 점수가 있는 모델이 많은 것부터. */
export function boardBenchmarks(scores: readonly BenchScore[], aliases: Aliases = {}): BoardBench[]
{
	const found = new Map<string, { label: string; models: Set<string> }>();
	for (const score of scores)
	{
		const label = aliasName(score.benchmark, aliases);
		const key = benchKey(label);
		const entry = found.get(key) ?? { label, models: new Set<string>() };
		found.set(key, { ...entry, models: entry.models.add(score.model) });
	}
	return [...found].map(([key, { label, models }]) => ({ key, label, models: models.size }))
		.sort((a, b) => b.models - a.models || a.label.localeCompare(b.label));
}

/** 리더보드 점수 표예요: 벤치마크 열쇠마다 모델별 점수 (같은 칸에 여럿이면 나중 것). */
export function boardGrid(
	scores: readonly BenchScore[],
	aliases: Aliases = {},
): Map<string, Map<string, BenchScore>>
{
	const key = (name: string): string => benchKey(aliasName(name, aliases));
	return scoreGrid(scores.map((score) => ({ ...score, benchmark: key(score.benchmark) })));
}

export interface Ranked
{
	model: string;
	score: BenchScore | null;
	/** 점수가 있는 모델만 1부터 (같은 점수는 같은 등수). */
	rank: number | null;
}

/** 한 벤치마크로 줄 세운 모델들이에요 (lower 면 낮은 점수가 1등). 점수가 없는 모델은 뒤에 이름 순으로. */
export function rankBy(
	models: readonly string[],
	grid: Map<string, Map<string, BenchScore>>,
	benchmark: string,
	lower = false,
): Ranked[]
{
	const row = grid.get(benchmark);
	// 낮을수록 좋으면 부호를 뒤집어 높을수록 좋은 것처럼 줄 세워요
	const sign = lower ? -1 : 1;
	const worth = (score: BenchScore | null): number => (score ? sign * score.score : -Infinity);
	const sorted = models.map((model) => ({ model, score: row?.get(model) ?? null }))
		.sort((a, b) => worth(b.score) - worth(a.score) || a.model.localeCompare(b.model));
	return sorted.map((item) =>
	{
		const value = item.score ? worth(item.score) : undefined;
		const above = (other: { score: BenchScore | null }): boolean =>
			value !== undefined && worth(other.score) > value;
		return { ...item, rank: value === undefined ? null : sorted.filter(above).length + 1 };
	});
}
