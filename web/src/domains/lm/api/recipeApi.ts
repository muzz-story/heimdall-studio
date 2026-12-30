import { api } from '@/shared/api/http';

import type { JobStatus } from '@/shared/ui';
import type { Prepared } from './storeApi';

/** 올린 문서예요 (데이터 폴더 기준). */
export interface DocFile
{
	path: string;
	bytes: number;
}

/** 데이터 레시피 한 줄이에요 (설정 · 작업 상태 · 초안 수). */
export interface RecipeRow
{
	id: number;
	name: string;
	docs: string[];
	model: string;
	chunk: number;
	per_chunk: number;
	lang: string;
	job: number | null;
	saved: string | null;
	created: string;
	status: JobStatus | null;
	error: string | null;
	progress: { step?: number; of?: number; eta_s?: number; drafts?: number } | null;
	drafts: number;
	ok: number;
	dropped: number;
}

export type DraftState = 'draft' | 'ok' | 'dropped';

/** 로컬 모델이 쓴 초안 하나예요 (질문 · 답 · 답 토큰 확률의 평균). */
export interface Draft
{
	id: number;
	recipe: number;
	source: string;
	chunk_no: number;
	chunk: string;
	question: string;
	answer: string;
	prob: number;
	state: DraftState;
	edited: boolean;
}

export interface NewRecipe
{
	name: string;
	docs: string[];
	model: string;
	chunk: number;
	per_chunk: number;
}

export function fetchDocs(): Promise<DocFile[]>
{
	return api<DocFile[]>('/lm/recipe/docs');
}

/** 문서를 lm/recipe/docs/ 에 올려요. */
export function uploadDoc(file: File): Promise<{ path: string }>
{
	const form = new FormData();
	form.append('file', file);
	return api('/lm/recipe/docs', { method: 'POST', body: form });
}

/** 레시피를 남기고 초안 만들기를 GPU 작업으로 줄 세워요. */
export function createRecipe(recipe: NewRecipe): Promise<{ id: number; job: number }>
{
	return api('/lm/recipes', { method: 'POST', body: JSON.stringify(recipe) });
}

export function fetchRecipes(): Promise<RecipeRow[]>
{
	return api<RecipeRow[]>('/lm/recipes');
}

export function fetchDrafts(recipe: number): Promise<Draft[]>
{
	return api<Draft[]>(`/lm/recipes/${recipe}/drafts`);
}

/** 초안 하나를 검수해요 (질문 · 답을 고치면 승인돼요). */
export function reviewDraft(
	draft: number,
	change: { state?: DraftState; question?: string; answer?: string },
): Promise<Draft>
{
	return api<Draft>(`/lm/drafts/${draft}`, { method: 'PATCH', body: JSON.stringify(change) });
}

/** 승인한 초안을 학습 데이터(lm/sft/<이름>/)로 써요. */
export function saveRecipe(recipe: number, name: string, evalShare: number): Promise<Omit<Prepared, 'skipped'>>
{
	return api(`/lm/recipes/${recipe}/save`, {
		method: 'POST',
		body: JSON.stringify({ name, eval_share: evalShare }),
	});
}

/** 말뭉치 원본 폴더예요 (lm/corpora/<이름>). */
export interface CorpusSource
{
	path: string;
	files: number;
	bytes: number;
}

/** 말뭉치 정리 보고서예요 (lm/clean/<이름>.json). */
export interface CleanReport
{
	name: string;
	source: string;
	documents: number;
	kept: number;
	short: number;
	language: number;
	duplicate: number;
	stripped: number;
	characters: number;
	samples: { kept: string[]; dropped: { reason: string; text: string }[] };
}

/** 토큰 데이터셋 하나예요 (어휘 크기 비교 표의 한 줄). */
export interface CorpusDataset
{
	path: string;
	tokenizer: string;
	corpus: string;
	vocab_size: number;
	documents: number;
	characters: number;
	tokens_per_char: number | null;
}

/** 말뭉치 만들기 작업이에요. */
export interface CorpusJob
{
	id: number;
	status: JobStatus;
	input: CorpusInput;
	progress: { step?: number; of?: number; stage?: string } | null;
	result: { done?: string } | null;
	error: string | null;
}

export interface CorpusInput
{
	source: string;
	name: string;
	vocab_size: number;
	dedupe: boolean;
	noise: boolean;
	korean: boolean;
	min_chars: number;
}

export interface Corpora
{
	sources: CorpusSource[];
	cleaned: CleanReport[];
	datasets: CorpusDataset[];
	jobs: CorpusJob[];
}

/** 말뭉치 화면 자료예요: 원본 · 정리 보고서 · 데이터셋 · 최근 작업. */
export function fetchCorpora(): Promise<Corpora>
{
	return api<Corpora>('/lm/corpora');
}

/** 말뭉치 파일을 lm/corpora/<이름>/ 에 올려요. */
export function uploadCorpusFile(name: string, file: File): Promise<{ path: string }>
{
	const form = new FormData();
	form.append('file', file);
	return api(`/lm/corpora/${encodeURIComponent(name)}/files`, { method: 'POST', body: form });
}

/** 정리 → 토크나이저 → 토큰 데이터셋을 CPU 작업으로 줄 세워요. */
export function buildCorpus(input: CorpusInput): Promise<{ job: number; reuses_clean: boolean }>
{
	return api('/lm/corpora/build', { method: 'POST', body: JSON.stringify(input) });
}

/** 선호 쌍 레시피 설정이에요: 대화 파일의 질문에 로컬 모델 둘이 답해요. */
export interface PairsInput
{
	source: string;
	models: [string, string];
	limit: number;
	tokens: number;
}

/** 선호 쌍 레시피 작업 하나예요. drafts 는 후보 수, voted 는 고른 수예요. */
export interface PairJob
{
	id: number;
	status: JobStatus;
	input: PairsInput;
	progress: { step?: number; of?: number; eta_s?: number } | null;
	error: string | null;
	drafts: number;
	voted: number;
}

/** 고를 후보 하나예요: 질문까지 대화 · 모델마다 답 (원래 순서). */
export interface PairDraft
{
	id: number;
	messages: { role: string; content: string }[];
	answers: { model: string; text: string }[];
}

/** 선호 쌍 후보 만들기를 GPU 작업으로 줄 세워요. */
export function makePairs(input: PairsInput): Promise<{ job: number }>
{
	return api('/lm/pairs', { method: 'POST', body: JSON.stringify(input) });
}

export function fetchPairJobs(): Promise<PairJob[]>
{
	return api<PairJob[]>('/lm/pairs');
}

/** 아직 고르지 않은 후보들이에요. */
export function fetchPairDrafts(job: number): Promise<PairDraft[]>
{
	return api<PairDraft[]>(`/lm/pairs/${job}/drafts`);
}

/** 후보 하나를 골라 블라인드 투표로 남겨요. picked 는 원래 순서의 답 번호예요. */
export function pickPair(draft: number, picked: number | 'tie' | 'bad'): Promise<{ id: number }>
{
	const body = typeof picked === 'number' ? { picked, outcome: 'pick' } : { outcome: picked };
	return api(`/lm/pair-drafts/${draft}/vote`, { method: 'POST', body: JSON.stringify(body) });
}
