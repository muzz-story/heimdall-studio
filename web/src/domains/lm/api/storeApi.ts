import { api } from '@/shared/api/http';

import type { Message } from '../model/chat';
import type { LmKind } from '../model/types';

export type DataFormat = 'chatml' | 'alpaca' | 'sharegpt' | 'columns';

/** columns 형식에서 고른 열이에요. */
export interface Columns
{
	question: string;
	answer: string;
	system?: string;
	/** 이미지 경로 열 (이미지 학습 · VLM). */
	image?: string;
}

/** 대화 파일을 살펴본 결과예요 (heimdall-lm check). */
export interface DataCheck
{
	/** 모르는 형식이면 null 이고 keys 로 열을 골라요 (나머지 칸은 비어요). */
	format: DataFormat | null;
	detected: DataFormat | null;
	/** 첫 줄의 열 이름이에요. */
	keys: string[];
	count: number;
	skipped: number;
	/** 대화마다 토큰 수 (앞에서 5,000개까지). */
	lengths: number[];
	truncated: number;
	example: Message[];
	/** 모델의 대화 틀을 입힌 첫 대화 글이에요. */
	template: string;
	/** 이미지가 딸린 대화 수예요 (이미지 대화가 있을 때만). */
	images?: number;
	/** 경로는 있는데 파일이 없는 이미지 수예요. */
	missing?: number;
	/** 대화마다 이미지 토큰 수예요. 베이스가 Qwen VL 일 때만 있고, lengths 에 이미 더해져 있어요. */
	image_tokens?: number[] | null;
	/** 첫 이미지를 작게 줄인 data URL 이에요. */
	preview?: string | null;
}

export interface Prepared
{
	train: string;
	train_count: number;
	eval?: string;
	eval_count?: number;
	skipped: number;
}

/** 학습 기록 한 줄이에요 (run 하나). */
export interface LmRunRow
{
	experiment: number;
	seed: number;
	status: string;
	final: string | null;
	kind: LmKind;
	note: string;
	config: Record<string, unknown>;
	created: string;
	loss: number | null;
	steps: number | null;
	val_loss: number | null;
	/** 진행 줄 속도의 가운데 값 (토큰/초). */
	tokens_per_s: number | null;
}

export interface LossPoint
{
	step: number;
	loss: number;
}

export interface MyModel
{
	experiment: number;
	seed: number;
	final: string;
	kind: LmKind;
	note: string;
	created: string;
	base: string | null;
	method: string | null;
	train: string | null;
	dataset: string | null;
	/** sft · dpo (처음부터 학습은 null). */
	objective: string | null;
	/** 이어서 고친 내 어댑터 폴더예요. */
	adapter: string | null;
	/** 학습 데이터를 만든 데이터 레시피 이름이에요 (레시피로 만들었을 때만). */
	recipe: string | null;
	bytes: number | null;
	/** 남은 체크포인트 스텝들이에요 (작은 것부터). final 대신 내보낼 수 있어요. */
	checkpoints: number[];
}

export interface CachedBase
{
	name: string;
	bytes: number;
	/** 마지막으로 쓴 때 (유닉스 초). */
	last_used: number;
	used_by: number;
}

/** 고를 수 있는 대화 파일이에요 (lm/sft 아래). */
export function fetchDataFiles(): Promise<string[]>
{
	return api<string[]>('/lm/data/files');
}

/** 대화 파일을 lm/sft/uploads/ 에 올려요. */
export function uploadChatFile(file: File): Promise<{ path: string }>
{
	const form = new FormData();
	form.append('file', file);
	return api('/lm/data/upload', { method: 'POST', body: form });
}

/** 선호 쌍 파일을 lm/dpo/uploads/ 에 올려요. 서버가 읽어 보고 쌍 수를 돌려줘요. */
export function uploadPairFile(file: File): Promise<{ path: string; count: number }>
{
	const form = new FormData();
	form.append('file', file);
	return api('/lm/data/pairs', { method: 'POST', body: form });
}

/** 대화 파일을 베이스 모델의 토크나이저 · 대화 틀로 살펴봐요. */
export function checkData(
	path: string,
	base: string,
	context: number,
	format: DataFormat | null,
	columns: Columns | null = null,
): Promise<DataCheck>
{
	return api<DataCheck>('/lm/data/check', {
		method: 'POST',
		body: JSON.stringify({ path, base, context, format, columns }),
	});
}

/** Hugging Face 데이터셋 받기를 줄 세워요 (lm/sft/uploads/<이름>.jsonl). */
export function fetchHubData(
	repo: string,
	name: string,
	split: string,
	limit: number,
): Promise<{ job: number; path: string }>
{
	return api('/lm/data/fetch', { method: 'POST', body: JSON.stringify({ repo, name, split, limit }) });
}

/** 학습 모양으로 바꾸고 평가용을 떼어 lm/sft/<이름>/ 에 써요. */
export function prepareData(
	path: string,
	format: DataFormat,
	name: string,
	evalShare: number,
	columns: Columns | null = null,
): Promise<Prepared>
{
	return api<Prepared>('/lm/data/prepare', {
		method: 'POST',
		body: JSON.stringify({ path, format, name, eval_share: evalShare, columns }),
	});
}

export function fetchRuns(): Promise<LmRunRow[]>
{
	return api<LmRunRow[]>('/lm/runs');
}

/** run 의 학습 손실이에요 (줄여서 400점 안팎). */
export function fetchRunLoss(experiment: number, seed: number): Promise<LossPoint[]>
{
	return api(`/lm/experiments/${experiment}/runs/${seed}/metrics`);
}

export function fetchStore(): Promise<{ mine: MyModel[]; bases: CachedBase[] }>
{
	return api('/lm/models');
}

/** 받아 둔 베이스 모델을 캐시에서 지워요 (관리자). */
export function deleteBase(name: string): Promise<{ deleted: string; bytes: number }>
{
	return api(`/lm/models/base?name=${encodeURIComponent(name)}`, { method: 'DELETE' });
}

/** 토크나이저 하나가 글을 쪼갠 결과예요. pieces 는 토큰마다 글이에요 (바이트가 잘리면 �). */
export interface Pieces
{
	name: string;
	vocab: number;
	pieces: string[];
	count: number;
}

/** 글을 토크나이저마다 쪼개 봐요 (tokenizer.json 경로 · Hugging Face 이름, 3개까지). */
export function tokenizeText(text: string, tokenizers: string[]): Promise<Pieces[]>
{
	return api('/lm/tokenize', { method: 'POST', body: JSON.stringify({ text, tokenizers }) });
}
