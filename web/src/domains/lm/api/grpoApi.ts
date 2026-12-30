import { api, ApiError } from '@/shared/api/http';

import { DEFAULT_SETTINGS, type Message } from '../model/chat';
import type { Reward } from '../model/recipe';
import { streamChat } from './chatApi';

/** GRPO 문제 하나예요: 질문까지의 대화와 정답 칸. */
export interface Problem
{
	prompt: Message[];
	answer: string;
	/** 질문 이미지 미리보기 (data URL). 이미지가 없거나 512KB 가 넘으면 없어요. */
	picture?: string | null;
}

/** 답 하나를 채점한 결과예요: 채점한 부분 · 비교한 정답 · 점수 · 정답 여부. */
export interface Scored
{
	final: string;
	gold: string;
	score: number;
	solved: boolean;
}

/** 예시 문제(두 자리 수 곱셈 + 덧셈 · 뺄셈 400 + 평가 40)를 만들어요. */
export function makeSampleProblems(): Promise<{ train: string; eval: string }>
{
	return api('/lm/grpo/sample', { method: 'POST' });
}

/** 이미지 예시 문제(두 색 그림 56장 · 왼쪽 / 오른쪽 색 묻기, 학습 96 + 평가 16)를 만들어요. */
export function makeImageSampleProblems(): Promise<{ train: string; eval: string }>
{
	return api('/lm/grpo/sample-images', { method: 'POST' });
}

/** 문제 파일의 문제 수와 앞쪽 문제예요. */
export function fetchProblems(
	path: string,
	limit = 3,
): Promise<{ total: number; problems: Problem[] }>
{
	return api(`/lm/grpo/problems?${new URLSearchParams({ path, limit: String(limit) }).toString()}`);
}

/** 받은 원본 파일의 줄 수 · 열 이름 · 첫 줄 값이에요. */
export interface Columns
{
	count: number;
	keys: string[];
	/** 첫 줄의 값이에요 (열마다 300자까지). */
	first: Record<string, string>;
}

export function fetchColumns(path: string): Promise<Columns>
{
	return api(`/lm/data/columns?${new URLSearchParams({ path }).toString()}`);
}

/** 받은 줄에서 질문 · 정답 열을 뽑아 GRPO 문제 파일(lm/grpo/<이름>/)을 만들어요. */
export interface ProblemsMade
{
	train: string;
	train_count: number;
	eval?: string;
	eval_count?: number;
	skipped: number;
}

export function importProblems(
	path: string,
	question: string,
	answer: string,
	name: string,
	image = '',
): Promise<ProblemsMade>
{
	const body = JSON.stringify({ path, question, answer, name, image: image || null });
	return api('/lm/grpo/import', { method: 'POST', body });
}

/** 학습과 같은 검증기로 답들을 채점해요. */
export function scoreAnswers(
	rewards: Reward[],
	items: { answer: string; gold: string }[],
): Promise<Scored[]>
{
	return api('/lm/grpo/score', { method: 'POST', body: JSON.stringify({ rewards, items }) });
}

/** 모델이 문제 하나에 쓴 답이에요 (시험 채점용, 늘 같은 답이 나오게 greedy). */
export async function trialAnswer(
	model: string,
	prompt: Message[],
	maxTokens: number,
): Promise<string>
{
	let text = '';
	let error = '';
	const settings = {
		...DEFAULT_SETTINGS,
		temperature: 0,
		max_tokens: maxTokens,
		repetition_penalty: 1,
	};
	await streamChat(model, prompt, settings, (line) =>
	{
		if ('text' in line)
		{
			text = line.text;
		}
		if ('error' in line)
		{
			error = line.error;
		}
	}, new AbortController().signal);
	if (error)
	{
		throw new ApiError(500, error);
	}
	return text;
}
