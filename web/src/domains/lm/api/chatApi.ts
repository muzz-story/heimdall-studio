import { api, ApiError } from '@/shared/api/http';
import { t } from '@/shared/i18n';

import type { Verdict, VoteTally } from '../model/arena';
import {
	apiMessages,
	type ChatLine,
	type ChatModel,
	type ChatSettings,
	type Message,
	splitLines,
} from '../model/chat';

/** 답할 수 있는 모델이에요 (끝난 학습 run + SFT 베이스 원본). */
export function fetchChatModels(): Promise<ChatModel[]>
{
	return api<ChatModel[]>('/lm/chat/models');
}

/** 답을 써요. 줄(JSON)이 올 때마다 onLine 을 불러요. signal 로 멈춰요. 이미지는 말마다 붙여요. */
export async function streamChat(
	model: string,
	messages: Message[],
	settings: ChatSettings,
	onLine: (line: ChatLine) => void,
	signal: AbortSignal,
): Promise<void>
{
	const response = await fetch('/api/lm/chat', {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		// system 은 messages 에 이미 넣었어요. API 는 모르는 칸을 무시해요
		body: JSON.stringify({ model, messages: apiMessages(messages), ...settings }),
		signal,
	});
	if (!response.ok || !response.body)
	{
		const body = await response.json().catch(() => null) as { error?: string } | null;
		throw new ApiError(response.status, body?.error ?? t('답을 못 받았어요', 'No answer came back'));
	}
	const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
	let rest = '';
	for (;;)
	{
		const { value, done } = await reader.read();
		if (done)
		{
			break;
		}
		const split = splitLines(rest + value);
		rest = split.rest;
		split.lines.forEach(onLine);
	}
}

export interface SavedAnswers
{
	good: number;
	edited: number;
	recent: { id: number; model: string; messages: Message[]; edited: boolean; created: string }[];
}

/** 답을 대화째 저장해요 (좋은 답 · 고친 답). 말에 붙인 이미지는 파일째 저장돼요. */
export function saveAnswer(
	model: string,
	messages: Message[],
	edited: boolean,
): Promise<{ id: number }>
{
	const body = { model, messages: apiMessages(messages), edited };
	return api('/lm/answers', { method: 'POST', body: JSON.stringify(body) });
}

/** 아직 학습 데이터로 내보내지 않은 저장한 답이에요. */
export function fetchSavedAnswers(): Promise<SavedAnswers>
{
	return api<SavedAnswers>('/lm/answers');
}

/** 저장한 답을 SFT 대화 jsonl 로 내보내요. 이미지 대화는 따로 -images.jsonl 이에요. */
export function exportAnswers(): Promise<{ paths: string[]; count: number }>
{
	return api('/lm/answers/export', { method: 'POST' });
}

/**
 * 블라인드 투표 하나를 남겨요. answers 는 화면에 보인 순서, picked 는 고른 칸 번호나
 * tie(비슷해요) · bad(다 별로예요) 예요. 질문에 붙인 이미지는 파일째 남아요.
 */
export function sendVote(
	messages: Message[],
	answers: { model: string; text: string }[],
	picked: Verdict,
): Promise<{ id: number }>
{
	const choice = typeof picked === 'number' ? { picked, outcome: 'pick' } : { outcome: picked };
	const body = { messages: apiMessages(messages), answers, ...choice };
	return api('/lm/votes', { method: 'POST', body: JSON.stringify(body) });
}

export interface Votes
{
	votes: number;
	/** 아직 내보내지 않은 선호 쌍 수예요. */
	pending: number;
	models: VoteTally[];
}

/** 모델마다 뽑힌 수 · 나온 수예요. */
export function fetchVotes(): Promise<Votes>
{
	return api<Votes>('/lm/votes');
}

/** 아직 내보내지 않은 투표를 DPO 선호 쌍 jsonl 로 내보내요. 이미지 투표는 따로 -images.jsonl 이에요. */
export function exportVotes(): Promise<{ paths: string[]; count: number }>
{
	return api('/lm/votes/export', { method: 'POST' });
}
