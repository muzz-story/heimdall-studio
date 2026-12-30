// LM 채팅의 모양과 순수 규칙이에요: 답할 모델 · 글 조각 · 뽑기 설정 · 대화 → 보낼 말.

import { t } from '@/shared/i18n';

import { stageLabel } from './recipe';

/** 답할 수 있는 모델이에요 (/api/lm/chat/models). id 는 모델 폴더나 Hugging Face 이름이에요. */
export interface ChatModel
{
	id: string;
	kind: 'pretrain' | 'sft' | 'base';
	base: string | null;
	experiment?: number;
	seed?: number;
	note?: string;
	/** SFT 실험이면 sft · dpo 예요. */
	objective?: string | null;
	/** 이미지 학습(VLM) 모델이라 채팅에 이미지를 붙일 수 있는지. */
	vision?: boolean;
}

/** 채팅에 붙일 이미지 파일의 최대 크기예요 (API 의 base64 상한과 맞춰요). */
export const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

/** FileReader 의 data URL 에서 API 로 보낼 base64 만 떼요. */
export function imageBase64(dataUrl: string): string
{
	return dataUrl.slice(dataUrl.indexOf(',') + 1);
}

/** 답의 글 조각 하나예요. p 는 모델이 준 확률, top 은 그 자리의 후보 5개예요. */
export interface ChatPiece
{
	token: string;
	p: number;
	top: [string, number][];
}

/** 답을 다 쓴 뒤의 요약이에요. seconds 는 모델을 불러온 뒤부터예요. */
export interface ChatSummary
{
	text: string;
	tokens: number;
	seconds: number;
	tok_s: number;
	load_s: number;
	device: string;
}

export type ChatLine = ChatPiece | ChatSummary | { cpu: boolean } | { error: string };

export interface ChatSettings
{
	system: string;
	temperature: number;
	top_p: number;
	max_tokens: number;
	repetition_penalty: number;
	device: 'auto' | 'cpu';
}

export const DEFAULT_SETTINGS: ChatSettings = {
	system: '',
	temperature: 0.7,
	top_p: 0.9,
	max_tokens: 256,
	repetition_penalty: 1.1,
	device: 'auto',
};

export interface Message
{
	role: 'system' | 'user' | 'assistant';
	content: string;
	/** 이 user 말에 붙인 이미지 (data URL). API 로는 base64 만 보내요. */
	image?: string;
}

/** 대화 하나에 붙일 수 있는 이미지 수예요 (API 와 같아요). */
export const MAX_IMAGES = 4;

/** API 로 보낼 말이에요: 이미지는 data URL 에서 base64 만 떼요. */
export function apiMessages(messages: readonly Message[]): Message[]
{
	return messages.map((message) =>
		message.image ? { ...message, image: imageBase64(message.image) } : message);
}

/** 질문 하나짜리 대화예요. 이미지가 있으면 그 질문에 붙여요. */
export function oneQuestion(content: string, image: string | null): Message[]
{
	const asked: Message = { role: 'user', content: content.trim() };
	return [image ? { ...asked, image } : asked];
}

/** 이 확률보다 낮은 조각은 "덜 확신한 토큰" 으로 칠해요. */
export const UNSURE = 0.5;

/** 모델 고르기에 보일 이름이에요. */
export function modelLabel(model: ChatModel): string
{
	if (model.kind === 'base')
	{
		return t(`${model.id} · 원본`, `${model.id} · original`);
	}
	const stage = stageLabel(model.objective);
	const kind = model.kind === 'sft' ? `${stage} · ${model.base ?? ''}` : t('처음부터 학습 (from scratch)', 'From scratch');
	const note = model.note ? ` · ${model.note}` : '';
	return `#${model.experiment} ${kind}${note}`;
}

/** 처음 고를 모델이에요: 그 종류의 첫 모델, 없으면 목록의 첫 모델. */
export function firstOf(models: ChatModel[], kind: ChatModel['kind']): string
{
	return (models.find((model) => model.kind === kind) ?? models[0])?.id ?? '';
}

/** 대화 틀이 없어서 마지막 질문을 이어 쓰기만 하는 모델인지예요. */
export function continuesOnly(model: ChatModel | undefined): boolean
{
	return model?.kind === 'pretrain';
}

/** 보낼 대화예요. 시스템 프롬프트가 있으면 맨 앞에 넣어요. */
export function withSystem(system: string, turns: Message[]): Message[]
{
	return system.trim() ? [{ role: 'system', content: system.trim() }, ...turns] : turns;
}

/** 받은 글을 줄로 나눠 JSON 으로 읽어요. 마지막 줄이 덜 왔으면 rest 로 남겨요. */
export function splitLines(buffer: string): { lines: ChatLine[]; rest: string }
{
	const parts = buffer.split('\n');
	const rest = parts.pop() ?? '';
	const lines = parts.filter((part) => part.trim()).map((part) => JSON.parse(part) as ChatLine);
	return { lines, rest };
}

/** 가장 덜 확신한 조각이에요 (확률 보기 설명용). 다 확신했으면 없어요. */
export function leastSure(pieces: ChatPiece[]): ChatPiece | undefined
{
	const unsure = pieces.filter((piece) => piece.p < UNSURE && piece.token.trim());
	return unsure.reduce<ChatPiece | undefined>(
		(low, piece) => (!low || piece.p < low.p ? piece : low),
		undefined,
	);
}

/** 확률을 % 로 보여요. */
export function percent(p: number): string
{
	return `${Math.round(p * 100)}%`;
}

/** 고른 모델이 다 이미지를 보는지예요 (이미지 학습 · VLM). 같은 이미지를 같이 보낼 수 있어요. */
export function seesImages(models: readonly ChatModel[], ids: readonly string[]): boolean
{
	const sees = (id: string): boolean => models.find((model) => model.id === id)?.vision === true;
	return ids.length > 0 && ids.every(sees);
}
