// 블라인드 투표의 순수 규칙이에요: 참가 모델 순서 섞기 · 칸 이름 · 투표 결과 줄.

import { type ChatModel, modelLabel } from './chat';

/** 한 번에 겨루는 모델 수예요. GPU 하나라 한쪽씩 답해서 많으면 오래 걸려요. */
export const MAX_PLAYERS = 3;

/** 칸 이름이에요 (A · B · C). */
export const SLOTS = ['A', 'B', 'C'] as const;

/** 투표할 수 있는 모델이에요. 대화 틀 없이 이어 쓰기만 하는 처음부터 학습 모델은 빼요. */
export function playable(models: readonly ChatModel[]): ChatModel[]
{
	return models.filter((model) => model.kind !== 'pretrain');
}

/** 처음 참가 모델 둘이에요: 내 SFT 모델 먼저, 그다음 원본. */
export function firstPlayers(models: readonly ChatModel[]): string[]
{
	const order = [...models].sort((a, b) => Number(a.kind === 'base') - Number(b.kind === 'base'));
	return order.slice(0, 2).map((model) => model.id);
}

/** 순서를 섞어요 (Fisher–Yates). 질문마다 섞어서 칸 자리로 모델을 알아보지 못하게 해요. */
export function shuffled<T>(items: readonly T[], random: () => number = Math.random): T[]
{
	const out = [...items];
	for (let i = out.length - 1; i > 0; i -= 1)
	{
		const j = Math.floor(random() * (i + 1));
		[out[i], out[j]] = [out[j] as T, out[i] as T];
	}
	return out;
}

/** 투표 하나의 결과예요: 고른 칸 번호 · 비슷해요(tie) · 다 별로예요(bad). */
export type Verdict = number | 'tie' | 'bad';

/** /api/lm/votes 한 줄이에요: 모델마다 뽑힌 수 · 비슷해요 · 다 별로예요 · 나온 수. */
export interface VoteTally
{
	model: string;
	wins: number;
	ties: number;
	bad: number;
	shown: number;
}

/** 투표 결과 줄 이름이에요. 지금 목록에 없는 모델(지운 학습)은 경로 그대로예요. */
export function tallyName(models: readonly ChatModel[], id: string): string
{
	const model = models.find((one) => one.id === id);
	return model ? modelLabel(model) : id;
}
