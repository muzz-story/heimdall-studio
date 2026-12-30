import { useCallback, useEffect, useRef, useState } from 'react';

import { errorText } from '@/shared/api/http';

import { streamChat } from '../api/chatApi';
import type { ChatLine, ChatPiece, ChatSettings, ChatSummary, Message } from '../model/chat';

export interface Answer
{
	pieces: ChatPiece[];
	summary: ChatSummary | null;
	/** 학습이 GPU 를 쓰고 있어서 CPU 로 답했는지. */
	cpu: boolean;
	error: string | null;
	running: boolean;
}

const EMPTY: Answer = { pieces: [], summary: null, cpu: false, error: null, running: false };

/** 받은 줄 하나를 답에 더해요. */
function add(answer: Answer, line: ChatLine): Answer
{
	if ('token' in line)
	{
		return { ...answer, pieces: [...answer.pieces, line] };
	}
	if ('cpu' in line)
	{
		return { ...answer, cpu: line.cpu };
	}
	return 'error' in line ? { ...answer, error: line.error } : { ...answer, summary: line };
}

/** 다 쓴 답이에요. */
export interface Done
{
	pieces: ChatPiece[];
	summary: ChatSummary;
	cpu: boolean;
}

/** 답 하나를 흘려 받아요. ask 는 다 쓴 답을 돌려줘요 (실패 · 멈춤이면 null). 이미지는 말에 붙여요. */
export function useChatAnswer(): {
	answer: Answer;
	ask: (
		model: string,
		messages: Message[],
		settings: ChatSettings,
	) => Promise<Done | null>;
	stop: () => void;
	clear: () => void;
}
{
	const [answer, setAnswer] = useState<Answer>(EMPTY);
	const control = useRef<AbortController | null>(null);
	useEffect(() => () => control.current?.abort(), []);

	const ask = useCallback(async (
		model: string,
		messages: Message[],
		settings: ChatSettings,
	) =>
	{
		control.current?.abort();
		const abort = new AbortController();
		control.current = abort;
		const pieces: ChatPiece[] = [];
		let cpu = false;
		// 콜백 안에서 바뀌어서 TypeScript 가 null 로만 좁히지 않게 해요
		let summary = null as ChatSummary | null;
		setAnswer({ ...EMPTY, running: true });
		try
		{
			await streamChat(model, messages, settings, (line) =>
			{
				if ('token' in line)
				{
					pieces.push(line);
				}
				else if ('text' in line)
				{
					summary = line;
				}
				else if ('cpu' in line)
				{
					cpu = line.cpu;
				}
				setAnswer((now) => add(now, line));
			}, abort.signal);
		}
		catch (error)
		{
			if (!abort.signal.aborted)
			{
				setAnswer((now) => ({ ...now, error: errorText(error) }));
			}
		}
		setAnswer((now) => ({ ...now, running: false }));
		return summary && { pieces, summary, cpu };
	}, []);

	const stop = useCallback(() => control.current?.abort(), []);
	const clear = useCallback(() =>
	{
		control.current?.abort();
		setAnswer(EMPTY);
	}, []);
	return { answer, ask, stop, clear };
}
