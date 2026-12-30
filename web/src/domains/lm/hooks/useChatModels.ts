import { useEffect, useState } from 'react';

import { errorText } from '@/shared/api/http';

import { fetchChatModels } from '../api/chatApi';
import type { ChatModel } from '../model/chat';

/** 답할 수 있는 모델 목록을 한 번 불러와요. */
export function useChatModels(): { models: ChatModel[] | null; error: string | null }
{
	const [models, setModels] = useState<ChatModel[] | null>(null);
	const [error, setError] = useState<string | null>(null);
	useEffect(() =>
	{
		fetchChatModels().then(setModels).catch((reason: unknown) => setError(errorText(reason)));
	}, []);
	return { models, error };
}
