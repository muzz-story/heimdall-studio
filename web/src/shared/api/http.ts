// 스튜디오 API(/api) 를 부르는 공통 HTTP 함수예요. 도메인의 api/ 가 이것으로 엔드포인트를 불러요.

import { t } from '../i18n';

/** API 가 4xx · 5xx 로 답했을 때 던지는 오류예요. message 는 API 가 준 한국어 설명이에요. */
export class ApiError extends Error
{
	readonly status: number;

	constructor(status: number, message: string)
	{
		super(message);
		this.status = status;
	}
}

function errorMessage(body: unknown, status: number): string
{
	if (typeof body === 'object' && body !== null && 'error' in body)
	{
		return String(body.error);
	}
	return t(`요청이 실패했어요 (${status})`, `Request failed (${status})`);
}

/** /api 아래 경로를 불러 JSON 을 돌려줘요. 실패하면 ApiError 를 던져요. */
export async function api<T>(path: string, init: RequestInit = {}): Promise<T>
{
	// 파일을 보낼 때(FormData)는 브라우저가 경계값을 넣은 Content-Type 을 정해요
	const json: Record<string, string> = init.body instanceof FormData
		? {}
		: { 'Content-Type': 'application/json' };
	const response = await fetch(`/api${path}`, { ...init, headers: { ...json, ...init.headers } });
	const body: unknown = await response.json().catch(() => null);
	if (!response.ok)
	{
		throw new ApiError(response.status, errorMessage(body, response.status));
	}
	return body as T;
}

/**
 * 파일을 올리면서 보낸 만큼을 알려주고 JSON 답을 돌려줘요. 실패하면 ApiError 를 던져요.
 * fetch 는 올리는 진행을 알려주지 않아서 XMLHttpRequest 로 보내요.
 */
export function upload<T>(
	path: string,
	body: FormData,
	onProgress: (sent: number, total: number) => void,
): Promise<T>
{
	return new Promise((resolve, reject) =>
	{
		const request = new XMLHttpRequest();
		request.open('POST', `/api${path}`);
		request.responseType = 'json';
		request.upload.onprogress = (event) => onProgress(event.loaded, event.total);
		request.onload = () =>
		{
			const answer: unknown = request.response;
			if (request.status >= 200 && request.status < 300)
			{
				resolve(answer as T);
				return;
			}
			reject(new ApiError(request.status, errorMessage(answer, request.status)));
		};
		request.onerror = () => reject(new ApiError(0, t('연결이 끊겼어요', 'The connection dropped')));
		request.send(body);
	});
}

/** 실패를 화면에 보일 한 줄로 바꿔요. ApiError 는 API 가 준 한국어 설명 그대로예요. */
export function errorText(error: unknown): string
{
	return error instanceof Error ? error.message : String(error);
}
