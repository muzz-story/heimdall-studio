import { api } from '@/shared/api/http';

import type { Engine, ExportFormat, ExportRow, Quant, ServeStatus } from '../model/export';

/** 내보낸 것들이에요 (줄 서 있거나 실패한 내보내기도). */
export function fetchExports(): Promise<ExportRow[]>
{
	return api<ExportRow[]>('/lm/exports');
}

/** 끝난 SFT · DPO 모델 내보내기를 줄 세워요 (CPU 작업). */
export function startExport(body: {
	experiment: number;
	seed: number;
	/** 비면 final, 스텝을 주면 그 체크포인트예요. */
	checkpoint: number | null;
	format: ExportFormat;
	quant: Quant;
	name: string;
}): Promise<{ job: number }>
{
	return api('/lm/exports', { method: 'POST', body: JSON.stringify(body) });
}

/** LM 서빙 상태예요. */
export function fetchServe(): Promise<ServeStatus>
{
	return api<ServeStatus>('/lm/serve');
}

/** GGUF 를 llama.cpp(CPU) 로, 병합 모델 · 어댑터를 vLLM(GPU 작업) 으로 띄워요. */
export function startServe(
	name: string,
	threads: number,
	engine: Engine,
	gpuMemory: number,
	also: string[] = [],
): Promise<ServeStatus>
{
	const body = { name, threads, engine, gpu_memory: gpuMemory, also };
	return api('/lm/serve/start', { method: 'POST', body: JSON.stringify(body) });
}

/** LM 서빙을 꺼요. */
export function stopServe(): Promise<ServeStatus>
{
	return api('/lm/serve/stop', { method: 'POST' });
}

export interface ServeAnswer
{
	text: string;
	tokens: number | null;
	tokens_per_s: number | null;
	seconds: number;
}

/** 띄운 모델을 OpenAI 호환 주소로 한 번 불러 봐요. */
export function testServe(prompt: string, model: string | null = null): Promise<ServeAnswer>
{
	return api('/lm/serve/test', { method: 'POST', body: JSON.stringify({ prompt, model }) });
}

/** 내보낸 것을 Hugging Face 모델 저장소에 올리는 CPU 작업을 줄 세워요 (관리자 · HF_TOKEN). */
export function uploadExport(
	name: string,
	repo: string,
	isPrivate: boolean,
): Promise<{ job: number }>
{
	const body = JSON.stringify({ repo, private: isPrivate });
	return api(`/lm/exports/${encodeURIComponent(name)}/upload`, { method: 'POST', body });
}
