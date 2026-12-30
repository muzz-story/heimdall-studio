import { api } from '@/shared/api/http';

import type { Bench, ModelCard, Spec } from '../model/bench';

/** 더한 모델 · 적어 둔 점수 · 이 PC 메모리예요. */
export function fetchBench(): Promise<Bench>
{
	return api('/lm/bench');
}

/** 모델 하나의 구조 · 라이선스 · 크기예요 (서버가 Hugging Face 에서 읽어요). */
export function fetchSpec(name: string): Promise<Spec>
{
	return api(`/lm/bench/spec?name=${encodeURIComponent(name)}`);
}

/** 비교할 모델을 더해요. Hugging Face 에 없으면 404 예요. */
export function addBenchModel(name: string): Promise<Spec>
{
	return api('/lm/bench/models', { method: 'POST', body: JSON.stringify({ name }) });
}

export function removeBenchModel(name: string): Promise<{ removed: number }>
{
	return api(`/lm/bench/models?name=${encodeURIComponent(name)}`, { method: 'DELETE' });
}

export interface ScoreInput
{
	model: string;
	benchmark: string;
	score: number;
	source: string;
	note: string;
}

/** 공개 벤치마크 점수 하나를 출처 주소와 같이 적어요. */
export function addScore(body: ScoreInput): Promise<{ id: number }>
{
	return api('/lm/bench/scores', { method: 'POST', body: JSON.stringify(body) });
}

export function removeScore(id: number): Promise<{ removed: number }>
{
	return api(`/lm/bench/scores/${id}`, { method: 'DELETE' });
}

/** 모델 카드(README.md)의 표들이에요. 승인 모델에 HF 토큰이 없으면 gated 예요. */
export function fetchCard(name: string): Promise<ModelCard>
{
	return api(`/lm/bench/card?name=${encodeURIComponent(name)}`);
}

/** 공개 모델을 이 PC 에서 평가 대화로 재는 GPU 작업을 줄 세워요 (bits per byte). */
export function measureModel(model: string, data: string): Promise<{ job: number }>
{
	return api('/lm/bench/measure', { method: 'POST', body: JSON.stringify({ model, data }) });
}

/** 벤치마크 이름 하나를 다른 이름과 같은 것으로 묶어요. */
export function addAlias(name: string, canonical: string): Promise<{ name: string }>
{
	return api('/lm/bench/aliases', { method: 'POST', body: JSON.stringify({ name, canonical }) });
}

export function removeAlias(name: string): Promise<{ removed: number }>
{
	return api(`/lm/bench/aliases?name=${encodeURIComponent(name)}`, { method: 'DELETE' });
}

/** 확인한 점수 여럿을 한 번에 적어요 (하나라도 틀리면 하나도 안 적어요). */
export function addScores(scores: ScoreInput[]): Promise<{ added: number }>
{
	return api('/lm/bench/scores/batch', { method: 'POST', body: JSON.stringify({ scores }) });
}
