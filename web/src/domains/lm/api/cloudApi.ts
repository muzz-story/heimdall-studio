import { api, upload } from '@/shared/api/http';

/** 패키지에 들어가는 데이터 하나 (config 칸 하나)예요. */
export interface PackPart
{
	field: string;
	path: string;
	files: number;
	bytes: number;
}

/** 묶기 전 미리보기예요. */
export interface LmPackPreview
{
	experiment: number;
	kind: 'pretrain' | 'sft';
	name: string;
	parts: PackPart[];
	run_sh: string;
	config: string;
}

/** 묶기 전 미리보기예요: 들어갈 데이터 · 크기 · run.sh · config.yaml. */
export function fetchPackPreview(experiment: number, seed: number): Promise<LmPackPreview>
{
	return api(`/lm/experiments/${experiment}/cloud-pack?seed=${seed}`);
}

/** 패키지 만들기 작업을 줄 세워요 (CPU). */
export function makePack(experiment: number, seed: number): Promise<{ job: number }>
{
	const body = JSON.stringify({ seed });
	return api(`/lm/experiments/${experiment}/cloud-pack`, { method: 'POST', body });
}

/** 만든 패키지를 내려받는 주소예요. 접속 토큰은 쿠키로 같이 가요. */
export function packUrl(jobId: number): string
{
	return `/api/lm/cloud-packs/${jobId}`;
}

/** 클라우드에서 받은 result.tgz 를 올리고(보낸 만큼을 알려줘요) 가져오기 작업을 줄 세워요 (STT 와 같은 주소). */
export function uploadResult(
	file: File,
	onProgress: (sent: number, total: number) => void,
): Promise<{ job: number }>
{
	const body = new FormData();
	body.append('file', file);
	return upload('/cloud-results', body, onProgress);
}
