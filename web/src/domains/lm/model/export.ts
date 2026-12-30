import { t } from '@/shared/i18n';
import type { JobStatus } from '@/shared/ui';

export type ExportFormat = 'adapter' | 'merged' | 'gguf';
export type Quant = 'Q4_K_M' | 'Q5_K_M' | 'Q8_0' | 'F16';
export type CallLang = 'curl' | 'python' | 'js';

/** 내보낸 것 하나예요 (lm/exports/<이름>). 작업이 줄 서 있으면 폴더가 아직 없어요. */
export interface ExportRow
{
	name: string;
	state: JobStatus;
	error: string | null;
	format: ExportFormat | null;
	quant: Quant | null;
	experiment: number | null;
	seed: number | null;
	size: number;
	path: string;
	/** GGUF 파일 경로예요 (GGUF 로 내보냈을 때만). */
	gguf: string | null;
	/** 이미지를 보는 모델(VLM)인지예요. GGUF 면 비전 쪽 mmproj-F16.gguf 가 같이 있어요. */
	vision: boolean;
	licenses: string[];
	/** 마지막 Hugging Face 올리기예요 (올린 적 없으면 null). */
	upload: { repo: string; state: JobStatus; url: string | null; error: string | null } | null;
}

/** 서빙 엔진이에요: cpu(llama.cpp · GGUF) · gpu(vLLM · 병합 모델 · 어댑터). */
export type Engine = 'cpu' | 'gpu';

/** LM 서빙 상태예요. CPU · GPU 중 하나만 떠요. */
export interface ServeStatus
{
	engine: Engine | null;
	/** queued 는 GPU 서빙이 작업 큐에서 GPU 를 기다리는 중이에요. */
	state: 'stopped' | 'queued' | 'starting' | 'running' | 'failed';
	name: string | null;
	/** 이 주소에서 부를 수 있는 모델 이름 모두예요 (첫 모델 + 같이 띄운 것). */
	names: string[];
	/** 띄운 지 몇 초예요. */
	seconds: number | null;
	/** OpenAI 호환 주소예요 (…/v1). */
	url: string;
	/** HEIMDALL_LM_SERVE_KEY 를 쓰는지예요 (값은 오지 않아요). */
	key: boolean;
	error: string | null;
	/** 뜨는 중일 때 로그 마지막 줄이에요 (무엇을 하는지). */
	detail: string | null;
	/** 뜬 뒤 최근 요청 로그 줄이에요 (새것부터, 본문 없음). */
	requests: string[];
}

/** 첫 모델과 같이 띄울 수 있는 모델 수예요 (서버의 MAX_ALSO). */
export const MAX_ALSO = 3;

/** 바깥(Caddy 뒤 스튜디오 주소)에서 부르는 OpenAI 호환 주소예요. 서빙 키가 있어야 열려요. */
export const outsideUrl = (origin: string): string => `${origin}/lm/v1`;

/** 엔진으로 띄울 수 있는 내보낸 것이에요 (CPU 는 GGUF, GPU 는 병합 모델 · 어댑터). */
export function servable(rows: readonly ExportRow[], engine: Engine): ExportRow[]
{
	const fits = (row: ExportRow): boolean =>
		engine === 'cpu' ? row.gguf !== null : row.format === 'merged' || row.format === 'adapter';
	return rows.filter((row) => row.state === 'done' && fits(row));
}

/** 형식 · 이름 · 크기 · 쓸 곳이에요. */
export const FORMATS: readonly [ExportFormat, string, string, string][] = [
	[
		'gguf',
		'GGUF',
		t('한 파일 · 양자화 · 0.6B 면 0.4 ~ 0.6GB', 'One file · quantized · 0.4–0.6GB for 0.6B'),
		t('llama.cpp · Ollama 로 GPU 없이', 'llama.cpp · Ollama, no GPU needed'),
	],
	[
		'merged',
		t('병합 모델', 'Merged model'),
		t('어댑터를 베이스에 합친 16bit 폴더 · 0.6B 면 약 1.2GB', 'Adapter merged into the base, 16-bit · ~1.2GB for 0.6B'),
		'Transformers · vLLM',
	],
	[
		'adapter',
		t('어댑터만', 'Adapter only'),
		t('LoRA 가중치만 · 수십 MB', 'LoRA weights only · tens of MB'),
		t('베이스와 같이 PEFT 로 · 어댑터 바꿔 끼우기', 'With the base via PEFT · swap adapters'),
	],
];

/** GGUF 양자화예요. K 양자화는 llama-quantize 가 있어야 해요. */
export const QUANTS: readonly [Quant, string][] = [
	['Q4_K_M', t('추천 · 가장 작아요', 'Recommended · smallest')],
	['Q5_K_M', t('조금 크고 조금 더 정확해요', 'A bit larger, a bit more accurate')],
	['Q8_0', t('거의 원본 그대로', 'Nearly lossless')],
	['F16', t('원본 그대로 · 가장 커요', 'Unquantized · largest')],
];

/** 내보낼 이름 기본값이에요: 베이스 이름 · 실험 번호 · (고른 체크포인트) · 양자화(또는 형식). */
export function defaultName(
	base: string | null,
	experiment: number,
	format: ExportFormat,
	quant: Quant,
	checkpoint: number | null = null,
): string
{
	const short = (base ?? 'model').split('/').pop() ?? 'model';
	const kind = format === 'gguf' ? quant : format;
	const step = checkpoint ? `-step${checkpoint}` : '';
	return `${short}-exp${experiment}${step}-${kind}`.toLowerCase().replace(/[^\w.-]/g, '-');
}

/** 내보낸 것을 바로 써 보는 명령이에요 (형식마다 달라요). */
export function tryCommand(row: ExportRow): string
{
	if (row.format === 'gguf' && row.gguf && row.vision)
		return `llama-mtmd-cli -m ${row.gguf} --mmproj ${row.path}/mmproj-F16.gguf --image photo.jpg -p '${t('이 사진에 뭐가 있어요?', 'What is in this photo?')}'`;
	if (row.format === 'gguf' && row.gguf)
	{
		return [
			`llama-cli -m ${row.gguf} -cnv`,
			'',
			'# Ollama',
			`echo 'FROM ${row.gguf}' > Modelfile`,
			`ollama create ${row.name} -f Modelfile && ollama run ${row.name}`,
		].join('\n');
	}
	if (row.format === 'merged' && row.vision)
	{
		return [
			'from transformers import AutoModelForImageTextToText, AutoProcessor',
			'',
			`model = AutoModelForImageTextToText.from_pretrained('${row.path}')`,
			`processor = AutoProcessor.from_pretrained('${row.path}')`,
		].join('\n');
	}
	const loader = row.format === 'adapter'
		? ['from peft import AutoPeftModelForCausalLM', `model = AutoPeftModelForCausalLM.from_pretrained('${row.path}')`]
		: ['from transformers import AutoModelForCausalLM', `model = AutoModelForCausalLM.from_pretrained('${row.path}')`];
	return [loader[0], 'from transformers import AutoTokenizer', '', loader[1], `tokenizer = AutoTokenizer.from_pretrained('${row.path}')`].join('\n');
}

/** OpenAI 호환 주소를 부르는 코드예요. 키는 값 대신 환경변수 이름으로 적어요. */
export function callSnippet(lang: CallLang, url: string, model: string, key: boolean): string
{
	const question = t('안녕하세요', 'Hello');
	if (lang === 'curl')
	{
		return [
			`curl ${url}/chat/completions \\`,
			'  -H "Content-Type: application/json" \\',
			...(key ? ['  -H "Authorization: Bearer $HEIMDALL_LM_SERVE_KEY" \\'] : []),
			`  -d '{"model": "${model}", "messages": [{"role": "user", "content": "${question}"}]}'`,
		].join('\n');
	}
	if (lang === 'python')
	{
		return [
			...(key ? ['import os'] : []),
			'from openai import OpenAI',
			'',
			`client = OpenAI(base_url="${url}", api_key=${key ? 'os.environ["HEIMDALL_LM_SERVE_KEY"]' : '"none"'})`,
			'r = client.chat.completions.create(',
			`    model="${model}", messages=[{"role": "user", "content": "${question}"}])`,
			'print(r.choices[0].message.content)',
		].join('\n');
	}
	return [
		"import OpenAI from 'openai';",
		'',
		`const client = new OpenAI({ baseURL: '${url}', apiKey: ${key ? 'process.env.HEIMDALL_LM_SERVE_KEY' : "'none'"} });`,
		'const r = await client.chat.completions.create({',
		`  model: '${model}', messages: [{ role: 'user', content: '${question}' }] });`,
		'console.log(r.choices[0].message.content);',
	].join('\n');
}
