import { type ReactElement, useEffect, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { formatDuration } from '@/shared/lib/format';
import { Alert, Badge, Button, Card, ChipGroup, CodeBlock, Field, type Tone, ToggleChip } from '@/shared/ui';

import { fetchExports, fetchServe, type ServeAnswer, startServe, stopServe, testServe } from '../api/exportApi';
import { useFetched } from '../hooks/useFetched';
import {
	type CallLang,
	callSnippet,
	type Engine,
	type ExportRow,
	MAX_ALSO,
	outsideUrl,
	servable,
	type ServeStatus,
} from '../model/export';
import { NumberField } from './NumberField';

const POLL_MS = 3000;

const STATE_LABELS: Record<ServeStatus['state'], [string, Tone]> = {
	running: [t('실행 중', 'Running'), 'success'],
	queued: [t('GPU 를 기다려요', 'Waiting for the GPU'), 'primary'],
	starting: [t('불러오는 중', 'Loading'), 'primary'],
	failed: [t('멈춤', 'Stopped with an error'), 'warning'],
	stopped: [t('꺼짐', 'Off'), 'neutral'],
};

/** 엔진 이름 · 설명이에요. */
const ENGINES: Record<Engine, [string, string]> = {
	cpu: [
		'llama.cpp · CPU',
		t('GGUF 를 CPU 로 띄워요. 느리지만 GPU 학습과 같이 돌아가요.', 'Serves a GGUF on the CPU. Slower, but runs alongside GPU training.'),
	],
	gpu: [
		'vLLM · GPU',
		t('병합 모델이나 어댑터(베이스 + LoRA)를 GPU 로 띄워요. 빠르지만 떠 있는 동안 GPU 학습은 작업 큐에서 기다려요.', 'Serves a merged model or an adapter (base + LoRA) on the GPU. Fast, but GPU training waits in the job queue while it runs.'),
	],
};

const ENGINE_ORDER: readonly Engine[] = ['cpu', 'gpu'];

const EMPTY: Record<Engine, string> = {
	cpu: t('GGUF 로 내보낸 모델이 아직 없어요. "파일로 내보내기" 에서 GGUF 로 내보내면 여기서 띄워요.', 'No GGUF exports yet. Export one as GGUF under "Export files" to serve it here.'),
	gpu: t('병합 모델 · 어댑터로 내보낸 것이 아직 없어요. "파일로 내보내기" 에서 내보내면 GPU 로 띄워요.', 'No merged or adapter exports yet. Export one under "Export files" to serve it on the GPU.'),
};

const LANGS: readonly [CallLang, string][] = [['curl', 'curl'], ['python', 'Python'], ['js', 'JavaScript']];

/** 서빙 상태를 몇 초마다 다시 읽어요. */
interface Serve
{
	status: ServeStatus | null;
	error: string;
	set: (status: ServeStatus) => void;
}

function useServe(): Serve
{
	const [status, setStatus] = useState<ServeStatus | null>(null);
	const [error, setError] = useState('');
	useEffect(() =>
	{
		const load = (): void =>
		{
			fetchServe().then(setStatus).catch((reason: unknown) => setError(errorText(reason)));
		};
		load();
		const timer = window.setInterval(load, POLL_MS);
		return () => window.clearInterval(timer);
	}, []);
	return { status, error, set: setStatus };
}

/** 띄울 모델 고르기와 (CPU 면) 스레드 수예요. */
interface PickProps
{
	engine: Engine;
	rows: ExportRow[];
	name: string;
	threads: number;
	gpuMemory: number;
	also: string[];
	onAlso: (also: string[]) => void;
	onPick: (name: string) => void;
	onThreads: (threads: number) => void;
	onGpuMemory: (share: number) => void;
}

function ModelPick(props: PickProps): ReactElement
{
	const { engine, rows, name, threads, gpuMemory, also, onAlso, onPick, onThreads, onGpuMemory } =
		props;
	const fits = (row: ExportRow): boolean => engine === 'cpu' || row.format === 'adapter';
	const others = rows.filter((row) => row.name !== name && fits(row));
	const toggle = (other: string): void =>
	{
		if (also.includes(other))
		{
			onAlso(also.filter((item) => item !== other));
		}
		else if (also.length < MAX_ALSO)
		{
			onAlso([...also, other]);
		}
	};
	return (
		<>
			<Field label={engine === 'cpu' ? t('띄울 모델 (GGUF)', 'Model to serve (GGUF)') : t('띄울 모델 (병합 모델 · 어댑터)', 'Model to serve (merged or adapter)')}>
				<select value={name} onChange={(event) => onPick(event.target.value)}>
					{rows.map((row) => (
						<option key={row.name} value={row.name}>{row.name}</option>
					))}
				</select>
			</Field>
			{others.length > 0 && (
				<ChipGroup label={t(`같이 띄우기 (${MAX_ALSO}개까지)`, `Serve alongside (up to ${MAX_ALSO})`)} showLabel>
					{others.map((row) => (
						<ToggleChip
							key={row.name}
							pressed={also.includes(row.name)}
							onClick={() => toggle(row.name)}
						>
							{row.name}
						</ToggleChip>
					))}
				</ChipGroup>
			)}
			{also.length > 0 && (
				<p className="muted">
					{engine === 'cpu'
						? t('한 주소에 띄우고 요청의 model 이름으로 골라요 (llama-server 라우터, 부를 때 불러와요).', 'One address; the request\'s model name picks one (llama-server router, loaded on first call).')
						: t('같은 베이스의 어댑터끼리 vLLM 한 벌에 같이 붙여요. 요청의 model 이름으로 골라요.', 'Adapters on the same base share one vLLM. The request\'s model name picks one.')}
				</p>
			)}
			{engine === 'cpu' && (
				<NumberField
					label={t('CPU 스레드', 'CPU threads')}
					value={threads}
					min={1}
					max={64}
					step={1}
					hint={t('보통 코어 수의 절반 ~ 전부', 'Usually half to all of the cores')}
					onChange={onThreads}
				/>
			)}
			{engine === 'gpu' && (
				<NumberField
					label={t('GPU 메모리 비율', 'GPU memory share')}
					value={gpuMemory}
					min={0.2}
					max={0.95}
					step={0.05}
					hint={t('모델 + KV 캐시로 미리 잡아요. 0.6B 면 0.6, 큰 모델 · 긴 대화면 올려요', 'Reserved for the model + KV cache. 0.6 suits 0.6B; raise it for bigger models or long chats')}
					onChange={onGpuMemory}
				/>
			)}
		</>
	);
}

/** 엔진 · 띄울 모델 · CPU 스레드를 고르고 띄워요. */
function StartForm({ onStarted }: { onStarted: (status: ServeStatus) => void }): ReactElement
{
	const exports = useFetched(fetchExports);
	const [engine, setEngine] = useState<Engine>('cpu');
	const rows = servable(exports.data ?? [], engine);
	const [pick, setPick] = useState('');
	const [threads, setThreads] = useState(8);
	const [gpuMemory, setGpuMemory] = useState(0.6);
	const [chosen, setAlso] = useState<string[]>([]);
	const [error, setError] = useState('');
	const name = rows.some((row) => row.name === pick) ? pick : rows[0]?.name ?? '';
	const also = chosen.filter((other) => other !== name && rows.some((row) => row.name === other));
	const start = async (): Promise<void> =>
	{
		try
		{
			onStarted(await startServe(name, threads, engine, gpuMemory, also));
			setError('');
		}
		catch (reason)
		{
			setError(errorText(reason));
		}
	};
	return (
		<div className="lm-chat__form">
			<ChipGroup label={t('실행 엔진', 'Engine')} showLabel>
				{ENGINE_ORDER.map((id) => (
					<ToggleChip key={id} pressed={engine === id} onClick={() => setEngine(id)}>
						{ENGINES[id][0]}
					</ToggleChip>
				))}
			</ChipGroup>
			<p className="muted">{ENGINES[engine][1]}</p>
			{exports.data && rows.length === 0
				? <Alert tone="info">{EMPTY[engine]}</Alert>
				: (
					<ModelPick
						engine={engine}
						rows={rows}
						name={name}
						threads={threads}
						gpuMemory={gpuMemory}
						also={also}
						onAlso={setAlso}
						onPick={setPick}
						onThreads={setThreads}
						onGpuMemory={setGpuMemory}
					/>
				)}
			{error && <Alert tone="error">{error}</Alert>}
			<div>
				<Button variant="primary" disabled={!name} onClick={() => void start()}>{t('띄우기', 'Start')}</Button>
			</div>
		</div>
	);
}

/** 띄운 모델을 부르는 코드예요 (curl · Python · JavaScript). */
function CallCode({ status }: { status: ServeStatus }): ReactElement
{
	const [lang, setLang] = useState<CallLang>('python');
	return (
		<Card title={t('부르는 법', 'How to call it')} aside={<span className="mono">{status.url}</span>}>
			<div className="lm-chat__form">
				<ChipGroup label={t('언어', 'Language')}>
					{LANGS.map(([id, label]) => (
						<ToggleChip key={id} pressed={lang === id} onClick={() => setLang(id)}>
							{label}
						</ToggleChip>
					))}
				</ChipGroup>
				<CodeBlock>{callSnippet(lang, status.url, status.name ?? '', status.key)}</CodeBlock>
				<p className="muted">
					{status.key
						? t('HEIMDALL_LM_SERVE_KEY 키가 있어야 불러요.', 'Calls need the HEIMDALL_LM_SERVE_KEY key.')
						: t('키 없이 이 PC(127.0.0.1)에서만 열려요. 키를 쓰려면 ~/.config/heimdall/.env 에 HEIMDALL_LM_SERVE_KEY 를 넣고 다시 띄워요.', 'Open on this PC (127.0.0.1) only, with no key. To require one, put HEIMDALL_LM_SERVE_KEY in ~/.config/heimdall/.env and restart it.')}
					{status.names.length > 1 && t(` 모델 이름: ${status.names.join(' · ')}.`, ` Model names: ${status.names.join(' · ')}.`)}
				</p>
				{status.key
					? (
						<p className="muted">
							{t('바깥(다른 PC)에서는 스튜디오 주소 ', 'From outside (another PC) use the studio address ')}
							<span className="mono">{outsideUrl(window.location.origin)}</span>
							{t(' 로 같은 키를 붙여 불러요. 로그인 없이 키로만 확인해요.', ' with the same key. Only the key is checked, no login.')}
						</p>
					)
					: <p className="muted">{t('바깥(다른 PC)에서 부르는 /lm/v1 주소는 키가 있어야 열려요.', 'The outside /lm/v1 address opens only with a key.')}</p>}
			</div>
		</Card>
	);
}

/** 띄운 모델에 질문 하나를 보내 봐요 (밖에서 부르는 것과 같은 주소로). */
function TryIt({ names }: { names: string[] }): ReactElement
{
	const [model, setModel] = useState('');
	const [prompt, setPrompt] = useState('');
	const [answer, setAnswer] = useState<ServeAnswer | null>(null);
	const [error, setError] = useState('');
	const [busy, setBusy] = useState(false);
	const send = async (): Promise<void> =>
	{
		setBusy(true);
		try
		{
			setAnswer(await testServe(prompt, model || null));
			setError('');
		}
		catch (reason)
		{
			setError(errorText(reason));
		}
		setBusy(false);
	};
	return (
		<Card title={t('바로 써 보기', 'Try it')}>
			<div className="lm-chat__form">
				{names.length > 1 && (
					<Field label={t('모델', 'Model')}>
						<select
							value={model || names[0]}
							onChange={(event) => setModel(event.target.value)}
						>
							{names.map((name) => <option key={name} value={name}>{name}</option>)}
						</select>
					</Field>
				)}
				<Field label={t('질문', 'Question')}>
					<textarea
						rows={2}
						value={prompt}
						onChange={(event) => setPrompt(event.target.value)}
					/>
				</Field>
				<div>
					<Button disabled={busy || !prompt.trim()} onClick={() => void send()}>
						{busy ? t('답을 기다려요…', 'Waiting…') : t('보내기', 'Send')}
					</Button>
				</div>
				{error && <Alert tone="error">{error}</Alert>}
				{answer && (
					<>
						<p className="lm-chat__text">{answer.text}</p>
						<p className="muted">
							{t(`토큰 ${answer.tokens ?? '—'}개 · ${answer.seconds}초`, `${answer.tokens ?? '—'} tokens · ${answer.seconds}s`)}
							{answer.tokens_per_s ? ` · ${answer.tokens_per_s.toFixed(1)} tok/s` : ''}
						</p>
					</>
				)}
			</div>
		</Card>
	);
}

/** 서빙 상태 줄이에요: 상태 · 모델 · 엔진 · 띄운 지 얼마 · 끄기. */
function StatusRow(
	{ status, onStopped }: { status: ServeStatus; onStopped: (status: ServeStatus) => void },
): ReactElement
{
	const [label, tone] = STATE_LABELS[status.state];
	return (
		<div className="lm-chat__form">
			<p>
				<Badge tone={tone}>{label}</Badge>{' '}
				{status.name && <b className="mono">{status.names.join(' · ')}</b>}
				{status.engine && status.name && ` · ${ENGINES[status.engine][0]}`}
				{status.seconds !== null && ` · ${t(`${formatDuration(status.seconds)}째`, `up ${formatDuration(status.seconds)}`)}`}
			</p>
			{status.state === 'queued' && (
				<p className="muted">
					{t('GPU 를 쓰는 작업이 끝나면 띄워요. ', 'It starts once the job using the GPU ends. ')}
					<a href="#/queue">{t('작업 큐 보기 →', 'Open the job queue →')}</a>
				</p>
			)}
			{status.detail && <p className="muted mono">{status.detail}</p>}
			{status.error && <Alert tone="error">{status.error}</Alert>}
			{isAlive(status) && (
				<div>
					<Button onClick={() => void stopServe().then(onStopped)}>{t('끄기', 'Stop')}</Button>
				</div>
			)}
		</div>
	);
}

/** 떠 있거나 뜨는 중이거나 GPU 를 기다리는지예요. */
function isAlive(status: ServeStatus | null): boolean
{
	return status?.state === 'running' || status?.state === 'starting' || status?.state === 'queued';
}

/** API로 띄우기 탭이에요: 띄우기 · 상태 · 부르는 법 · 바로 써 보기. */
export function ServePanel(): ReactElement
{
	const { status, error, set } = useServe();
	const alive = isAlive(status);
	return (
		<>
			{error && <Alert tone="error">{error}</Alert>}
			<Card title={t('OpenAI 호환 API', 'OpenAI-compatible API')}>
				{status && <StatusRow status={status} onStopped={set} />}
				{status && !alive && <StartForm onStarted={set} />}
			</Card>
			{status?.state === 'running' && (
				<>
					<CallCode status={status} />
					<TryIt names={status.names} />
					<Card title={t('최근 요청', 'Recent requests')}>
						{status.requests.length > 0
							? <CodeBlock>{status.requests.join('\n')}</CodeBlock>
							: <p className="muted">{t('아직 요청이 없어요', 'No requests yet')}</p>}
					</Card>
				</>
			)}
		</>
	);
}
