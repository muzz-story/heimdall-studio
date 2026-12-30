import './LmChat.css';
import './LmSteps.css';

import { type ReactElement, useEffect, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { formatBytes } from '@/shared/lib/format';
import {
	Alert,
	Button,
	Card,
	Checkbox,
	ChipGroup,
	CodeBlock,
	DataTable,
	Field,
	JobStatusBadge,
	PageHeader,
	TechNote,
	TechNoteGrid,
	ToggleChip,
} from '@/shared/ui';

import { fetchExports, startExport, uploadExport } from '../api/exportApi';
import { fetchStore, type MyModel } from '../api/storeApi';
import { useFetched } from '../hooks/useFetched';
import { defaultName, type ExportFormat, type ExportRow, FORMATS, type Quant, QUANTS, tryCommand } from '../model/export';
import { catalogOf, stageLabel } from '../model/recipe';
import { ServePanel } from './ServePanel';

export type ExportTab = 'file' | 'serve';

const TABS: readonly [ExportTab, string, string][] = [
	['file', t('파일로 내보내기', 'Export files'), '#/lm/export'],
	['serve', t('API로 띄우기', 'Serve as an API'), '#/lm/export/serve'],
];

const POLL_MS = 3000;

const loadStore = (): Promise<{ mine: MyModel[] }> => fetchStore();

/** 내보낼 모델 이름이에요 (실험 · 단계 · 베이스 · 메모). */
function modelLabel(model: MyModel): string
{
	if (model.kind === 'pretrain')
	{
		return `#${model.experiment} ${t('처음부터 학습한 GPT', 'From-scratch GPT')}${model.note ? ` · ${model.note}` : ''}`;
	}
	const stage = stageLabel(model.objective);
	const note = model.note ? ` · ${model.note}` : '';
	return `#${model.experiment} ${stage} · ${model.base ?? ''} · ${(model.method ?? '').toUpperCase()}${note}`;
}

/** 형식 · 양자화 고르기예요. */
function FormatPick({ format, quant, gpt, onFormat, onQuant }: {
	format: ExportFormat;
	quant: Quant;
	/** 처음부터 학습한 GPT 는 어댑터가 없어서 그 칸을 숨겨요. */
	gpt: boolean;
	onFormat: (format: ExportFormat) => void;
	onQuant: (quant: Quant) => void;
}): ReactElement
{
	const info = FORMATS.find(([id]) => id === format);
	return (
		<>
			<ChipGroup label={t('형식', 'Format')} showLabel>
				{FORMATS.filter(([id]) => !gpt || id !== 'adapter').map(([id, label]) => (
					<ToggleChip key={id} pressed={format === id} onClick={() => onFormat(id)}>
						{label}
					</ToggleChip>
				))}
			</ChipGroup>
			{info && <p className="muted">{info[2]} · {info[3]}</p>}
			{format === 'gguf' && (
				<>
					<ChipGroup label={t('양자화', 'Quantization')} showLabel>
						{QUANTS.map(([id]) => (
							<ToggleChip key={id} pressed={quant === id} onClick={() => onQuant(id)}>
								{id}
							</ToggleChip>
						))}
					</ChipGroup>
					<p className="muted">{QUANTS.find(([id]) => id === quant)?.[1]}</p>
				</>
			)}
		</>
	);
}

/** 마지막(final) 대신 내보낼 체크포인트 고르기예요. 남은 체크포인트가 없으면 안 보여요. */
function CheckpointPick({ steps, value, onChange }: {
	steps: number[];
	value: number | null;
	onChange: (step: number | null) => void;
}): ReactElement | null
{
	if (steps.length === 0)
	{
		return null;
	}
	return (
		<Field
			label={t('어느 시점', 'Which point')}
			hint={t('평가 손실이 가장 낮았던 체크포인트를 고르면 외우기 전 모델을 내보내요', 'Pick the checkpoint with the lowest eval loss to export the model before it overfit')}
		>
			<select
				value={value ?? ''}
				onChange={(event) => onChange(Number(event.target.value) || null)}
			>
				<option value="">{t('마지막 (final)', 'Last (final)')}</option>
				{steps.map((step) => (
					<option key={step} value={step}>{t(`체크포인트 step ${step}`, `Checkpoint step ${step}`)}</option>
				))}
			</select>
		</Field>
	);
}

/** 라이선스가 따라간다는 안내예요. 아는 베이스면 라이선스 이름도 적어요. GPT 는 바꾸는 방식을 적어요. */
function licenseNote(model: MyModel): string
{
	if (model.kind === 'pretrain')
	{
		return t(
			'요즘 방식은 Llama(QK-Norm 이면 Qwen3), GPT-2 방식은 GPT2 표준 모델로 바꿔 내보내요. Gated Attention · MLA · Gated DeltaNet · MoE 를 켠 구조는 표준 모델에 없어서 작업이 멈춰요.',
			'Modern models export as Llama (Qwen3 with QK-Norm) and GPT-2 style as GPT2. Gated Attention, MLA, Gated DeltaNet or MoE have no standard model, so the job stops.',
		);
	}
	const base = model.base;
	const license = base ? catalogOf(base)?.license : undefined;
	return license
		? t(
			`베이스 라이선스 ${license} 파일이 함께 저장돼요.`,
			`The base license (${license}) file is saved alongside.`,
		)
		: t('베이스 모델의 LICENSE 파일이 함께 저장돼요.', "The base model's LICENSE file is saved alongside.");
}

/** 내보내기를 줄 세우고 결과 메시지를 남겨요. */
function useSubmit(onQueued: () => void): {
	message: { error: string; done: string };
	submit: (body: Parameters<typeof startExport>[0]) => Promise<boolean>;
}
{
	const [message, setMessage] = useState({ error: '', done: '' });
	const submit = async (body: Parameters<typeof startExport>[0]): Promise<boolean> =>
	{
		try
		{
			const { job } = await startExport(body);
			setMessage({ error: '', done: t(`작업 #${job} 로 줄 세웠어요`, `Queued as job #${job}`) });
			onQueued();
			return true;
		}
		catch (reason)
		{
			setMessage({ error: errorText(reason), done: '' });
			return false;
		}
	};
	return { message, submit };
}

/** 무엇을 · 어떤 형식으로 · 어떤 이름으로 내보낼지 고르고 내보내기를 줄 세워요. */
function ExportForm(
	{ models, onQueued }: { models: [MyModel, ...MyModel[]]; onQueued: () => void },
): ReactElement
{
	const [pick, setPick] = useState('');
	const [picked, setFormat] = useState<ExportFormat>('gguf');
	const [quant, setQuant] = useState<Quant>('Q4_K_M');
	const [typed, setTyped] = useState('');
	const [step, setStep] = useState<number | null>(null);
	const { message, submit } = useSubmit(onQueued);
	const model = models.find((item) => item.final === pick) ?? models[0];
	const checkpoint = step !== null && model.checkpoints.includes(step) ? step : null;
	const gpt = model.kind === 'pretrain';
	const format = gpt && picked === 'adapter' ? 'merged' : picked;
	const name = typed || defaultName(model.base ?? 'gpt', model.experiment, format, quant, checkpoint);
	const send = async (): Promise<void> =>
	{
		const { experiment, seed } = model;
		const body = { experiment, seed, checkpoint, format, quant, name };
		if (await submit(body))
		{
			setTyped('');
		}
	};
	return (
		<Card title={t('무엇을 · 어떻게 내보낼까요?', 'What and how to export')}>
			<div className="lm-chat__form">
				<Field label={t('모델', 'Model')}>
					<select value={model.final} onChange={(event) => setPick(event.target.value)}>
						{models.map((item) => (
							<option key={item.final} value={item.final}>{modelLabel(item)}</option>
						))}
					</select>
				</Field>
				<CheckpointPick steps={model.checkpoints} value={checkpoint} onChange={setStep} />
				<FormatPick
					format={format}
					quant={quant}
					gpt={gpt}
					onFormat={setFormat}
					onQuant={setQuant}
				/>
				<Field label={t('이름', 'Name')} hint={t('lm/exports/<이름> 에 저장해요', 'Saved to lm/exports/<name>')}>
					<input value={name} onChange={(event) => setTyped(event.target.value)} />
				</Field>
				<p className="muted">{licenseNote(model)}</p>
				{message.error && <Alert tone="error">{message.error}</Alert>}
				{message.done && <Alert tone="info">{message.done}</Alert>}
				<div>
					<Button variant="primary" disabled={!name} onClick={() => void send()}>
						{t('내보내기', 'Export')}
					</Button>
				</div>
			</div>
		</Card>
	);
}

/** 내보낼 수 있는 모델(끝난 SFT · DPO)을 읽고 고르는 칸을 보여요. */
function ExportPicker({ onQueued }: { onQueued: () => void }): ReactElement | null
{
	const store = useFetched(loadStore);
	const [first, ...rest] = store.data?.mine ?? [];
	if (store.error)
	{
		return <Alert tone="error">{store.error}</Alert>;
	}
	if (!store.data)
	{
		return null;
	}
	return first
		? <ExportForm models={[first, ...rest]} onQueued={onQueued} />
		: (
			<Alert tone="info">
				{t(
					'끝난 모델이 아직 없어요. 6단계에서 학습하면 여기서 내보내요.',
					'No finished models yet. Train one in step 6 to export it here.',
				)}
			</Alert>
		);
}

/** 내보낸 것들의 표예요. 바로 써 보는 명령을 펼쳐 봐요. */
function ExportTable(
	{ rows, onQueued }: { rows: ExportRow[]; onQueued: () => void },
): ReactElement
{
	return (
		<>
			<DataTable label={t('내보낸 것', 'Exports')}>
				<thead>
					<tr>
						<th scope="col">{t('이름', 'Name')}</th>
						<th scope="col">{t('형식', 'Format')}</th>
						<th scope="col">{t('크기', 'Size')}</th>
						<th scope="col">{t('상태', 'Status')}</th>
					</tr>
				</thead>
				<tbody>
					{rows.map((row) => (
						<tr key={row.name}>
							<td className="mono">{row.name}</td>
							<td>{row.format?.toUpperCase() ?? '—'}{row.quant ? ` · ${row.quant}` : ''}</td>
							<td>{row.size ? formatBytes(row.size) : '—'}</td>
							<td>
								<JobStatusBadge status={row.state} />
								{row.error && <p className="muted">{row.error}</p>}
							</td>
						</tr>
					))}
				</tbody>
			</DataTable>
			{/* 표 칸 안에 두면 긴 명령이 표를 옆으로 밀어서, 표 아래에 따로 펼쳐요. */}
			{rows.filter((row) => row.state === 'done').map((row) => (
				<details key={row.name}>
					<summary>{t(`${row.name} 바로 써 보기`, `Try ${row.name}`)}</summary>
					<CodeBlock>{tryCommand(row)}</CodeBlock>
				</details>
			))}
			{rows.filter((row) => row.state === 'done').map((row) => (
				<UploadForm key={`up-${row.name}`} row={row} onQueued={onQueued} />
			))}
		</>
	);
}

/** Hugging Face 저장소 이름 모양이에요 (조직/이름). */
const REPO = /^[\w-][\w.-]*\/[\w-][\w.-]*$/;

/** 다 내보낸 것 하나를 Hugging Face 모델 저장소에 올려요 (관리자 · 설정의 HF_TOKEN). */
function UploadForm({ row, onQueued }: { row: ExportRow; onQueued: () => void }): ReactElement
{
	const [repo, setRepo] = useState(row.upload?.repo ?? '');
	const [isPrivate, setPrivate] = useState(true);
	const [error, setError] = useState('');
	const upload = async (): Promise<void> =>
	{
		try
		{
			await uploadExport(row.name, repo.trim(), isPrivate);
			setError('');
			onQueued();
		}
		catch (reason)
		{
			setError(errorText(reason));
		}
	};
	const { upload: last } = row;
	return (
		<details>
			<summary>{t(`${row.name} Hugging Face 에 올리기`, `Upload ${row.name} to Hugging Face`)}</summary>
			<div className="lm-chat__form">
				<Field label={t('저장소 (조직/이름)', 'Repository (owner/name)')}>
					<input
						value={repo}
						placeholder="me/my-model"
						onChange={(event) => setRepo(event.target.value)}
					/>
				</Field>
				<Checkbox
					label={t('비공개로 올려요', 'Upload as private')}
					checked={isPrivate}
					onChange={(event) => setPrivate(event.target.checked)}
				/>
				<p className="muted">
					{t('설정의 HF_TOKEN (쓰기 권한) 으로 올려요. 모델 카드가 없으면 짧은 카드를 같이 올려요. 베이스 모델 라이선스를 확인하고 공개로 바꿔요.', 'Uses HF_TOKEN (write access) from Settings. Adds a short model card if there is none. Check the base model license before making it public.')}
				</p>
				{error && <Alert tone="error">{error}</Alert>}
				{last && (
					<p>
						<JobStatusBadge status={last.state} />{' '}
						{last.url
							? <a href={last.url} target="_blank" rel="noreferrer">{last.repo}</a>
							: <span className="mono">{last.repo}</span>}
						{last.error && <span className="muted"> · {last.error}</span>}
					</p>
				)}
				<div>
					<Button disabled={!REPO.test(repo.trim())} onClick={() => void upload()}>
						{t('올리기', 'Upload')}
					</Button>
				</div>
			</div>
		</details>
	);
}

/** 파일 내보내기 탭이에요. 줄 서 있는 내보내기가 있으면 몇 초마다 다시 읽어요. */
function ExportFiles(): ReactElement
{
	const exports = useFetched(fetchExports);
	const working = (state: string | undefined): boolean => state === 'queued' || state === 'running';
	const busy = (exports.data ?? []).some(
		(row) => working(row.state) || working(row.upload?.state),
	);
	const { reload } = exports;
	useEffect(() =>
	{
		if (!busy)
		{
			return undefined;
		}
		const timer = window.setInterval(reload, POLL_MS);
		return () => window.clearInterval(timer);
	}, [busy, reload]);
	return (
		<>
			<ExportPicker onQueued={reload} />
			{exports.error && <Alert tone="error">{exports.error}</Alert>}
			{exports.data && exports.data.length > 0 && (
				<ExportTable rows={exports.data} onQueued={reload} />
			)}
		</>
	);
}

/** 8단계 내보내기예요: 파일로 내보내기 · API로 띄우기. */
export function LmExportPage({ tab }: { tab: ExportTab }): ReactElement
{
	return (
		<div className="lm-steps">
			<PageHeader step={8} title={t('내보내기', 'Export')}>
				{t(
					'학습한 모델을 쓸 곳에 맞는 형식으로 저장하거나, OpenAI 호환 API 로 띄워요. 베이스 모델의 라이선스가 함께 따라가요.',
					'Save your trained model in the format you need, or serve it as an OpenAI-compatible API. The base model license goes with it.',
				)}
			</PageHeader>
			<ChipGroup label={t('보기', 'View')}>
				{TABS.map(([id, label, href]) => (
					<ToggleChip
						key={id}
						pressed={tab === id}
						onClick={() => { window.location.hash = href; }}
					>
						{label}
					</ToggleChip>
				))}
			</ChipGroup>
			{tab === 'serve' ? <ServePanel /> : <ExportFiles />}
			<TechNoteGrid>
				<TechNote title={t('GGUF Q4_K_M 이 뭐예요?', 'What is GGUF Q4_K_M?')}>
					{t(
						'GGUF 는 llama.cpp · Ollama 같은 도구가 CPU 나 작은 GPU 에서 모델을 돌릴 때 쓰는 한 파일 형식이에요. Q4_K_M 은 가중치를 4bit 남짓으로 줄여서 크기가 약 1/4 로 줄고 품질은 거의 그대로예요.',
						'GGUF is the single-file format llama.cpp and Ollama use to run models on a CPU or small GPU. Q4_K_M squeezes weights to about 4 bits: roughly a quarter of the size with nearly the same quality.',
					)}
				</TechNote>
				<TechNote title={t('OpenAI 호환이 뭐가 좋아요?', 'Why OpenAI-compatible?')}>
					{t(
						'이미 OpenAI API 를 쓰는 코드라면 주소(base_url)와 모델 이름만 바꾸면 내 모델로 바뀌어요. 사내 챗봇 같은 앱에 바로 붙여 볼 수 있어요.',
						'Code that already uses the OpenAI API switches to your model by changing only the base_url and model name, so you can plug it into an app right away.',
					)}
				</TechNote>
			</TechNoteGrid>
		</div>
	);
}
