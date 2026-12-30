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
	DataTable,
	Field,
	JobStatusBadge,
	ToggleChip,
} from '@/shared/ui';

import {
	buildCorpus,
	type CleanReport,
	type Corpora,
	type CorpusInput,
	type CorpusJob,
	fetchCorpora,
	uploadCorpusFile,
} from '../api/recipeApi';
import { tokenizeText } from '../api/storeApi';
import { useFetched, usePoll } from '../hooks/useFetched';
import { corpusName, EMBED_WIDTH, embeddingParams, type VocabGroup, VOCAB_SIZES, vocabGroups } from '../model/corpus';
import { NumberField } from './NumberField';
import { type FlowNode, RecipeFlow } from './RecipeParts';
import { SAMPLE } from './TokenizerCard';

const NODES: readonly FlowNode[] = [
	[t('글 올리기', 'Upload text'), t('위키 덤프 · TXT · PDF · parquet', 'Wiki dump · TXT · PDF · parquet'), false],
	[t('정리', 'Clean'), t('중복 · 잡음 지우기', 'Drop duplicates · noise'), false],
	[t('언어 거르기', 'Language filter'), t('한국어만', 'Korean only'), false],
	[t('토크나이저 학습', 'Train tokenizer'), 'BPE', false],
	[t('토큰화', 'Tokenize'), t('학습 · 검증 나누기', 'Train · val split'), false],
	[t('말뭉치 저장', 'Save corpus'), 'lm/datasets', false],
];

const STAGES: Readonly<Record<string, string>> = {
	clean: t('정리하는 중', 'Cleaning'),
	tokenizer: t('토크나이저 학습 중', 'Training tokenizer'),
	dataset: t('토큰화하는 중', 'Tokenizing'),
};

const START: CorpusInput = {
	source: '', name: '', vocab_size: 32000, dedupe: true, noise: true, korean: true, min_chars: 50,
};

/** 말뭉치 작업이 아직 도는지예요 (다시 읽을지 정해요). */
const busyJobs = (data: Corpora | null): boolean =>
	(data?.jobs ?? []).some((job) => job.status === 'queued' || job.status === 'running');

type Change = (values: Partial<CorpusInput>) => void;

interface PickProps
{
	data: Corpora | null;
	input: CorpusInput;
	change: Change;
	reload: () => void;
}

/** 원본 폴더 고르기 · 파일 올리기예요. */
function SourcePick({ data, input, change, reload }: PickProps): ReactElement
{
	const [folder, setFolder] = useState('');
	const [error, setError] = useState('');
	const upload = (file: File | undefined): void =>
	{
		if (!file)
		{
			return;
		}
		uploadCorpusFile(folder, file)
			.then(() =>
			{
				const source = `lm/corpora/${folder}`;
				change({ source, name: input.name || corpusName(source) });
				reload();
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	return (
		<div className="lm-chat__form">
			<ChipGroup label={t('원본 폴더 (lm/corpora)', 'Source folder (lm/corpora)')} showLabel>
				{(data?.sources ?? []).map((source) => (
					<ToggleChip
						key={source.path}
						pressed={input.source === source.path}
						onClick={() =>
							change({ source: source.path, name: corpusName(source.path) })}
					>
						{source.path.replace('lm/corpora/', '')} · {source.files} · {formatBytes(source.bytes)}
					</ToggleChip>
				))}
			</ChipGroup>
			<div className="lm-steps__row">
				<Field label={t('새 폴더 이름', 'New folder name')}>
					<input
						value={folder}
						onChange={(event) => setFolder(event.target.value.trim())}
					/>
				</Field>
				<Field label={t('파일 올리기', 'Upload a file')}>
					<input
						type="file"
						accept=".txt,.md,.pdf,.docx,.parquet"
						disabled={!folder}
						onChange={(event) => upload(event.target.files?.[0])}
					/>
				</Field>
			</div>
			{error && <Alert>{error}</Alert>}
		</div>
	);
}

/** 정리 · 어휘 설정이에요. */
function Options({ input, change }: { input: CorpusInput; change: Change }): ReactElement
{
	return (
		<div className="lm-chat__form">
			<div className="lm-steps__row">
				<Field label={t('말뭉치 이름', 'Corpus name')}>
					<input
						value={input.name}
						onChange={(event) => change({ name: event.target.value.trim() })}
					/>
				</Field>
				<NumberField label={t('짧은 글 버리기 (글자)', 'Drop shorter than (chars)')} value={input.min_chars} min={0} max={2000} step={10} onChange={(min_chars) => change({ min_chars })} />
			</div>
			<ChipGroup label={t('어휘 크기', 'Vocab size')} showLabel>
				{VOCAB_SIZES.map((size) => (
					<ToggleChip
						key={size}
						pressed={input.vocab_size === size}
						onClick={() => change({ vocab_size: size })}
					>
						{size / 1000}k
					</ToggleChip>
				))}
			</ChipGroup>
			<div className="lm-steps__row">
				<Checkbox checked={input.dedupe} onChange={(event) => change({ dedupe: event.target.checked })} label={t('같은 글 하나만', 'Drop duplicates')} />
				<Checkbox checked={input.noise} onChange={(event) => change({ noise: event.target.checked })} label={t('위키 · HTML 잡음 지우기', 'Strip wiki · HTML noise')} />
				<Checkbox checked={input.korean} onChange={(event) => change({ korean: event.target.checked })} label={t('한국어 글만', 'Korean text only')} />
			</div>
		</div>
	);
}

/** 원본 · 설정을 고르고 말뭉치 만들기를 줄 세워요. */
function BuildCard({ data, reload }: { data: Corpora | null; reload: () => void }): ReactElement
{
	const [input, setInput] = useState(START);
	const [note, setNote] = useState('');
	const [error, setError] = useState('');
	const change: Change = (values) => setInput((now) => ({ ...now, ...values }));
	const build = (): void =>
	{
		setError('');
		buildCorpus(input)
			.then((made) =>
			{
				setNote(made.reuses_clean
					? t(`작업 #${made.job}: 정리한 글을 다시 써요`, `Job #${made.job}: reusing the cleaned text`)
					: t(`작업 #${made.job} 을 줄 세웠어요`, `Queued job #${made.job}`));
				reload();
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	return (
		<Card title={t('말뭉치 레시피', 'Corpus recipe')}>
			<RecipeFlow nodes={NODES} />
			<SourcePick data={data} input={input} change={change} reload={reload} />
			<Options input={input} change={change} />
			<div>
				<Button variant="primary" onClick={build} disabled={!input.source || !input.name}>
					{t('말뭉치 만들기 (CPU 작업)', 'Build corpus (CPU job)')}
				</Button>
			</div>
			{note && <p className="lm-chat__note">{note}</p>}
			{error && <Alert>{error}</Alert>}
		</Card>
	);
}

function jobText(job: CorpusJob): string
{
	const ended: Partial<Record<CorpusJob['status'], string | undefined>> = {
		failed: job.error ?? undefined,
		done: job.result?.done,
	};
	if (job.status in ended)
	{
		return ended[job.status] ?? '';
	}
	const { stage = '', step = 0 } = job.progress ?? {};
	return stage ? `${step} / 3 · ${STAGES[stage] ?? stage}` : '';
}

function JobsTable({ jobs }: { jobs: CorpusJob[] }): ReactElement
{
	return (
		<DataTable label={t('말뭉치 작업', 'Corpus jobs')}>
			<thead>
				<tr>
					<th>#</th>
					<th>{t('이름', 'Name')}</th>
					<th className="data-table__num">{t('어휘', 'Vocab')}</th>
					<th>{t('상태', 'Status')}</th>
					<th>{t('진행 · 결과', 'Progress · result')}</th>
				</tr>
			</thead>
			<tbody>
				{jobs.map((job) => (
					<tr key={job.id}>
						<td className="mono">{job.id}</td>
						<td>{job.input.name}</td>
						<td className="data-table__num mono">{job.input.vocab_size.toLocaleString()}</td>
						<td><JobStatusBadge status={job.status} /></td>
						<td className="muted">{jobText(job)}</td>
					</tr>
				))}
			</tbody>
		</DataTable>
	);
}

/** 정리 보고서 하나예요: 남긴 글 · 까닭별 버린 글 · 예시. */
function CleanSummary({ report }: { report: CleanReport }): ReactElement
{
	const reasons: Readonly<Record<string, string>> = {
		short: t('짧음', 'short'), language: t('다른 언어', 'other language'), duplicate: t('중복', 'duplicate'),
	};
	return (
		<section className="lm-corpus__report">
			<h4>{report.name}</h4>
			<p className="muted">
				{t(
					`글 ${report.documents.toLocaleString()}개 중 ${report.kept.toLocaleString()}개 남김 · 중복 ${report.duplicate.toLocaleString()} · 다른 언어 ${report.language.toLocaleString()} · 짧음 ${report.short.toLocaleString()} · 잡음 지운 글 ${report.stripped.toLocaleString()} · ${report.characters.toLocaleString()}자`,
					`Kept ${report.kept.toLocaleString()} of ${report.documents.toLocaleString()} · duplicates ${report.duplicate.toLocaleString()} · other language ${report.language.toLocaleString()} · short ${report.short.toLocaleString()} · noise stripped ${report.stripped.toLocaleString()} · ${report.characters.toLocaleString()} chars`,
				)}
			</p>
			<ul className="lm-corpus__samples">
				{report.samples.kept.map((text) => <li key={text}>{text}</li>)}
				{report.samples.dropped.map((one) => (
					<li key={one.text} className="lm-corpus__dropped">
						<b>{reasons[one.reason] ?? one.reason}</b> {one.text}
					</li>
				))}
			</ul>
		</section>
	);
}

/** 데이터셋마다 이 문장의 토큰 수예요 (토크나이저를 하나씩 불러 세요). */
function useSentenceTokens(tokenizers: string[]): Record<string, number>
{
	const [counts, setCounts] = useState<Record<string, number>>({});
	const key = tokenizers.join('|');
	useEffect(() =>
	{
		let alive = true;
		for (const tokenizer of key ? key.split('|') : [])
		{
			tokenizeText(SAMPLE, [tokenizer])
				.then(([result]) =>
				{
					if (alive && result)
					{
						setCounts((now) => ({ ...now, [tokenizer]: result.count }));
					}
				})
				.catch(() => undefined);
		}
		return () =>
		{
			alive = false;
		};
	}, [key]);
	return counts;
}

interface GroupProps
{
	group: VocabGroup;
	counts: Record<string, number>;
	onRebuild: (name: string, corpus: string, size: number) => void;
}

/** 말뭉치 하나의 어휘 크기별 줄들이에요 (+ 아직 안 만든 크기로 다시 학습). */
function GroupRows({ group, counts, onRebuild }: GroupProps): ReactElement
{
	return (
		<>
			{group.rows.map((row) => (
				<tr key={row.path}>
					<td className="mono">{row.path.replace('lm/datasets/', '')}</td>
					<td className="data-table__num mono">{row.vocab_size.toLocaleString()}</td>
					<td className="data-table__num mono">{counts[row.tokenizer] ?? '…'}</td>
					<td className="data-table__num mono">{row.tokens_per_char?.toFixed(2) ?? '—'}</td>
					<td className="data-table__num mono">{(embeddingParams(row.vocab_size) / 1e6).toFixed(1)}M</td>
				</tr>
			))}
			{group.name && group.missing.length > 0 && (
				<tr>
					<td colSpan={5}>
						<span className="muted">{t('다른 크기로 다시 학습', 'Retrain at another size')} </span>
						{group.missing.map((size) => (
							<Button key={size} size="sm" onClick={() => onRebuild(group.name ?? '', group.corpus, size)}>
								{size / 1000}k
							</Button>
						))}
					</td>
				</tr>
			)}
		</>
	);
}

/** 어휘 크기에 따라: 이 문장 토큰 수 · 말뭉치 평균 글자당 토큰 · 임베딩 파라미터. */
function VocabTable({ data, reload }: { data: Corpora; reload: () => void }): ReactElement
{
	const groups = vocabGroups(data.datasets);
	const counts = useSentenceTokens(data.datasets.map((row) => row.tokenizer));
	const [error, setError] = useState('');
	const rebuild = (name: string, corpus: string, size: number): void =>
	{
		buildCorpus({ ...START, source: corpus, name, vocab_size: size })
			.then(reload)
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	return (
		<Card title={t('어휘 크기에 따라', 'By vocab size')}>
			<DataTable label={t('어휘 크기 비교', 'Vocab size comparison')}>
				<thead>
					<tr>
						<th>{t('데이터셋', 'Dataset')}</th>
						<th className="data-table__num">{t('어휘 크기', 'Vocab')}</th>
						<th className="data-table__num">{t('이 문장', 'This sentence')}</th>
						<th className="data-table__num">{t('말뭉치 평균 (글자당)', 'Corpus avg (per char)')}</th>
						<th className="data-table__num">{t(`임베딩 파라미터 (d=${EMBED_WIDTH})`, `Embedding params (d=${EMBED_WIDTH})`)}</th>
					</tr>
				</thead>
				<tbody>
					{groups.map((group) => (
						<GroupRows
							key={group.corpus}
							group={group}
							counts={counts}
							onRebuild={rebuild}
						/>
					))}
				</tbody>
			</DataTable>
			<p className="lm-chat__note">
				{t(`"이 문장" 은 "${SAMPLE}" 의 토큰 수예요. 말뭉치 평균은 글 끝 토큰을 뺀 토큰 수 ÷ 글자 수예요.`, `"This sentence" counts tokens of "${SAMPLE}". Corpus average is tokens (without end-of-text) ÷ characters.`)}
			</p>
			{error && <Alert>{error}</Alert>}
		</Card>
	);
}

/** 말뭉치(사전학습) 레시피예요: 원본 → 정리 → 토크나이저 → 토큰 데이터셋, 어휘 크기 비교. */
export function CorpusRecipe(): ReactElement
{
	const corpora = useFetched(fetchCorpora);
	const busy = busyJobs(corpora.data);
	const { reload } = corpora;
	usePoll(busy, reload);
	const data = corpora.data;
	return (
		<>
			{corpora.error && <Alert>{corpora.error}</Alert>}
			<BuildCard data={data} reload={reload} />
			{data && data.jobs.length > 0 && (
				<Card title={t('말뭉치 작업', 'Corpus jobs')}>
					<JobsTable jobs={data.jobs} />
				</Card>
			)}
			{data && data.cleaned.length > 0 && (
				<Card title={t('정리 결과', 'Cleaning results')}>
					{data.cleaned.map((report) => (
						<CleanSummary key={report.name} report={report} />
					))}
				</Card>
			)}
			{data && data.datasets.length > 0 && <VocabTable data={data} reload={reload} />}
		</>
	);
}
