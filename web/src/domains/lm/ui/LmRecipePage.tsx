import './LmSteps.css';

import { type ReactElement, useCallback, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { formatBytes, formatDuration } from '@/shared/lib/format';
import {
	Alert,
	Badge,
	Button,
	Card,
	Checkbox,
	ChipGroup,
	DataTable,
	Field,
	JobStatusBadge,
	PageHeader,
	TechNote,
	TechNoteGrid,
	ToggleChip,
} from '@/shared/ui';

import {
	createRecipe,
	type DocFile,
	type Draft,
	type DraftState,
	fetchDocs,
	fetchDrafts,
	fetchRecipes,
	type RecipeRow,
	reviewDraft,
	saveRecipe,
	uploadDoc,
} from '../api/recipeApi';
import { useFetched } from '../hooks/useFetched';
import { useJobWatch } from '../hooks/useJobWatch';
import { useRecipe } from '../hooks/useRecipe';
import { badgeOf, counts, type DraftFilter, FILTERS, matches } from '../model/drafts';
import { CATALOG } from '../model/recipe';
import { NumberField } from './NumberField';
import { CorpusRecipe } from './CorpusRecipe';
import { PairRecipe } from './PairRecipe';
import { type FlowNode, RecipeFlow, StepNav } from './RecipeParts';
import { TokenizerCard } from './TokenizerCard';

type Kind = 'sft' | 'pt' | 'dpo';

/** 만들 데이터 종류예요. */
const KINDS: readonly { id: Kind; name: string; does: string; use: string }[] = [
	{ id: 'sft', name: t('대화 데이터 (SFT)', 'Chat data (SFT)'), does: t('문서에서 질문 · 답 쌍을 만들어요.', 'Makes question · answer pairs from documents.'), use: t('파인튜닝 · SFT 단계에 써요', 'For fine-tuning (SFT)') },
	{ id: 'pt', name: t('말뭉치 (사전학습)', 'Corpus (pretraining)'), does: t('긴 글을 정리하고 토크나이저를 학습해요.', 'Cleans long text and trains a tokenizer.'), use: t('처음부터 학습에 써요', 'For training from scratch') },
	{ id: 'dpo', name: t('선호 쌍 (DPO)', 'Preference pairs (DPO)'), does: t('같은 질문에 좋은 답 · 나쁜 답을 짝지어요.', 'Pairs a good and a bad answer to one question.'), use: t('SFT 다음 단계에 써요', 'Comes after SFT') },
];

/** 레시피 흐름이에요 (이름, 설명, 사람이 하는 단계인지). */
const NODES: readonly FlowNode[] = [
	[t('문서 올리기', 'Upload docs'), 'TXT · MD · CSV · PDF · DOCX', false],
	[t('텍스트 읽기', 'Read text'), t('CSV 는 줄마다 "열: 값"', 'CSV rows as "column: value"'), false],
	[t('나누기', 'Split'), t('문단째 N자 안팎', 'About N chars, by paragraph'), false],
	[t('질문 · 답 만들기', 'Write Q · A'), t('로컬 오픈 모델', 'Local open model'), false],
	[t('검수', 'Review'), t('승인한 것만', 'Approved only'), true],
	[t('데이터셋 저장', 'Save dataset'), 'ChatML · train / eval', false],
];

/** 초안을 쓸 수 있는 모델이에요 (약관 승인이 필요 없는 공개 모델). */
const WRITERS = CATALOG.filter((model) => !model.gated).map((model) => model.id);

function KindCards({ kind, onPick }: { kind: Kind; onPick: (kind: Kind) => void }): ReactElement
{
	return (
		<div className="lm-steps__methods" role="radiogroup" aria-label={t('만들 데이터', 'Data to make')}>
			{KINDS.map((one) => (
				<button
					key={one.id}
					type="button"
					role="radio"
					aria-checked={one.id === kind}
					className={`lm-steps__method${one.id === kind ? ' lm-steps__method--on' : ''}`}
					onClick={() => onPick(one.id)}
				>
					<span className="lm-steps__method-name">{one.name}</span>
					<span className="lm-steps__method-does">{one.does}</span>
					<span className="muted">{one.use}</span>
				</button>
			))}
		</div>
	);
}

interface Settings
{
	name: string;
	docs: string[];
	model: string;
	chunk: number;
	per_chunk: number;
}

const START: Settings = { name: '', docs: [], model: 'Qwen/Qwen3-1.7B', chunk: 800, per_chunk: 2 };

interface DocsProps
{
	files: DocFile[];
	settings: Settings;
	change: (values: Partial<Settings>) => void;
	onUpload: (file: File) => void;
	busy: boolean;
}

/** 넣을 문서 고르기 · 올리기예요. */
function DocList({ files, settings, change, onUpload, busy }: DocsProps): ReactElement
{
	const flip = (path: string, on: boolean): void => change({
		docs: on ? [...settings.docs, path] : settings.docs.filter((doc) => doc !== path),
	});
	return (
		<div className="lm-chat__form">
			{files.length === 0 && <p className="muted">{t('아직 올린 문서가 없어요.', 'No documents uploaded yet.')}</p>}
			{files.map((file) => (
				<Checkbox
					key={file.path}
					checked={settings.docs.includes(file.path)}
					onChange={(event) => flip(file.path, event.target.checked)}
					label={`${file.path.split('/').pop() ?? file.path} · ${formatBytes(file.bytes)}`}
				/>
			))}
			<Field label={t('+ 문서 올리기 (.txt · .md · .csv · .pdf · .docx)', '+ Upload a document (.txt · .md · .csv · .pdf · .docx)')}>
				<input
					type="file"
					accept=".txt,.md,.csv,.pdf,.docx"
					disabled={busy}
					onChange={(event) =>
					{
						const file = event.target.files?.[0];
						if (file)
						{
							onUpload(file);
						}
					}}
				/>
			</Field>
		</div>
	);
}

/** 레시피 설정이에요: 이름 · 모델 · 나누기 · 조각마다 질문 수. */
function SettingRow({ settings, change }: Pick<DocsProps, 'settings' | 'change'>): ReactElement
{
	return (
		<div className="lm-steps__row">
			<Field label={t('레시피 이름', 'Recipe name')}>
				<input value={settings.name} placeholder={t('예: 요금 FAQ', 'e.g. Pricing FAQ')} onChange={(event) => change({ name: event.target.value })} />
			</Field>
			<Field label={t('질문 · 답을 쓸 모델', 'Model that writes Q · A')} hint={t('이 PC 의 GPU 에서 돌아요', 'Runs on this PC\'s GPU')}>
				<select className="mono" value={settings.model} onChange={(event) => change({ model: event.target.value })}>
					{WRITERS.map((id) => <option key={id} value={id}>{id}</option>)}
				</select>
			</Field>
			<NumberField label={t('나누기 (글자)', 'Split (chars)')} value={settings.chunk} min={200} max={4000} step={100} onChange={(chunk) => change({ chunk })} />
			<NumberField label={t('조각마다 질문', 'Questions per chunk')} value={settings.per_chunk} min={1} max={5} step={1} onChange={(per_chunk) => change({ per_chunk })} />
		</div>
	);
}

interface RunProps
{
	onStarted: (id: number) => void;
}

/** 문서 · 설정을 정하고 레시피를 실행해요 (GPU 작업). */
function RunCard({ onStarted }: RunProps): ReactElement
{
	const files = useFetched(fetchDocs);
	const [settings, setSettings] = useState(START);
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState('');
	const change = (values: Partial<Settings>): void =>
		setSettings((old) => ({ ...old, ...values }));
	const act = async (work: () => Promise<void>): Promise<void> =>
	{
		setBusy(true);
		setError('');
		try
		{
			await work();
		}
		catch (reason)
		{
			setError(errorText(reason));
		}
		setBusy(false);
	};
	const upload = (file: File): Promise<void> => act(async () =>
	{
		const { path } = await uploadDoc(file);
		files.reload();
		change({ docs: [...settings.docs, path] });
	});
	const run = (): Promise<void> => act(async () =>
	{
		const made = await createRecipe({ ...settings, name: settings.name.trim() });
		onStarted(made.id);
	});
	const ready = settings.name.trim() !== '' && settings.docs.length > 0;
	return (
		<Card title={t('넣은 문서 · 설정', 'Documents · settings')}>
			<div className="lm-chat__form">
				{(error || files.error) && <Alert>{error || files.error}</Alert>}
				<DocList
					files={files.data ?? []}
					settings={settings}
					change={change}
					onUpload={(file) => void upload(file)}
					busy={busy}
				/>
				<SettingRow settings={settings} change={change} />
				<RecipeFlow nodes={NODES.map(([name, sub, human]) => [name, sub.replace('N', String(settings.chunk)), human])} />
				<div className="lm-chat__actions">
					<Button variant="primary" disabled={busy || !ready} onClick={() => void run()}>{t('레시피 실행', 'Run recipe')}</Button>
					<span className="muted">{t('GPU 작업으로 줄 서요. 학습과 같은 줄이라 학습 중이면 기다려요.', 'Queued as a GPU job; waits while training runs.')}</span>
				</div>
			</div>
		</Card>
	);
}

/** 레시피 진행 글이에요 (조각 n / 전체 · 남은 시간). */
function progressText(row: RecipeRow): string
{
	const { progress } = row;
	if (row.status !== 'running' || !progress?.of)
	{
		return '';
	}
	const left = progress.eta_s ? ` · ${t('약', 'about')} ${formatDuration(progress.eta_s)}` : '';
	return t(`조각 ${progress.step ?? 0}/${progress.of}${left}`, `chunk ${progress.step ?? 0}/${progress.of}${left}`);
}

interface ListProps
{
	rows: RecipeRow[];
	picked: number | null;
	onPick: (id: number) => void;
}

function RecipeTable({ rows, picked, onPick }: ListProps): ReactElement
{
	return (
		<DataTable label={t('데이터 레시피', 'Data recipes')}>
			<thead>
				<tr>
					<th>#</th>
					<th>{t('이름', 'Name')}</th>
					<th>{t('모델', 'Model')}</th>
					<th>{t('상태', 'Status')}</th>
					<th className="data-table__num">{t('초안', 'Drafts')}</th>
					<th className="data-table__num">{t('승인', 'Approved')}</th>
					<th />
				</tr>
			</thead>
			<tbody>
				{rows.map((row) => (
					<tr key={row.id} aria-selected={row.id === picked}>
						<td className="mono">{row.id}</td>
						<td>{row.name}{row.saved && <span className="muted mono"> → {row.saved}</span>}</td>
						<td className="mono">{row.model}</td>
						<td>{row.status && <JobStatusBadge status={row.status} />} <span className="muted">{progressText(row)}</span></td>
						<td className="data-table__num mono">{row.drafts}</td>
						<td className="data-table__num mono">{row.ok}</td>
						<td><Button size="sm" disabled={row.drafts === 0} onClick={() => onPick(row.id)}>{t('검수', 'Review')}</Button></td>
					</tr>
				))}
			</tbody>
		</DataTable>
	);
}

interface DraftProps
{
	draft: Draft;
	onChange: (draft: Draft) => void;
}

/** 초안 하나를 고치는 칸이에요. 저장하면 승인돼요. */
function DraftEdit({ draft, onChange, onClose }: DraftProps & { onClose: () => void }): ReactElement
{
	const [question, setQuestion] = useState(draft.question);
	const [answer, setAnswer] = useState(draft.answer);
	const [error, setError] = useState('');
	const save = async (): Promise<void> =>
	{
		try
		{
			onChange(await reviewDraft(draft.id, { question, answer }));
			onClose();
		}
		catch (reason)
		{
			setError(errorText(reason));
		}
	};
	return (
		<div className="lm-chat__form">
			{error && <Alert>{error}</Alert>}
			<Field label={t('질문', 'Question')}>
				<textarea
					rows={2}
					value={question}
					onChange={(event) => setQuestion(event.target.value)}
				/>
			</Field>
			<Field label={t('답', 'Answer')}>
				<textarea
					rows={4}
					value={answer}
					onChange={(event) => setAnswer(event.target.value)}
				/>
			</Field>
			<div className="lm-chat__actions">
				<Button variant="primary" size="sm" disabled={!question.trim() || !answer.trim()} onClick={() => void save()}>{t('고쳐서 승인', 'Save and approve')}</Button>
				<Button size="sm" onClick={onClose}>{t('그만두기', 'Cancel')}</Button>
			</div>
		</div>
	);
}

/** 초안 하나예요: 상태 · 질문 · 답 · 원문, 승인 · 고치기 · 버리기. */
function DraftItem({ draft, onChange }: DraftProps): ReactElement
{
	const [editing, setEditing] = useState(false);
	const [label, tone] = badgeOf(draft);
	const mark = (state: DraftState): void =>
	{
		reviewDraft(draft.id, { state }).then(onChange).catch(() => undefined);
	};
	return (
		<li className="lm-recipe__draft">
			<div className="lm-recipe__draft-head">
				<Badge tone={tone}>{label}</Badge>
				<span className="mono muted">{draft.source} · {t('조각', 'chunk')} {draft.chunk_no} · {t('확률', 'prob')} {Math.round(draft.prob * 100)}%</span>
			</div>
			{editing
				? <DraftEdit draft={draft} onChange={onChange} onClose={() => setEditing(false)} />
				: (
					<>
						<p><strong>{t('사용자', 'User')}:</strong> {draft.question}</p>
						<p><strong>{t('도우미', 'Assistant')}:</strong> {draft.answer}</p>
						<details>
							<summary className="muted">{t('원문 조각', 'Source chunk')}</summary>
							<p className="lm-recipe__chunk">{draft.chunk}</p>
						</details>
						<div className="lm-chat__actions">
							<Button size="sm" variant="primary" disabled={draft.state === 'ok'} onClick={() => mark('ok')}>{t('승인', 'Approve')}</Button>
							<Button size="sm" onClick={() => setEditing(true)}>{t('고치기', 'Edit')}</Button>
							<Button size="sm" disabled={draft.state === 'dropped'} onClick={() => mark('dropped')}>{t('버리기', 'Drop')}</Button>
							{draft.state !== 'draft' && <Button size="sm" onClick={() => mark('draft')}>{t('되돌리기', 'Undo')}</Button>}
						</div>
					</>
				)}
		</li>
	);
}

const SHARES: readonly [number, string][] = [[0.1, '10%'], [0.05, '5%'], [0, t('안 뗌', 'None')]];

/** 승인한 초안으로 학습 데이터를 만들어요. 만들면 3 · 4 · 5단계 초안의 학습 대화로 골라요. */
interface SaveProps
{
	recipe: RecipeRow;
	approved: number;
	onSaved: () => void;
}

function SaveRow({ recipe, approved, onSaved }: SaveProps): ReactElement
{
	const { change } = useRecipe();
	// 서버 이름 규칙(글자 · 숫자 · . _ -)에 맞게 한글은 남기고 띄어쓰기 등은 - 로 바꿔요
	const slug = recipe.name.replace(/[^\p{L}\p{N}_.-]+/gu, '-').replace(/^-+|-+$/g, '');
	const [name, setName] = useState(slug || `recipe-${recipe.id}`);
	const [share, setShare] = useState(0.1);
	const [note, setNote] = useState<[string, 'info' | 'error'] | null>(null);
	const save = async (): Promise<void> =>
	{
		try
		{
			const done = await saveRecipe(recipe.id, name, share);
			change({ train: done.train, eval: done.eval ?? '', count: done.train_count, tokens: null });
			onSaved();
			setNote([t(`만들었어요: 학습 ${done.train_count}개 · 평가 ${done.eval_count ?? 0}개 → ${done.train}. 3 · 4단계에서 골라져 있어요.`, `Made ${done.train_count} train · ${done.eval_count ?? 0} eval → ${done.train}. Picked for steps 3 · 4.`), 'info']);
		}
		catch (reason)
		{
			setNote([errorText(reason), 'error']);
		}
	};
	return (
		<div className="lm-chat__form">
			{note && <Alert tone={note[1]}>{note[0]}</Alert>}
			<div className="lm-steps__row">
				<Field label={t('만들 이름 (lm/sft/<이름>/)', 'Name (lm/sft/<name>/)')}>
					<input className="mono" value={name} onChange={(event) => setName(event.target.value.trim())} />
				</Field>
				<ChipGroup label={t('평가용으로 떼어 두기', 'Hold out for eval')} showLabel>
					{SHARES.map(([value, text]) => (
						<ToggleChip
							key={value}
							pressed={share === value}
							onClick={() => setShare(value)}
						>
							{text}
						</ToggleChip>
					))}
				</ChipGroup>
				<Button variant="primary" disabled={approved === 0 || !name} onClick={() => void save()}>
					{t(`승인한 ${approved}개로 데이터셋 저장`, `Save ${approved} approved as a dataset`)}
				</Button>
			</div>
		</div>
	);
}

/** 많으면 한 번에 이만큼씩 보여요. */
const PAGE = 50;

/** 고른 레시피의 초안 검수예요. */
function ReviewCard(
	{ recipe, onChanged }: { recipe: RecipeRow; onChanged: () => void },
): ReactElement
{
	const load = useCallback(() => fetchDrafts(recipe.id), [recipe.id]);
	const drafts = useFetched(load);
	const [rows, setRows] = useState<Draft[] | null>(null);
	const [filter, setFilter] = useState<DraftFilter>('todo');
	const [shown, setShown] = useState(PAGE);
	const all = rows ?? drafts.data ?? [];
	const tally = counts(all);
	const update = (next: Draft): void =>
	{
		setRows(all.map((draft) => (draft.id === next.id ? next : draft)));
		onChanged();
	};
	const visible = all.filter((draft) => matches(draft, filter));
	return (
		<Card title={t(`결과 미리보기 · 검수 — ${recipe.name}`, `Preview · review — ${recipe.name}`)}>
			<div className="lm-chat__form">
				{drafts.error && <Alert>{drafts.error}</Alert>}
				<ChipGroup label={t('보기', 'Show')}>
					{FILTERS.map(([id, text]) => <ToggleChip key={id} pressed={filter === id} onClick={() => setFilter(id)}>{`${text} ${tally[id]}`}</ToggleChip>)}
				</ChipGroup>
				<ul className="lm-recipe__drafts">
					{visible.slice(0, shown).map((draft) => (
						<DraftItem key={draft.id} draft={draft} onChange={update} />
					))}
				</ul>
				{visible.length > shown && <Button size="sm" onClick={() => setShown(shown + PAGE)}>{t(`더 보기 (${visible.length - shown}개 남음)`, `Show more (${visible.length - shown} left)`)}</Button>}
				<SaveRow recipe={recipe} approved={tally.ok} onSaved={onChanged} />
			</div>
		</Card>
	);
}

/** 레시피 목록이에요. 도는 레시피가 있으면 끝날 때까지 다시 읽어요. */
function RecipesCard(
	{ picked, onPick, rows, reload }: ListProps & { reload: () => void },
): ReactElement
{
	const running = rows.find((row) => row.status === 'queued' || row.status === 'running');
	// 도는 동안은 작업을 다시 읽어 진행을 보이고, 끝나면 목록(초안 수)을 다시 읽어요
	const live = useJobWatch(running?.job ?? null, reload);
	const shown = rows.map((row) => (live && row.id === running?.id
		? { ...row, status: live.status, progress: live.progress }
		: row));
	if (rows.length === 0)
	{
		return <Card title={t('레시피', 'Recipes')}><p className="muted">{t('아직 실행한 레시피가 없어요.', 'No recipes run yet.')}</p></Card>;
	}
	return (
		<Card title={t('레시피', 'Recipes')}>
			{running && <p className="muted">{t('초안을 쓰는 중이에요. 끝나면 검수할 수 있어요.', 'Writing drafts. Review when it finishes.')}</p>}
			{rows.find((row) => row.error) && <Alert>{rows.find((row) => row.error)?.error}</Alert>}
			<RecipeTable rows={shown} picked={picked} onPick={onPick} />
		</Card>
	);
}

/** 2단계 데이터 레시피예요: 문서 → 로컬 모델 초안 → 사람 검수 → 학습 데이터. */
/** 대화 데이터(SFT) 레시피예요: 문서 → 로컬 모델 초안 → 검수 → 저장. */
function SftRecipe(): ReactElement
{
	const recipes = useFetched(fetchRecipes);
	const [picked, setPicked] = useState<number | null>(null);
	const rows = recipes.data ?? [];
	const chosen = rows.find((row) => row.id === picked);
	return (
		<>
			<RunCard onStarted={(id) =>
			{
				setPicked(id);
				recipes.reload();
			}}
			/>
			{recipes.error && <Alert>{recipes.error}</Alert>}
			<RecipesCard rows={rows} picked={picked} onPick={setPicked} reload={recipes.reload} />
			{chosen && chosen.drafts > 0 && <ReviewCard key={`${chosen.id}-${chosen.drafts}`} recipe={chosen} onChanged={recipes.reload} />}
		</>
	);
}

export function LmRecipePage(): ReactElement
{
	const [kind, setKind] = useState<Kind>('sft');
	return (
		<div className="lm-steps">
			<PageHeader step={2} title={t('데이터 레시피', 'Data recipe')}>
				{t(
					'가진 문서로 학습 데이터를 만들어요. 이 PC 의 오픈 모델이 질문 · 답 초안을 쓰고, 사람이 검수한 것만 데이터셋으로 넘어가요.',
					'Turn your documents into training data. An open model on this PC drafts questions and answers; only what a person approves becomes the dataset.',
				)}
			</PageHeader>
			<KindCards kind={kind} onPick={setKind} />
			{{ sft: <SftRecipe />, pt: <CorpusRecipe />, dpo: <PairRecipe /> }[kind]}
			<TokenizerCard />
			<TechNoteGrid>
				<TechNote title={t('왜 사람이 검수해야 해요?', 'Why must a person review?')}>
					<p>
						{t(
							'모델이 쓴 초안에는 틀린 답이나 문서에 없는 내용이 섞일 수 있어요. 그대로 학습하면 그 실수까지 배워요. STT 의 전사 검수처럼, 승인한 것만 데이터셋으로 넘어가요. 답을 쓸 때 토큰 확률이 낮았거나 "글에 없어요" 라고 한 초안은 "확인 필요" 로 보여요.',
							'Drafts can hold wrong answers or things the document never said; training on them teaches the mistakes. Like STT transcript review, only approved drafts become data. Drafts written with low token probability, or that say "Not in the text", show as "Check".',
						)}
					</p>
				</TechNote>
				<TechNote title={t('왜 로컬 오픈 모델만 써요?', 'Why only local open models?')}>
					<p>
						{t(
							'상용 LLM 서비스는 약관에서 출력을 모델 학습에 쓰지 못하게 하기도 해요. 그래서 초안은 이 PC 의 오픈 모델(Qwen3 등)로만 쓰고, 도우미(상용 LLM)는 설명 · 계획에만 써요.',
							'Commercial LLM terms often forbid training models on their output. So drafts come only from open models on this PC (Qwen3 etc.); the assistant (commercial LLM) only explains and plans.',
						)}
					</p>
				</TechNote>
			</TechNoteGrid>
			<StepNav next={['#/lm/model', t('3 모델', '3 Model')]} />
		</div>
	);
}
