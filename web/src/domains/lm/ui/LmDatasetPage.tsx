import './LmSteps.css';

import { type ReactElement, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import {
	Alert,
	Button,
	Card,
	ChipGroup,
	CodeBlock,
	Field,
	PageHeader,
	TechNote,
	TechNoteGrid,
	ToggleChip,
} from '@/shared/ui';

import {
	checkData,
	type Columns,
	type DataCheck,
	type DataFormat,
	fetchDataFiles,
	prepareData,
	uploadChatFile,
} from '../api/storeApi';
import { GrpoProblemsCard } from './GrpoProblemsCard';
import { HubRow } from './HubRow';
import { PairsCard } from './PairsCard';
import { useFetched } from '../hooks/useFetched';
import { useRecipe } from '../hooks/useRecipe';
import { histogram, type Recipe, selfPairs, solvesProblems } from '../model/recipe';
import { DataPick, PathPick, RecipeSummary, StepNav } from './RecipeParts';

const FORMAT_LABEL: Readonly<Record<DataFormat, string>> = {
	chatml: 'ChatML (messages)',
	alpaca: 'Alpaca',
	sharegpt: 'ShareGPT',
	columns: t('열 고르기', 'Pick columns'),
};
const FORMATS = Object.keys(FORMAT_LABEL) as DataFormat[];
const SHARES: readonly [number, string][] = [[0.1, '10%'], [0.05, '5%'], [0, t('안 뗌', 'None')]];

interface StepProps
{
	recipe: Recipe;
	change: (values: Partial<Recipe>) => void;
}

/** 토큰 길이 막대 그래프예요. 컨텍스트를 넘는 칸은 경고 색이에요 (학습 때 뒤가 잘려요). */
function LengthBars({ lengths, context }: { lengths: number[]; context: number }): ReactElement
{
	const bins = histogram(lengths, context);
	const top = Math.max(1, ...bins.map((bin) => bin.count));
	return (
		<figure className="lm-steps__bars" aria-label={t('토큰 길이 분포', 'Token length distribution')}>
			{bins.map((bin) => (
				<div key={bin.from} className="lm-steps__bar" title={`${bin.from}–${bin.to}: ${bin.count}`}>
					<span className="lm-steps__bar-count">{bin.count || ''}</span>
					<span
						className={`lm-steps__bar-fill${bin.over ? ' lm-steps__bar-fill--over' : ''}`}
						style={{ height: `${(bin.count / top) * 100}%` }}
					/>
					<span className="lm-steps__bar-label mono">{bin.from}</span>
				</div>
			))}
		</figure>
	);
}

const ROLES: readonly [keyof Columns, string][] = [
	['question', t('질문 열', 'Question column')],
	['answer', t('답 열', 'Answer column')],
	['system', t('시스템 열 (선택)', 'System column (optional)')],
	['image', t('이미지 열 (선택 · VLM)', 'Image column (optional · VLM)')],
];

interface PickProps
{
	keys: string[];
	columns: Columns;
	onPick: (columns: Columns) => void;
}

/** 열 이름이 다른 파일의 질문 · 답 · 시스템 열을 골라요. */
function ColumnPick({ keys, columns, onPick }: PickProps): ReactElement
{
	return (
		<div className="lm-steps__row">
			{ROLES.map(([role, label]) => (
				<Field key={role} label={label}>
					<select
						className="mono"
						value={columns[role] ?? ''}
						onChange={(event) => onPick({ ...columns, [role]: event.target.value })}
					>
						<option value="">{role === 'system' || role === 'image' ? t('안 씀', 'None') : t('고르기', 'Pick one')}</option>
						{keys.map((key) => <option key={key} value={key}>{key}</option>)}
					</select>
				</Field>
			))}
		</div>
	);
}

interface ResultProps
{
	result: DataCheck;
	context: number;
	columns: Columns;
	onColumns: (columns: Columns) => void;
	onFormat: (format: DataFormat) => void;
}

/** 열 고르기 줄이에요: 모르는 형식이거나 열 고르기를 고르면 보여요. */
function ColumnRow({ result, columns, onColumns, onFormat }: Omit<ResultProps, 'context'>): ReactElement
{
	const ready = Boolean(columns.question && columns.answer);
	return (
		<>
			{!result.format && <Alert tone="info">{t('형식을 모르겠어요. 질문 · 답이 든 열을 골라요.', 'Unknown format. Pick the question and answer columns.')}</Alert>}
			<ColumnPick keys={result.keys} columns={columns} onPick={onColumns} />
			<div className="lm-chat__actions">
				<Button disabled={!ready} onClick={() => onFormat('columns')}>{t('이 열로 살펴보기', 'Check with these columns')}</Button>
			</div>
		</>
	);
}

/** 살펴본 결과예요: 형식 · 개수 · 잘리는 대화 · 길이 그래프 · 모델이 보는 글. */
function CheckResult(props: ResultProps): ReactElement
{
	const { result, context, onFormat } = props;
	const measured = result.lengths.length;
	const part = measured < result.count ? t(` (앞 ${measured}개 기준)`, ` (first ${measured})`) : '';
	const picking = !result.format || result.format === 'columns';
	return (
		<>
			<ChipGroup label={t('형식', 'Format')} showLabel>
				{FORMATS.map((format) => (
					<ToggleChip
						key={format}
						pressed={result.format === format}
						onClick={() => onFormat(format)}
					>
						{FORMAT_LABEL[format]}{result.detected === format ? ` · ${t('알아봄', 'detected')}` : ''}
					</ToggleChip>
				))}
			</ChipGroup>
			{picking && <ColumnRow {...props} />}
			{result.format && <CheckCounts result={result} context={context} part={part} />}
		</>
	);
}

/** 대화 수 · 길이 그래프 · 모델이 보는 글이에요. */
interface CountsProps
{
	result: DataCheck;
	context: number;
	part: string;
}

function CheckCounts({ result, context, part }: CountsProps): ReactElement
{
	return (
		<>
			<p>
				{t(
					`대화 ${result.count.toLocaleString()}개 · 답이 없어 뺀 줄 ${result.skipped}개 · 컨텍스트 ${context} 를 넘어 뒤가 잘리는 대화 ${result.truncated}개${part}`,
					`${result.count.toLocaleString()} chats · ${result.skipped} rows skipped (no answer) · ${result.truncated} chats longer than context ${context} get cut${part}`,
				)}
			</p>
			{result.images !== undefined && <ImageCounts result={result} />}
			<LengthBars lengths={result.lengths} context={context} />
			<Field label={t('모델이 실제로 보는 첫 대화 (대화 틀을 입힌 글)', 'What the model actually sees (first chat with the chat template)')}>
				<CodeBlock>{result.template}</CodeBlock>
			</Field>
		</>
	);
}

/** 이미지 대화: 이미지 수 · 없는 파일 · 이미지 하나의 토큰 수 · 첫 이미지예요. */
function ImageCounts({ result }: { result: DataCheck }): ReactElement
{
	const tokens = (result.image_tokens ?? []).filter((count) => count > 0);
	const most = tokens.length > 0 ? Math.max(...tokens) : null;
	const size = most === null
		? t('이 베이스는 이미지를 못 봐서 이미지 토큰은 세지 않았어요', 'This base cannot see images, so image tokens were not counted')
		: t(`이미지 하나 최대 ${most} 토큰 (길이에 더했어요)`, `Up to ${most} tokens per image (added to the lengths)`);
	return (
		<>
			<p>
				{t(`이미지 대화 ${result.images}개 · 파일이 없는 이미지 ${result.missing ?? 0}개 · `, `${result.images} image chats · ${result.missing ?? 0} image files missing · `)}
				{size}
			</p>
			{result.preview && <img className="lm-steps__preview" src={result.preview} alt={t('첫 대화의 이미지', 'Image of the first chat')} />}
		</>
	);
}

interface MakeProps
{
	result: DataCheck;
	busy: boolean;
	onMake: (name: string, share: number) => void;
	initialName: string;
}

/** 이름 · 평가용 비율을 정하고 학습 데이터를 만들어요. */
function MakeRow({ result, busy, onMake, initialName }: MakeProps): ReactElement
{
	const [name, setName] = useState(initialName);
	const [share, setShare] = useState(0.1);
	return (
		<div className="lm-steps__row">
			<Field label={t('만들 이름 (lm/sft/<이름>/)', 'Name (lm/sft/<name>/)')} hint={t('같은 이름은 덮어쓰지 않아요', 'Never overwrites an existing name')}>
				<input className="mono" value={name} onChange={(event) => setName(event.target.value.trim())} />
			</Field>
			<ChipGroup label={t('평가용으로 떼어 두기', 'Hold out for eval')} showLabel>
				{SHARES.map(([value, label]) => (
					<ToggleChip
						key={value}
						pressed={share === value}
						onClick={() => setShare(value)}
					>
						{label}
					</ToggleChip>
				))}
			</ChipGroup>
			<Button variant="primary" disabled={busy || !name || !result.format || result.count === 0} onClick={() => onMake(name, share)}>
				{t('학습 데이터 만들기', 'Make training data')}
			</Button>
		</div>
	);
}

/** 버튼 일을 하나씩 해요: 도는 동안 busy, 실패하면 error. */
interface Work
{
	busy: boolean;
	error: string;
	run: (work: () => Promise<void>) => Promise<void>;
}

function useWork(): Work
{
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState('');
	const run = async (work: () => Promise<void>): Promise<void> =>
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
	return { busy, error, run };
}

/** 파일 이름에서 만들 이름을 짐작해요 (lm/sft/uploads/상담.jsonl → 상담). */
function nameOf(path: string): string
{
	return (path.split('/').pop() ?? '').replace(/\.(jsonl?|csv)$/, '');
}

interface CheckRowProps
{
	recipe: Recipe;
	busy: boolean;
	disabled: boolean;
	onCheck: () => void;
}

/** 살펴보기 단추예요. 어떤 토크나이저 · 컨텍스트로 재는지 옆에 보여요. */
function CheckRow({ recipe, busy, disabled, onCheck }: CheckRowProps): ReactElement
{
	return (
		<div className="lm-chat__actions">
			<Button disabled={busy || disabled} onClick={onCheck}>
				{busy ? t('살펴보는 중… (처음엔 토크나이저를 받아요)', 'Checking… (first time downloads the tokenizer)') : t('살펴보기', 'Check')}
			</Button>
			<span className="muted">
				{t(`토크나이저 · 대화 틀: ${recipe.base} · 컨텍스트 ${recipe.context}`, `Tokenizer · template: ${recipe.base} · context ${recipe.context}`)}
			</span>
		</div>
	);
}

/** 원본 파일을 고르거나 올리고, 살펴본 뒤 학습 데이터로 만들어요. */
function PrepareCard({ recipe, change }: StepProps): ReactElement
{
	const files = useFetched(fetchDataFiles);
	const work = useWork();
	const [path, setPath] = useState('');
	const [result, setResult] = useState<DataCheck | null>(null);
	const [columns, setColumns] = useState<Columns>({ question: '', answer: '' });
	const [made, setMade] = useState('');
	const chosen = path || (files.data?.[0] ?? '');
	const choose = (next: string): void =>
	{
		setPath(next);
		setResult(null);
		setColumns({ question: '', answer: '' });
	};
	const look = (format: DataFormat | null): Promise<void> => work.run(async () =>
	{
		const checked = await checkData(chosen, recipe.base, recipe.context, format, format === 'columns' ? columns : null);
		setResult(checked);
		const { lengths } = checked;
		if (lengths.length)
		{
			// 평균 길이는 5단계의 예상 시간 · packing 스텝 계산에 써요
			const total = lengths.reduce((sum, length) => sum + length, 0);
			change({ tokens: Math.round(total / lengths.length) });
		}
	});
	const upload = (file: File): Promise<void> => work.run(async () =>
	{
		choose((await uploadChatFile(file)).path);
		files.reload();
	});
	const make = (format: DataFormat, name: string, share: number): Promise<void> =>
		work.run(async () =>
		{
			const done = await prepareData(chosen, format, name, share, format === 'columns' ? columns : null);
			change({ train: done.train, eval: done.eval ?? '', count: done.train_count });
			const held = done.eval_count ?? 0;
			setMade(t(
				`만들었어요: 학습 ${done.train_count}개 · 평가 ${held}개 → ${done.train} (위에서 골랐어요)`,
				`Made ${done.train_count} train · ${held} eval → ${done.train} (picked above)`,
			));
		});
	const pickFile = (list: FileList | null): void =>
	{
		const file = list?.[0];
		if (file)
		{
			void upload(file);
		}
	};
	const shown = work.error || files.error;
	return (
		<Card title={t('원본 대화 파일 → 학습 데이터', 'Raw chat file → training data')}>
			<div className="lm-chat__form">
				{shown && <Alert>{shown}</Alert>}
				<div className="lm-steps__row">
					<Field label={t('원본 파일 (데이터 폴더 lm/sft/ 아래)', 'Raw file (under lm/sft/ in the data folder)')}>
						<PathPick value={chosen} paths={files.data ?? []} onPick={choose} />
					</Field>
					<Field label={t('올리기 (.jsonl · .json · .csv)', 'Upload (.jsonl · .json · .csv)')}>
						<input
							type="file"
							accept=".jsonl,.json,.csv"
							disabled={work.busy}
							onChange={(event) => pickFile(event.target.files)}
						/>
					</Field>
				</div>
				<HubRow
					onFetched={(fetched) =>
					{
						files.reload();
						choose(fetched);
					}}
				/>
				<CheckRow
					recipe={recipe}
					busy={work.busy}
					disabled={!chosen}
					onCheck={() => void look(null)}
				/>
				{result && (
					<>
						<CheckResult
							result={result}
							context={recipe.context}
							columns={columns}
							onColumns={setColumns}
							onFormat={(format) => void look(format)}
						/>
						<MakeRow
							key={chosen}
							result={result}
							busy={work.busy}
							initialName={nameOf(chosen)}
							onMake={(name, share) =>
								result.format && void make(result.format, name, share)}
						/>
					</>
				)}
				{made && <Alert tone="info">{made}</Alert>}
			</div>
		</Card>
	);
}

/** 이미 만든 학습 데이터 고르기예요 (SFT 대화 · 처음부터 학습 토큰 데이터셋). */
function cardTitle(recipe: Recipe): string
{
	if (recipe.method === 'scratch')
	{
		return t('토큰 데이터셋', 'Token dataset');
	}
	const titles = {
		sft: t('학습에 쓸 대화', 'Chats to train on'),
		dpo: t('학습에 쓸 선호 쌍', 'Preference pairs to train on'),
		grpo: t('학습에 쓸 문제', 'Problems to train on'),
		rest: t('학습에 쓸 문제', 'Problems to train on'),
		spin: t('학습에 쓸 대화', 'Chats to train on'),
		self_reward: t('학습에 쓸 대화 (질문만 써요)', 'Chats to train on (questions only)'),
	};
	return titles[recipe.objective];
}

/** 평가 파일 안내예요. GRPO 는 손실 대신 체크포인트마다 평가 문제를 풀어 봐요. */
function evalNote(recipe: Recipe): string
{
	if (!recipe.eval)
	{
		return t('평가 파일 없음 — 옆에 eval.jsonl 이 있으면 자동으로 골라요', 'No eval file — an eval.jsonl next to it is picked automatically');
	}
	return solvesProblems(recipe.objective)
		? t(`평가 문제: ${recipe.eval} (학습에 섞지 않고 체크포인트마다 풀어 봐요)`, `Eval problems: ${recipe.eval} (never trained on; solved at each checkpoint)`)
		: t(`평가 대화: ${recipe.eval} (학습에 섞지 않고 손실만 재요)`, `Eval chats: ${recipe.eval} (never trained on; loss only)`);
}

function PickCard({ recipe, change, version }: StepProps & { version: number }): ReactElement
{
	const scratch = recipe.method === 'scratch';
	return (
		<Card title={cardTitle(recipe)}>
			<div className="lm-chat__form">
				{/* 예시 문제를 만들면 key 가 바뀌어 고를 파일 목록을 다시 읽어요 */}
				<DataPick key={version} recipe={recipe} change={change} />
				{!scratch && recipe.train && <p className="muted">{evalNote(recipe)}</p>}
			</div>
		</Card>
	);
}

/** 4단계 데이터셋이에요: 대화 파일을 살펴보고 학습 모양으로 바꾸고, 평가용을 떼어 둬요. */
export function LmDatasetPage(): ReactElement
{
	const { recipe, change } = useRecipe();
	const [version, setVersion] = useState(0);
	return (
		<div className="lm-steps">
			<PageHeader step={4} title={t('데이터셋', 'Dataset')}>
				{t(
					'학습할 대화를 골라요. 새 파일은 형식을 알아보고, 모델이 실제로 보는 글과 토큰 길이를 확인한 뒤 학습 데이터로 만들어요.',
					'Pick the chats to train on. For a new file, detect its format, check what the model sees and the token lengths, then make training data.',
				)}
			</PageHeader>
			<RecipeSummary recipe={recipe} />
			<PickCard recipe={recipe} change={change} version={version} />
			{solvesProblems(recipe.objective) && (
				<GrpoProblemsCard
					recipe={recipe}
					change={change}
					onMade={() => setVersion((now) => now + 1)}
				/>
			)}
			{recipe.method !== 'scratch' && (recipe.objective === 'sft' || selfPairs(recipe.objective)) && <PrepareCard recipe={recipe} change={change} />}
			{recipe.objective === 'dpo' && (
				<PairsCard
					onUploaded={(train, count) =>
					{
						change({ train, eval: '', count });
						setVersion((now) => now + 1);
					}}
				/>
			)}
			<TechNoteGrid>
				<TechNote title={t('왜 평가용을 떼어 둬요?', 'Why hold out eval data?')}>
					<p>
						{t(
							'학습한 대화로 채점하면 외운 것도 잘한 것처럼 보여요. 떼어 둔 대화는 학습에 섞지 않고, 체크포인트마다 손실만 재서 외우기(과적합)를 알아봐요.',
							'Scoring on trained chats rewards memorizing. Held-out chats are never trained on; their loss at each checkpoint reveals overfitting.',
						)}
					</p>
				</TechNote>
				<TechNote title={t('대화 틀(chat template)은 뭐예요?', 'What is a chat template?')}>
					<p>
						{t(
							'모델마다 누가 말하는지 표시하는 글자가 달라요 (Qwen 은 <|im_start|>user). 학습할 때와 쓸 때 같은 틀을 써야 해서, 베이스 모델의 틀을 그대로 입혀요.',
							'Each model marks speakers differently (Qwen uses <|im_start|>user). Training and use must share it, so the base model\'s own template is applied.',
						)}
					</p>
				</TechNote>
			</TechNoteGrid>
			<StepNav prev={['#/lm/model', t('3 모델', '3 Model')]} next={['#/lm/params', t('5 파라미터', '5 Parameters')]} />
		</div>
	);
}
