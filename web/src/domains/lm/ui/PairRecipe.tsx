import { type ReactElement, useCallback, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Button, Card, DataTable, Field, JobStatusBadge } from '@/shared/ui';

import { exportVotes, fetchChatModels } from '../api/chatApi';
import { fetchLmSources } from '../api/lmApi';
import {
	fetchPairDrafts,
	fetchPairJobs,
	makePairs,
	type PairDraft,
	type PairJob,
	type PairsInput,
	pickPair,
} from '../api/recipeApi';
import { useFetched, usePoll } from '../hooks/useFetched';
import { shuffled, SLOTS, tallyName, type Verdict } from '../model/arena';
import type { ChatModel } from '../model/chat';
import { CATALOG } from '../model/recipe';
import { NumberField } from './NumberField';
import { type FlowNode, PathPick, RecipeFlow } from './RecipeParts';

/** 선호 쌍 레시피 흐름이에요 (이름, 설명, 사람이 하는 단계인지). */
const NODES: readonly FlowNode[] = [
	[t('질문 고르기', 'Pick questions'), t('대화 파일의 첫 질문', 'First question of each chat'), false],
	[t('답 두 개', 'Two answers'), t('로컬 모델 A · B', 'Local models A · B'), false],
	[t('블라인드로 고르기', 'Pick blind'), t('이름을 가리고', 'Names hidden'), true],
	[t('선호 쌍 내보내기', 'Export pairs'), 'chosen · rejected jsonl', false],
];

const START: PairsInput = { source: '', models: ['Qwen/Qwen3-1.7B', 'Qwen/Qwen3-0.6B'], limit: 50, tokens: 256 };

/** 답할 수 있는 모델이에요: 약관 승인이 필요 없는 공개 모델 + 내가 학습한 대화 모델 (이미지 모델 빼고). */
function writers(models: readonly ChatModel[]): string[]
{
	const mine = models.filter((model) => model.kind !== 'pretrain' && !model.vision).map((model) => model.id);
	const open = CATALOG.filter((model) => !model.gated).map((model) => model.id);
	return [...new Set([...mine, ...open])];
}

interface SetupProps
{
	chats: readonly string[];
	models: readonly ChatModel[];
	onMade: () => void;
}

/** 대화 파일 · 모델 둘 · 질문 수를 정해 후보 만들기를 줄 세워요. */
function SetupCard({ chats, models, onMade }: SetupProps): ReactElement
{
	const [input, setInput] = useState(START);
	const [error, setError] = useState('');
	const options = writers(models);
	const setModel = (slot: number, model: string): void =>
	{
		const [a, b] = input.models;
		setInput({ ...input, models: slot === 0 ? [model, b] : [a, model] });
	};
	const start = (): void =>
	{
		makePairs(input)
			.then(onMade)
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	return (
		<Card title={t('질문 · 답할 모델', 'Questions · answering models')}>
			<Field label={t('대화 파일 (lm/sft/)', 'Chat file (lm/sft/)')} hint={t('대화마다 첫 질문까지를 써요 (같은 질문은 하나만)', 'Uses each chat up to its first question (no repeats)')}>
				<PathPick value={input.source} paths={chats} none={t('고르세요', 'Pick one')} onPick={(source) => setInput({ ...input, source })} />
			</Field>
			{input.models.map((model, slot) => (
				<Field key={SLOTS[slot]} label={t(`답할 모델 ${SLOTS[slot]}`, `Answering model ${SLOTS[slot]}`)}>
					<select
						className="mono"
						value={model}
						onChange={(event) => setModel(slot, event.target.value)}
					>
						{options.map((id) => (
							<option key={id} value={id}>{tallyName(models, id)}</option>
						))}
					</select>
				</Field>
			))}
			<NumberField label={t('질문 수', 'Questions')} value={input.limit} min={1} max={500} step={10} onChange={(limit) => setInput({ ...input, limit })} />
			<NumberField label={t('답마다 최대 토큰', 'Max tokens per answer')} value={input.tokens} min={16} max={1024} step={16} onChange={(tokens) => setInput({ ...input, tokens })} />
			{error && <Alert>{error}</Alert>}
			<Button variant="primary" disabled={!input.source || input.models[0] === input.models[1]} onClick={start}>
				{t('후보 만들기 (GPU 작업)', 'Write candidates (GPU job)')}
			</Button>
		</Card>
	);
}

/** 작업 진행 · 후보 수 · 고른 수 글이에요. */
function progressText(job: PairJob): string
{
	if (job.status === 'failed')
	{
		return job.error ?? '';
	}
	if (job.status === 'done')
	{
		return t(`후보 ${job.drafts}개 · 고름 ${job.voted}개`, `${job.drafts} candidates · ${job.voted} picked`);
	}
	const { step = 0, of = 0 } = job.progress ?? {};
	return of ? `${step} / ${of}` : '';
}

interface JobsProps
{
	jobs: readonly PairJob[];
	open: number | null;
	onOpen: (job: number) => void;
}

function JobsTable({ jobs, open, onOpen }: JobsProps): ReactElement
{
	return (
		<DataTable label={t('선호 쌍 레시피 작업', 'Preference pair jobs')}>
			<thead>
				<tr>
					<th>#</th>
					<th>{t('상태', 'Status')}</th>
					<th>{t('대화 파일', 'Chat file')}</th>
					<th>{t('모델', 'Models')}</th>
					<th>{t('진행', 'Progress')}</th>
					<th />
				</tr>
			</thead>
			<tbody>
				{jobs.map((job) => (
					<tr key={job.id}>
						<td className="mono">{job.id}</td>
						<td><JobStatusBadge status={job.status} /></td>
						<td className="mono">{job.input.source}</td>
						<td className="mono">{job.input.models.join(' · ')}</td>
						<td>{progressText(job)}</td>
						<td>
							{job.drafts > job.voted && job.id !== open && (
								<Button size="sm" onClick={() => onOpen(job.id)}>{t('고르기', 'Pick')}</Button>
							)}
						</td>
					</tr>
				))}
			</tbody>
		</DataTable>
	);
}

interface CandidateProps
{
	draft: PairDraft;
	onPick: (verdict: Verdict) => void;
}

/** 후보 하나: 질문과 순서를 섞은 답 둘이에요. 모델 이름은 가려요. 후보마다 key 로 새로 그려 순서도 새로 섞어요. */
function Candidate({ draft, onPick }: CandidateProps): ReactElement
{
	const [order] = useState(() => shuffled([0, 1]));
	const system = draft.messages.find((message) => message.role === 'system');
	const question = draft.messages.at(-1)?.content ?? '';
	return (
		<>
			{system && <p className="muted">{t('시스템', 'System')}: {system.content}</p>}
			<p className="lm-pairs__question">{question}</p>
			<div className="lm-arena__slots">
				{order.map((answer, slot) => (
					<Card key={answer} title={SLOTS[slot]}>
						<p className="lm-pairs__answer">{draft.answers[answer]?.text}</p>
						<Button onClick={() => onPick(answer)}>{t(`${SLOTS[slot]} 가 나아요`, `${SLOTS[slot]} is better`)}</Button>
					</Card>
				))}
			</div>
			<div className="lm-chat__actions">
				<Button onClick={() => onPick('tie')}>{t('비슷해요', 'About the same')}</Button>
				<Button onClick={() => onPick('bad')}>{t('다 별로예요', 'All are bad')}</Button>
				<span className="muted">{t('(선호 쌍이 안 되고 기록만 남아요)', '(recorded, but no preference pair)')}</span>
			</div>
		</>
	);
}

/** 다 고른 뒤: 블라인드 투표와 같이 DPO 선호 쌍 jsonl 로 내보내요. */
function ExportPairs(): ReactElement
{
	const [note, setNote] = useState('');
	const save = (): void =>
	{
		exportVotes()
			.then((made) => setNote(t(`${made.count}쌍 → ${made.paths.join(', ')}`, `${made.count} pairs → ${made.paths.join(', ')}`)))
			.catch((reason: unknown) => setNote(errorText(reason)));
	};
	return (
		<div className="lm-chat__actions">
			<Button variant="primary" onClick={save}>{t('DPO 선호 쌍으로 내보내기', 'Export as DPO pairs')}</Button>
			{note && <span className="mono">{note}</span>}
		</div>
	);
}

/** 작업 하나의 남은 후보를 하나씩 골라요. */
function Picker({ job, onPicked }: { job: number; onPicked: () => void }): ReactElement
{
	const load = useCallback(() => fetchPairDrafts(job), [job]);
	const drafts = useFetched(load);
	const [done, setDone] = useState<readonly number[]>([]);
	const [error, setError] = useState('');
	const left = (drafts.data ?? []).filter((draft) => !done.includes(draft.id));
	const current = left[0];
	const pick = (verdict: Verdict): void =>
	{
		if (!current)
		{
			return;
		}
		pickPair(current.id, verdict)
			.then(() =>
			{
				setDone([...done, current.id]);
				onPicked();
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	return (
		<Card title={t(`#${job} 고르기 · 남은 ${left.length}개`, `#${job} picking · ${left.length} left`)}>
			{(drafts.error || error) && <Alert>{drafts.error || error}</Alert>}
			{current
				? <Candidate key={current.id} draft={current} onPick={pick} />
				: drafts.data && <p className="muted">{t('다 골랐어요.', 'All picked.')}</p>}
			<ExportPairs />
		</Card>
	);
}

/** 2단계 선호 쌍(DPO) 레시피: 로컬 모델 둘의 답을 사람이 블라인드로 골라 chosen · rejected 를 만들어요. */
export function PairRecipe(): ReactElement
{
	const sources = useFetched(fetchLmSources);
	const models = useFetched(fetchChatModels);
	const error = sources.error || models.error;
	return (
		<>
			<RecipeFlow nodes={NODES} />
			{error && <Alert>{error}</Alert>}
			<Jobs chats={sources.data?.chats ?? []} models={models.data ?? []} />
		</>
	);
}

/** 설정 · 작업 표 · 고르기예요. 작업이 도는 동안 표를 3초마다 새로 읽어요. */
function Jobs({ chats, models }: Omit<SetupProps, 'onMade'>): ReactElement
{
	const jobs = useFetched(fetchPairJobs);
	const [open, setOpen] = useState<number | null>(null);
	const list = jobs.data ?? [];
	usePoll(list.some((job) => job.status === 'queued' || job.status === 'running'), jobs.reload);
	return (
		<>
			{jobs.error && <Alert>{jobs.error}</Alert>}
			<SetupCard chats={chats} models={models} onMade={jobs.reload} />
			{list.length > 0 && (
				<Card title={t('선호 쌍 작업', 'Preference pair jobs')}>
					<JobsTable jobs={list} open={open} onOpen={setOpen} />
				</Card>
			)}
			{open !== null && <Picker job={open} onPicked={jobs.reload} />}
		</>
	);
}
