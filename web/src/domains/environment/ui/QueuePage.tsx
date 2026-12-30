import './QueuePage.css';

import type { ReactElement } from 'react';

import { kindLabel } from '@/domains/assistant';
import { locale, t } from '@/shared/i18n';
import { formatDuration, formatEta } from '@/shared/lib/format';
import { Alert, Badge, Button, Card, DataTable, JobStatusBadge, PageHeader, TechNote, TechNoteGrid } from '@/shared/ui';

import { useQueue } from '../hooks/useQueue';
import { canMove, jobStudio, outOfMemory, type Queue, type QueueJob, queuePlaces, tookSeconds } from '../model/queue';

/** 작업 이름이에요: 종류 + 실험 번호 · 시드가 있으면 같이요. */
function jobName(job: QueueJob): string
{
	const { experiment, seed } = job.input;
	const parts = [kindLabel(job.kind)];
	if (typeof experiment === 'number')
	{
		parts.push(t(`실험 #${experiment}`, `experiment #${experiment}`));
	}
	if (typeof seed === 'number')
	{
		parts.push(t(`시드 ${seed}`, `seed ${seed}`));
	}
	return parts.join(' · ');
}

function StudioBadge({ kind }: { kind: string }): ReactElement
{
	const studio = jobStudio(kind);
	return <Badge tone={studio === 'LM' ? 'primary' : 'neutral'}>{studio}</Badge>;
}

/** 도는 작업 · 대기 작업의 상태 칸이에요 (진행률 · 대기 몇 번째). */
function StateCell({ job, place }: { job: QueueJob; place: number | undefined }): ReactElement
{
	if (job.status === 'queued')
	{
		return <Badge tone="neutral">{t(`대기 ${place ?? ''}`, `Queued ${place ?? ''}`)}</Badge>;
	}
	const progress = job.progress;
	if (!progress || !progress.of)
	{
		return <JobStatusBadge status={job.status} />;
	}
	const percent = Math.floor((progress.step / progress.of) * 100);
	return (
		<span className="queue-page__state">
			<Badge tone="primary">{t(`진행 ${percent}%`, `Running ${percent}%`)}</Badge>
			<span className="muted">{formatEta(progress.eta_s)}</span>
		</span>
	);
}

interface ActionsProps
{
	job: QueueJob;
	queued: QueueJob[];
	move: (jobId: number, up: boolean) => void;
	cancel: (jobId: number) => void;
}

/** ↑ ↓ (같은 자원 줄 안에서만) · 취소 · 중지 버튼이에요. */
function Actions({ job, queued, move, cancel }: ActionsProps): ReactElement
{
	const name = jobName(job);
	if (job.status === 'running')
	{
		return <Button size="sm" variant="danger" onClick={() => cancel(job.id)}>{t('중지', 'Stop')}</Button>;
	}
	const can = canMove(queued, job);
	return (
		<span className="queue-page__actions">
			<Button size="sm" disabled={!can.up} onClick={() => move(job.id, true)} aria-label={t(`${name} 앞으로`, `Move ${name} up`)}>↑</Button>
			<Button size="sm" disabled={!can.down} onClick={() => move(job.id, false)} aria-label={t(`${name} 뒤로`, `Move ${name} down`)}>↓</Button>
			<Button size="sm" variant="danger" onClick={() => cancel(job.id)}>{t('취소', 'Cancel')}</Button>
		</span>
	);
}

/** 자원마다 도는 수 · 대기 수예요. */
function WorkerCards({ queue }: { queue: Queue }): ReactElement
{
	const count = (jobs: QueueJob[], resource: string): number =>
		jobs.filter((job) => job.resource === resource).length;
	return (
		<div className="queue-page__workers">
			{(['gpu', 'cpu'] as const).map((resource) => (
				<Card key={resource} title={resource === 'gpu' ? t('GPU 워커', 'GPU worker') : t('CPU 워커', 'CPU worker')}>
					<p className="queue-page__count">
						<b className="mono">{count(queue.running, resource)}</b> {t('실행', 'running')}
						{' · '}
						<b className="mono">{count(queue.queued, resource)}</b> {t('대기', 'queued')}
					</p>
				</Card>
			))}
		</div>
	);
}

function NowTable({ queue, move, cancel }: { queue: Queue } & Omit<ActionsProps, 'job' | 'queued'>): ReactElement
{
	const places = queuePlaces(queue.queued);
	const actions = (job: QueueJob): ReactElement =>
		<Actions job={job} queued={queue.queued} move={move} cancel={cancel} />;
	const jobs = [...queue.running, ...queue.queued];
	return (
		<Card title={t('지금 큐', 'Now in the queue')}>
			{jobs.length === 0
				? <p className="muted">{t('도는 작업도 기다리는 작업도 없어요.', 'Nothing is running or waiting.')}</p>
				: (
					<DataTable label={t('지금 큐', 'Now in the queue')}>
						<thead>
							<tr>
								<th>{t('스튜디오', 'Studio')}</th>
								<th>{t('작업', 'Job')}</th>
								<th>{t('자원', 'Resource')}</th>
								<th>{t('상태', 'Status')}</th>
								<th>{t('누가', 'Who')}</th>
								<th><span className="sr-only">{t('순서 · 멈추기', 'Order · stop')}</span></th>
							</tr>
						</thead>
						<tbody>
							{jobs.map((job) => (
								<tr key={job.id}>
									<td><StudioBadge kind={job.kind} /></td>
									<td>{jobName(job)} <span className="mono muted">#{job.id}</span></td>
									<td className="mono">{job.resource.toUpperCase()}</td>
									<td><StateCell job={job} place={places.get(job.id)} /></td>
									<td className="mono">{job.created_by ?? '—'}</td>
									<td>{actions(job)}</td>
								</tr>
							))}
						</tbody>
					</DataTable>
				)}
		</Card>
	);
}

/** 끝난 작업의 결과 칸이에요. 메모리 부족은 따로 알려줘요. */
function ResultCell({ job }: { job: QueueJob }): ReactElement
{
	if (outOfMemory(job))
	{
		return <Badge tone="warning">{t('실패 · 메모리 부족', 'Failed · out of memory')}</Badge>;
	}
	return <JobStatusBadge status={job.status} />;
}

function FinishedTable({ jobs }: { jobs: QueueJob[] }): ReactElement
{
	const clock = (at: string | null): string => (at ? new Date(at).toLocaleTimeString(locale, { timeStyle: 'short' }) : '—');
	return (
		<Card title={t('최근 하루 동안 끝난 작업', 'Finished in the last day')}>
			{jobs.length === 0
				? <p className="muted">{t('아직 없어요.', 'None yet.')}</p>
				: (
					<DataTable label={t('끝난 작업', 'Finished jobs')}>
						<thead>
							<tr>
								<th>{t('스튜디오', 'Studio')}</th>
								<th>{t('작업', 'Job')}</th>
								<th>{t('자원', 'Resource')}</th>
								<th>{t('결과', 'Result')}</th>
								<th className="data-table__num">{t('시각', 'Time')}</th>
								<th className="data-table__num">{t('걸린 시간', 'Took')}</th>
							</tr>
						</thead>
						<tbody>
							{jobs.map((job) =>
							{
								const took = tookSeconds(job);
								return (
									<tr key={job.id}>
										<td><StudioBadge kind={job.kind} /></td>
										<td>{jobName(job)} <span className="mono muted">#{job.id}</span></td>
										<td className="mono">{job.resource.toUpperCase()}</td>
										<td><ResultCell job={job} /></td>
										<td className="data-table__num">{clock(job.finished)}</td>
										<td className="data-table__num">{took === null ? '—' : formatDuration(took)}</td>
									</tr>
								);
							})}
						</tbody>
					</DataTable>
				)}
		</Card>
	);
}

/** 두 스튜디오가 같이 쓰는 작업 큐 화면이에요: 도는 것 · 대기 순서 바꾸기 · 끝난 것. */
export function QueuePage(): ReactElement
{
	const { queue, error, move, cancel } = useQueue();
	return (
		<div className="queue-page">
			<PageHeader step={t('공통', 'Shared')} title={t('작업 큐', 'Job queue')}>
				{t(
					'STT Studio 와 LM Studio 의 작업이 여기 한 줄로 서요. GPU 작업은 한 번에 하나, CPU 작업은 따로 돌아요.',
					'Jobs from STT Studio and LM Studio line up here. GPU jobs run one at a time; CPU jobs run on their own.',
				)}
			</PageHeader>
			{error && <Alert>{error}</Alert>}
			{queue && (
				<>
					<WorkerCards queue={queue} />
					<NowTable queue={queue} move={move} cancel={cancel} />
					<FinishedTable jobs={queue.finished} />
				</>
			)}
			<TechNoteGrid>
				<TechNote title={t('GPU 작업은 왜 하나씩 돌아요?', 'Why do GPU jobs run one at a time?')}>
					<p>
						{t(
							'GPU 메모리(VRAM)가 하나라서 학습 둘이 같이 돌면 둘 다 메모리가 모자라 멈춰요. 그래서 워커가 앞 작업이 끝나야 다음 GPU 작업을 꺼내요. ↑ ↓ 로 순서를 바꾸면 다음에 꺼낼 작업이 바뀌어요 (도는 작업은 그대로예요).',
							'There is one GPU memory (VRAM), so two trainings at once would both run out of memory. The worker takes the next GPU job only after the one before it ends. ↑ ↓ changes which job is taken next (the running job keeps running).',
						)}
					</p>
				</TechNote>
			</TechNoteGrid>
		</div>
	);
}
