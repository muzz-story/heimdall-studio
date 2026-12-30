import { type ReactElement, useEffect, useMemo, useState } from 'react';

import { kindLabel } from '@/domains/assistant';
import { LineChart, type LineSpec } from '@/shared/charts';
import { t } from '@/shared/i18n';
import { formatDuration, formatEta, formatPercent } from '@/shared/lib/format';
import { Alert, Badge, Button, Card, ProgressBar } from '@/shared/ui';

import { cancelLmJob, fetchGpuLine, trainLm } from '../api/lmApi';
import type { LmLive } from '../hooks/useLmLive';
import { lossSeries, type Phase, phaseOf, preferenceSeries, rewardSeries } from '../model/train';
import type { LmCheckpoint, LmExperiment, LmJob, LmProgress } from '../model/types';
import { MoeCard, moeOf } from './MoeCard';

/** 학습 손실은 선, 평가 손실은 체크포인트마다 재서 점이에요 (같은 축). */
const SPECS: readonly LineSpec[] = [
	{ name: t('학습 손실', 'Training loss'), kind: 'line', color: '--color-primary', axis: 'left', format: '#.00' },
	{ name: t('평가 손실', 'Eval loss'), kind: 'dots', color: '--color-warning', axis: 'left', format: '#.00' },
];

/** 평가 문제를 greedy 로 푼 정답 비율이에요 (체크포인트마다 점, 반대 축). */
const EVAL_SOLVED: LineSpec = { name: t('평가 정답 비율', 'Eval solved'), kind: 'dots', color: '--color-success', axis: 'right', format: '#%' };

/** GRPO: 써 본 답 점수는 선(0 ~ 1), 평가 정답 비율은 체크포인트마다 점이에요. */
const REWARD_SPECS: readonly LineSpec[] = [
	{ name: t('답 점수', 'Answer score'), kind: 'line', color: '--color-primary', axis: 'left', format: '#.00' },
	EVAL_SOLVED,
];

/** 자기 개선: 바퀴마다 써 본 답의 정답 비율은 선, 평가 정답 비율은 점이에요. */
const ROUND_SPECS: readonly LineSpec[] = [
	{ name: t('바퀴 정답 비율', 'Round solved'), kind: 'line', color: '--color-primary', axis: 'left', format: '#%' },
	EVAL_SOLVED,
];

/** DPO · 자기 대국: 선호 맞힘은 선(0 ~ 1), margin 은 반대 축 선이에요. */
const PREFERENCE_SPECS: readonly LineSpec[] = [
	{ name: t('선호 맞힘', 'Preference accuracy'), kind: 'line', color: '--color-primary', axis: 'left', format: '#%' },
	{ name: 'margin', kind: 'line', color: '--color-warning', axis: 'right', format: '#.00' },
];

const PHASES: Record<Phase, [string, 'neutral' | 'primary' | 'success' | 'warning']> = {
	queued: [t('대기', 'Queued'), 'neutral'],
	running: [t('학습 중', 'Training'), 'primary'],
	retrying: [t('배치를 줄여 다시', 'Retrying, smaller batch'), 'primary'],
	oom: [t('실패 · 메모리 부족', 'Failed · out of memory'), 'warning'],
	failed: [t('실패', 'Failed'), 'warning'],
	canceled: [t('중지됨', 'Stopped'), 'neutral'],
	done: [t('완료', 'Done'), 'success'],
};

function Stat({ label, value }: { label: string; value: string }): ReactElement
{
	return (
		<div className="lm-train__stat">
			<span className="lm-train__stat-label">{label}</span>
			<b className="mono">{value}</b>
		</div>
	);
}

interface ProgressProps
{
	last: LmProgress;
	checkpoint: LmCheckpoint | undefined;
}

/** 바퀴 단계 숫자예요: 바퀴 · 사람 답과 같은 비율 · 쌍을 못 만든 비율 · 매긴 점수 · 남긴 맞은 답. */
function RoundStats({ last }: { last: LmProgress }): ReactElement
{
	return (
		<>
			{last.round !== undefined && <Stat label={t('바퀴', 'Round')} value={last.round.toString()} />}
			{last.same !== undefined && <Stat label={t('사람 답과 같음', 'Same as human')} value={formatPercent(last.same)} />}
			{last.skipped !== undefined && <Stat label={t('쌍 못 만듦', 'No pair')} value={formatPercent(last.skipped)} />}
			{last.score !== undefined && <Stat label={t('스스로 매긴 점수', 'Self-scored')} value={`${last.score.toFixed(2)} / 5`} />}
			{last.made !== undefined && <Stat label={t('새로 만든 질문', 'New questions')} value={String(last.made)} />}
			{last.kept !== undefined && <Stat label={t('남긴 맞은 답', 'Kept right answers')} value={last.kept.toLocaleString()} />}
		</>
	);
}

/** 학습 단계마다 다른 숫자예요 (DPO 선호 맞힘 · GRPO 점수 · 자기 개선 바퀴). */
function StageStats({ last }: { last: LmProgress }): ReactElement
{
	return (
		<>
			{last.accuracy !== undefined && (
				<Stat label={t('선호 맞힘', 'Preference accuracy')} value={formatPercent(last.accuracy)} />
			)}
			{last.margin !== undefined && <Stat label="DPO margin" value={last.margin.toFixed(3)} />}
			<RoundStats last={last} />
			{last.reward !== undefined && last.round === undefined && <Stat label={t('답 점수', 'Answer score')} value={last.reward.toFixed(2)} />}
			{last.solved !== undefined && <Stat label={t('정답 비율', 'Solved')} value={formatPercent(last.solved)} />}
			{last.kl !== undefined && <Stat label="KL" value={last.kl.toFixed(4)} />}
			{last.clipped !== undefined && (
				<Stat label={t('잘라낸 비율', 'Clipped')} value={formatPercent(last.clipped)} />
			)}
		</>
	);
}

/** 진행 막대 · 예상 완료 · 손실 · 학습률 · 기울기 · 속도 · VRAM 이에요. */
function Progress({ last, checkpoint }: ProgressProps): ReactElement
{
	const percent = Math.floor((last.step / last.of) * 100);
	return (
		<>
			<p className="lm-train__eta">{formatEta(last.eta_s)}</p>
			<ProgressBar value={last.step} max={last.of} label={`step ${last.step.toLocaleString()} / ${last.of.toLocaleString()} · ${percent}%`} />
			<div className="lm-train__stats">
				<Stat label={t('손실', 'Loss')} value={last.loss.toFixed(3)} />
				<Stat label={t('학습률', 'Learning rate')} value={last.learning_rate.toExponential(1)} />
				<Stat label="gradient norm" value={last.grad_norm.toFixed(2)} />
				<Stat label={t('속도 (tok/s)', 'Speed (tok/s)')} value={Math.round(last.tokens_per_s).toLocaleString()} />
				<Stat label="VRAM (GB)" value={last.vram_gb.toFixed(1)} />
				<StageStats last={last} />
				{checkpoint?.val_solved !== undefined && (
					<Stat label={t('평가 정답 비율', 'Eval solved')} value={formatPercent(checkpoint.val_solved)} />
				)}
			</div>
		</>
	);
}

/** GPU 줄에서 몇 번째인지 · 앞에서 도는 작업이에요. 몇 초마다 다시 읽어요. */
function Waiting({ job }: { job: LmJob }): ReactElement
{
	const [line, setLine] = useState<{ place: number; ahead: LmJob | null } | null>(null);
	useEffect(() =>
	{
		const load = (): void =>
		{
			void fetchGpuLine().then(({ running, queued }) =>
			{
				const place = queued.findIndex((other) => other.id === job.id) + 1;
				setLine({ place, ahead: running[0] ?? null });
			});
		};
		load();
		const timer = window.setInterval(load, 3000);
		return () => window.clearInterval(timer);
	}, [job.id]);
	const ahead = line?.ahead;
	const place = line && line.place > 0 ? t(`대기 ${line.place}번째`, `Number ${line.place} in line`) : t('대기', 'Queued');
	const aheadProgress = ahead?.progress?.of
		? ` · ${Math.floor((ahead.progress.step / ahead.progress.of) * 100)}% · ${formatEta(ahead.progress.eta_s)}`
		: '';
	return (
		<div className="lm-train__waiting">
			<p>
				<b>{place}</b>
				{' · '}{t('GPU 가 비면 바로 시작해요.', 'Starts as soon as the GPU is free.')}
			</p>
			{ahead && (
				<p className="muted">
					{t('지금 GPU', 'On the GPU now')}: {kindLabel(ahead.kind)} #{ahead.id}
					{aheadProgress}
				</p>
			)}
			<a className="lm-train__link" href="#/queue">{t('작업 큐 보기', 'Open the job queue')}</a>
		</div>
	);
}

/** 마지막 체크포인트의 평가 손실 (DPO 면 평가 선호 맞힘도) 이에요. */
function EvalStats({ checkpoint }: { checkpoint: LmCheckpoint | undefined }): ReactElement
{
	const loss = checkpoint?.val_loss;
	const accuracy = checkpoint?.val_accuracy;
	const solved = checkpoint?.val_solved;
	return (
		<>
			{solved === undefined
				? <Stat label={t('평가 손실', 'Eval loss')} value={loss == null ? '—' : loss.toFixed(3)} />
				: <Stat label={t('평가 정답 비율', 'Eval solved')} value={formatPercent(solved)} />}
			{accuracy !== undefined && (
				<Stat label={t('평가 선호 맞힘', 'Eval preference accuracy')} value={formatPercent(accuracy)} />
			)}
		</>
	);
}

/** 끝난 학습의 요약이에요: 걸린 시간 · 마지막 학습 손실 · 평가 손실 · 모델 폴더. */
function Done({ job, last, checkpoints }: Omit<StatusProps, 'phase'>): ReactElement
{
	const seconds = job.started && job.finished
		? (Date.parse(job.finished) - Date.parse(job.started)) / 1000
		: null;
	return (
		<div className="lm-train__stats">
			<Stat label={t('걸린 시간', 'Took')} value={seconds === null ? '—' : formatDuration(seconds)} />
			<Stat label="step" value={last ? last.of.toLocaleString() : '—'} />
			<Stat label={t('학습 손실', 'Training loss')} value={last ? last.loss.toFixed(3) : '—'} />
			<EvalStats checkpoint={checkpoints.at(-1)} />
			<p className="lm-train__path mono">{job.result?.done ?? ''}</p>
		</div>
	);
}

/** 메모리 부족 · 그 밖의 실패를 알려줘요. 메모리 부족이면 무엇을 바꾸면 되는지도요. */
function Failure({ job, phase }: { job: LmJob; phase: Phase }): ReactElement
{
	if (phase === 'oom')
	{
		return (
			<Alert>
				{t(
					'GPU 메모리가 모자라서 멈췄어요. 배치가 1 이라 더 줄일 수 없어요. context(컨텍스트 길이)를 줄이거나 더 작은 모델로 다시 만들어요.',
					'Stopped: the GPU ran out of memory. The batch is already 1, so it cannot shrink further. Make it again with a shorter context or a smaller model.',
				)}
			</Alert>
		);
	}
	return <Alert>{job.error ?? t('실패했어요.', 'Failed.')}</Alert>;
}

/** 체크포인트마다 모델이 쓴 글이에요. 처음부터 학습이면 다음 토큰 확률 상위 5개도 보여줘요. */
function SamplesCard({ checkpoints }: { checkpoints: LmCheckpoint[] }): ReactElement
{
	const latest = checkpoints.at(-1);
	return (
		<Card title={t('체크포인트마다 쓴 글', 'Text at each checkpoint')}>
			{checkpoints.length === 0
				? <p className="muted">{t('[첫 기록 후 표시]', '[shown after the first record]')}</p>
				: (
					<div className="lm-train__samples">
						{latest?.samples.map((sample, index) => (
							<section key={`${index}-${sample.prompt}`} className="lm-train__prompt">
								<h3>{sample.prompt}</h3>
								{sample.image && <p className="muted mono">{sample.image}</p>}
								<ol>
									{checkpoints.map((point) => (
										<li key={point.step}>
											<span className="mono lm-train__step">step {point.step.toLocaleString()}</span>
											<span>{point.samples[index]?.text.trim() || '—'}</span>
										</li>
									))}
								</ol>
								{sample.truth !== undefined && <p className="muted">{t('정답', 'Reference')}: {sample.truth}</p>}
								{sample.next && (
									<p className="muted">
										{t('다음 토큰 상위 5개', 'Top 5 next tokens')}:{' '}
										{sample.next.map(([token, prob]) => (
											<span key={token} className="mono lm-train__token">{JSON.stringify(token)} {(prob * 100).toFixed(1)}%</span>
										))}
									</p>
								)}
							</section>
						))}
					</div>
				)}
		</Card>
	);
}

/** 배치를 줄여 다시 도는 중이라고 알려줘요. */
function Retrying({ job }: { job: LmJob }): ReactElement
{
	const [batch, accum] = [String(job.input.batch_size), String(job.input.grad_accum)];
	return (
		<Alert tone="info">
			{t(
				`GPU 메모리가 모자라서 배치를 ${batch} 로 줄이고 기울기 누적을 ${accum} 으로 늘려 마지막 체크포인트부터 이어서 해요. 실제 배치는 같아요.`,
				`The GPU ran out of memory, so this continues from the last checkpoint with batch ${batch} and gradient accumulation ${accum}. The effective batch is the same.`,
			)}
		</Alert>
	);
}

/** 상태 카드 몸통이에요: 상태마다 보여줄 것 하나. */
function StatusBody({ job, phase, last, checkpoints }: StatusProps): ReactElement | null
{
	if (job.status === 'queued')
	{
		return <Waiting job={job} />;
	}
	if (job.status === 'running')
	{
		return last ? <Progress last={last} checkpoint={checkpoints.at(-1)} /> : <p className="muted">{t('모델을 올리고 있어요…', 'Loading the model…')}</p>;
	}
	if (phase === 'oom' || phase === 'failed')
	{
		return <Failure job={job} phase={phase} />;
	}
	return phase === 'done' ? <Done job={job} last={last} checkpoints={checkpoints} /> : null;
}

interface StatusProps
{
	job: LmJob;
	phase: Phase;
	last: LmProgress | undefined;
	checkpoints: LmCheckpoint[];
}

/** 대기 · 학습 중이면 멈추기, 끝났으면 이어서 학습 버튼이에요. */
interface ActionProps
{
	job: LmJob;
	experiment: number;
	onChanged: () => void;
}

function StatusAction({ job, experiment, onChanged }: ActionProps): ReactElement
{
	if (job.status === 'queued' || job.status === 'running')
	{
		const label = job.status === 'queued' ? t('대기 취소', 'Leave the queue') : t('중지', 'Stop');
		return <Button variant="danger" size="sm" onClick={() => void cancelLmJob(job.id).then(onChanged)}>{label}</Button>;
	}
	const resume = (): void => void trainLm(experiment, true).then(onChanged);
	return <Button variant="secondary" size="sm" onClick={resume}>{t('이어서 학습', 'Resume')}</Button>;
}

interface LmMonitorProps
{
	experiment: LmExperiment;
	live: LmLive;
	onChanged: () => void;
}

/** 아직 학습하지 않은 실험이에요. */
function NotStarted({ experiment, onChanged }: Omit<LmMonitorProps, 'live'>): ReactElement
{
	return (
		<Card title={t('학습', 'Training')}>
			<p className="muted">{t('아직 학습하지 않았어요.', 'Not trained yet.')}</p>
			<Button onClick={() => void trainLm(experiment.id, false).then(onChanged)}>{t('학습 시작', 'Start training')}</Button>
		</Card>
	);
}

/** 학습 단계마다 둘째 그래프예요: GRPO 답 점수 · 자기 개선 바퀴 정답 비율 · DPO · 자기 대국 선호 맞힘. */
function StageChart(
	{ rows, checkpoints }: { rows: readonly LmProgress[]; checkpoints: readonly LmCheckpoint[] },
): ReactElement | null
{
	const maxX = rows.at(-1)?.of ?? 1;
	const rewards = rewardSeries(rows, checkpoints);
	if (rewards)
	{
		const [title, specs] = rows.at(-1)?.round === undefined
			? [t('답 점수', 'Answer score'), REWARD_SPECS]
			: [t('바퀴 정답 비율', 'Round solved'), ROUND_SPECS];
		return (
			<Card title={title}>
				<LineChart specs={specs} data={rewards} maxX={maxX} label={`${title} · ${t('평가 정답 비율', 'eval solved')}`} />
			</Card>
		);
	}
	const preferences = preferenceSeries(rows);
	return preferences && (
		<Card title={t('선호 맞힘', 'Preference accuracy')}>
			<LineChart specs={PREFERENCE_SPECS} data={preferences} maxX={maxX} label={t('선호 맞힘 · margin', 'Preference accuracy and margin')} />
		</Card>
	);
}

/** 고른 실험의 가장 최근 학습이에요: 대기 · 학습 중 · 메모리 부족 · 완료, 손실 그래프, 쓴 글. */
export function LmMonitor({ experiment, live, onChanged }: LmMonitorProps): ReactElement
{
	const { job, rows, record } = live;
	const data = useMemo(() => lossSeries(rows, record.samples), [rows, record.samples]);
	if (!job)
	{
		return <NotStarted experiment={experiment} onChanged={onChanged} />;
	}
	const phase = phaseOf(job);
	const moe = moeOf(experiment);
	const [label, tone] = PHASES[phase];
	const last = rows.at(-1);
	const lossLabel = `${t('학습 손실', 'training loss')} ${last ? last.loss.toFixed(3) : '—'}`;
	return (
		<>
			<Card
				title={<span className="lm-train__title"><Badge tone={tone}>{label}</Badge> #{job.id}</span>}
				aside={<StatusAction job={job} experiment={experiment.id} onChanged={onChanged} />}
			>
				{phase === 'retrying' && <Retrying job={job} />}
				<StatusBody job={job} phase={phase} last={last} checkpoints={record.samples} />
			</Card>
			<Card title={t('손실', 'Loss')}>
				<LineChart specs={SPECS} data={data} maxX={last?.of ?? 1} label={lossLabel} />
			</Card>
			<StageChart rows={rows} checkpoints={record.samples} />
			{moe && (
				<MoeCard
					experiment={experiment}
					seed={job.input.seed}
					moe={moe}
					rows={rows}
					record={record}
				/>
			)}
			<SamplesCard checkpoints={record.samples} />
		</>
	);
}
