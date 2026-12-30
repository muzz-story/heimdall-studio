import './LmTrainPage.css';

import type { ReactElement } from 'react';

import { t } from '@/shared/i18n';
import { Alert, Card, JobStatusBadge, PageHeader, TechNote, TechNoteGrid } from '@/shared/ui';

import { useLmExperiments } from '../hooks/useLmExperiments';
import { useLmLive } from '../hooks/useLmLive';
import { experimentTitle } from '../model/train';
import type { LmExperiment } from '../model/types';
import { CloudRunCard } from './CloudRunCard';
import { LmMonitor } from './LmMonitor';
import { NewRunCard } from './NewRunCard';

/** 실험의 가장 최근 학습 상태 배지예요. */
function last(experiment: LmExperiment): ReactElement | null
{
	return experiment.last_job && <JobStatusBadge status={experiment.last_job.status} />;
}

interface ListProps
{
	experiments: LmExperiment[];
	chosen: number | null;
}

/** 실험 목록이에요. 누르면 그 실험의 가장 최근 학습을 봐요 (#/lm/train/<실험 id>). */
function ExperimentList({ experiments, chosen }: ListProps): ReactElement
{
	return (
		<Card title={t('학습 기록', 'Trainings')}>
			{experiments.length === 0
				? <p className="muted">{t('아직 없어요. 아래에서 새 학습을 만들어요.', 'None yet. Make a new one below.')}</p>
				: (
					<ul className="lm-train__list">
						{experiments.map((experiment) => (
							<li key={experiment.id}>
								<a
									href={`#/lm/train/${experiment.id}`}
									className={`lm-train__item${experiment.id === chosen ? ' lm-train__item--on' : ''}`}
									aria-current={experiment.id === chosen ? 'page' : undefined}
								>
									<span className="mono">#{experiment.id}</span>
									<span className="lm-train__name">{experimentTitle(experiment)}</span>
									{last(experiment)}
									{experiment.note && <span className="muted lm-train__note">{experiment.note}</span>}
								</a>
							</li>
						))}
					</ul>
				)}
		</Card>
	);
}

/** 고른 실험의 모니터예요. 실험이 바뀌면 그 실험의 가장 최근 작업을 따라가요. */
function Chosen({ experiment, onChanged }: { experiment: LmExperiment; onChanged: () => void }):
ReactElement
{
	const live = useLmLive(experiment.last_job?.id ?? null, experiment.id);
	return (
		<>
			<h2 className="lm-train__heading">{experimentTitle(experiment)}</h2>
			<a className="lm-train__link" href={`#/lm/cloud/${experiment.id}`}>
				{t('이 PC 로 모자라면 · 클라우드로 보내기 →', 'Not enough GPU here? Send it to the cloud →')}
			</a>
			<LmMonitor experiment={experiment} live={live} onChanged={onChanged} />
			{experiment.runs.filter((run) => run.cloud).map((run) => (
				<CloudRunCard key={run.seed} experiment={experiment.id} run={run} />
			))}
		</>
	);
}

/** LM 6단계 학습 화면이에요: 실험 고르기 · 새 학습 · 학습 모니터. */
export function LmTrainPage({ experimentId }: { experimentId: number | null }): ReactElement
{
	const { experiments, sources, error, reload } = useLmExperiments();
	const list = experiments ?? [];
	const chosen = list.find((experiment) => experiment.id === experimentId) ?? list.at(0);
	const chosenId = chosen?.id ?? null;
	const open = (id: number): void =>
	{
		reload();
		window.location.hash = `#/lm/train/${id}`;
	};
	return (
		<div className="lm-train">
			<PageHeader step={6} title={t('학습', 'Train')}>
				{t(
					'학습을 시작하고, 손실이 내려가는 모습과 모델이 쓰는 글이 바뀌는 과정을 같이 봐요.',
					'Start training and watch the loss fall while the text the model writes changes.',
				)}
			</PageHeader>
			{error && <Alert>{error}</Alert>}
			<div className="lm-train__grid">
				<div className="lm-train__side">
					{experiments && <ExperimentList experiments={experiments} chosen={chosenId} />}
					{sources && <NewRunCard sources={sources} onCreated={open} />}
				</div>
				<div className="lm-train__main">
					{chosen && <Chosen key={chosen.id} experiment={chosen} onChanged={reload} />}
				</div>
			</div>
			<TechNoteGrid>
				<TechNote title={t('시작 손실은 왜 다르게 출발해요?', 'Why does the starting loss differ?')}>
					<p>
						{t(
							'처음부터 학습하면 모델이 아무것도 몰라서 어휘 32,000개를 똑같은 확률로 골라요. 그때 손실이 ln(32000) ≈ 10.4 예요. SFT 는 이미 말을 아는 모델에서 시작해서 손실이 2~3 근처에서 출발해요.',
							'From scratch the model knows nothing and picks each of 32,000 tokens equally, so the loss starts at ln(32000) ≈ 10.4. SFT starts from a model that already knows the language, so its loss starts around 2–3.',
						)}
					</p>
				</TechNote>
				<TechNote title={t('메모리가 모자라면요?', 'What if memory runs out?')}>
					<p>
						{t(
							'워커가 배치를 반으로 줄이고 기울기 누적을 두 배로 늘려서 마지막 체크포인트부터 이어서 해요. 한 번에 보는 대화 수(실제 배치)는 같아서 결과가 거의 같아요. 배치가 1 인데도 모자라면 멈추고 알려줘요.',
							'The worker halves the batch, doubles gradient accumulation and continues from the last checkpoint. The effective batch stays the same, so results barely change. If even batch 1 does not fit, it stops and tells you.',
						)}
					</p>
				</TechNote>
			</TechNoteGrid>
		</div>
	);
}
