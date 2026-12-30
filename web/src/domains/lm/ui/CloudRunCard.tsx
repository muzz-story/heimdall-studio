import { type ReactElement, useEffect, useMemo, useState } from 'react';

import { type ChartPoint, LineChart, type LineSpec } from '@/shared/charts';
import { t } from '@/shared/i18n';
import { Badge, Card } from '@/shared/ui';

import { fetchRunRecord } from '../api/lmApi';
import { fetchRunLoss, type LossPoint } from '../api/storeApi';
import type { LmCheckpoint, LmRun } from '../model/types';

const SPECS: readonly LineSpec[] = [
	{ name: t('학습 손실', 'Training loss'), kind: 'line', color: '--color-primary', axis: 'left', format: '#.00' },
	{ name: t('평가 손실', 'Eval loss'), kind: 'dots', color: '--color-warning', axis: 'left', format: '#.00' },
];

/** 클라우드에서 가져온 run 하나예요: 손실 그래프 (학습 · 체크포인트마다 평가) · 모델 폴더. */
export function CloudRunCard({ experiment, run }: { experiment: number; run: LmRun }): ReactElement
{
	const [loss, setLoss] = useState<LossPoint[]>([]);
	const [checkpoints, setCheckpoints] = useState<LmCheckpoint[]>([]);
	useEffect(() =>
	{
		void fetchRunLoss(experiment, run.seed).then(setLoss);
		void fetchRunRecord(experiment, run.seed).then((record) => setCheckpoints(record.samples));
	}, [experiment, run.seed]);
	const data = useMemo<ChartPoint[][]>(() => [
		loss.map((point) => ({ x: point.step, y: point.loss })),
		checkpoints.flatMap((point) =>
			(point.val_loss === null ? [] : [{ x: point.step, y: point.val_loss }])),
	], [loss, checkpoints]);
	const last = loss.at(-1);
	return (
		<Card
			title={<span className="lm-train__title"><Badge tone="success">{t('클라우드', 'Cloud')}</Badge> seed {run.seed}</span>}
			aside={<a className="lm-train__link" href="#/lm/runs">{t('학습 기록에서 비교 →', 'Compare in run history →')}</a>}
		>
			<p className="muted">
				{t('클라우드에서 학습해 결과를 가져온 run 이에요.', 'Trained in the cloud and imported here.')}
				{last && ` ${t('마지막 학습 손실', 'Last training loss')} ${last.loss.toFixed(3)} · step ${last.step}`}
			</p>
			{loss.length > 0 && (
				<LineChart specs={SPECS} data={data} maxX={last?.step ?? 1} label={t('클라우드 run 의 손실', 'Loss of the cloud run')} />
			)}
			{run.final && <p className="mono muted">{run.final}</p>}
		</Card>
	);
}
