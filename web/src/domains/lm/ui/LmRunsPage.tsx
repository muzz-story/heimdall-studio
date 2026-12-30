import './LmSteps.css';

import { type ReactElement, useEffect, useMemo, useRef, useState } from 'react';

import { type ChartPoint, LineChart, type LineSpec } from '@/shared/charts';
import { t } from '@/shared/i18n';
import { Alert, Button, Card, DataTable, JobStatusBadge, type JobStatus, PageHeader } from '@/shared/ui';

import { fetchRunLoss, fetchRuns, type LmRunRow, type LossPoint } from '../api/storeApi';
import { useFetched } from '../hooks/useFetched';
import { saveRecipe } from '../hooks/useRecipe';
import { differing, flatten, fromConfig } from '../model/recipe';
import { dataOf, RUN_COLORS, runKey, toCsv, toggle } from '../model/runs';

const points = (rows: LossPoint[]): ChartPoint[] =>
	rows.map((row) => ({ x: row.step, y: row.loss }));

/** 고른 run 들의 손실 줄이에요. 고른 목록이 바뀔 때만 새로 읽어요. */
function useLosses(keys: readonly string[]): Record<string, ChartPoint[]>
{
	const [losses, setLosses] = useState<Record<string, ChartPoint[]>>({});
	const asked = useRef(new Set<string>());
	useEffect(() =>
	{
		keys.filter((key) => !asked.current.has(key)).forEach((key) =>
		{
			asked.current.add(key);
			const [experiment = 0, seed = 0] = key.split('-').map(Number);
			fetchRunLoss(experiment, seed)
				.then((rows) => setLosses((now) => ({ ...now, [key]: points(rows) })))
				.catch(() => setLosses((now) => ({ ...now, [key]: [] })));
		});
	}, [keys]);
	return losses;
}

/** 지난 실험 설정으로 초안을 채우고 5단계로 가요. */
function again(row: LmRunRow): void
{
	saveRecipe({ ...fromConfig(row.kind, row.config), note: row.note });
	window.location.hash = '#/lm/params';
}

/** CSV 로 내려받아요. */
function download(rows: readonly LmRunRow[]): void
{
	const link = document.createElement('a');
	link.href = URL.createObjectURL(new Blob([toCsv(rows)], { type: 'text/csv' }));
	link.download = 'lm-runs.csv';
	link.click();
	URL.revokeObjectURL(link.href);
}

const number = (value: number | null): string => (value === null ? '—' : value.toFixed(3));

interface TableProps
{
	rows: LmRunRow[];
	chosen: string[];
	onToggle: (key: string) => void;
}

/** run 표예요. 체크한 run (5개까지) 의 손실을 겹쳐 보고 설정을 비교해요. */
function RunTable({ rows, chosen, onToggle }: TableProps): ReactElement
{
	return (
		<DataTable label={t('학습 기록', 'Run history')}>
			<thead>
				<tr>
					<th scope="col">{t('비교', 'Compare')}</th>
					<th scope="col">{t('실험', 'Experiment')}</th>
					<th scope="col">{t('방식', 'Kind')}</th>
					<th scope="col">{t('모델 · 데이터', 'Model · data')}</th>
					<th scope="col">{t('상태', 'Status')}</th>
					<th scope="col">{t('학습 손실', 'Train loss')}</th>
					<th scope="col">{t('평가 손실', 'Eval loss')}</th>
					<th scope="col">{t('다시', 'Again')}</th>
				</tr>
			</thead>
			<tbody>
				{rows.map((row) =>
				{
					const key = runKey(row);
					return (
						<tr key={key}>
							<td>
								<input type="checkbox" aria-label={`#${row.experiment}`} checked={chosen.includes(key)} onChange={() => onToggle(key)} />
							</td>
							<td>
								<a href={`#/lm/train/${row.experiment}`}>#{row.experiment}</a>
								{row.note && <span className="muted"> · {row.note}</span>}
							</td>
							<td>{row.kind === 'sft' ? String(row.config.method ?? 'sft').toUpperCase() : t('처음부터', 'Scratch')}</td>
							<td className="mono">{String(row.config.base ?? row.config.preset ?? '')}<br /><span className="muted">{dataOf(row)}</span></td>
							<td><JobStatusBadge status={row.status as JobStatus} /></td>
							<td className="mono">{number(row.loss)}{row.steps ? <span className="muted"> · {row.steps.toLocaleString()}</span> : ''}</td>
							<td className="mono">{number(row.val_loss)}</td>
							<td><Button size="sm" onClick={() => again(row)}>{t('설정 가져오기', 'Reuse')}</Button></td>
						</tr>
					);
				})}
			</tbody>
		</DataTable>
	);
}

/** 고른 run 들의 설정 중 다른 것만 보여요. */
function DiffTable({ rows }: { rows: LmRunRow[] }): ReactElement
{
	const flat = rows.map((row) => ({ key: runKey(row), config: flatten(row.config) }));
	const names = differing(flat.map((run) => run.config));
	if (names.length === 0)
	{
		return <p className="muted">{t('고른 run 들의 설정이 모두 같아요 (시드만 달라요).', 'All chosen runs share the same settings.')}</p>;
	}
	return (
		<DataTable label={t('다른 설정', 'Differing settings')}>
			<thead>
				<tr>
					<th scope="col">{t('설정', 'Setting')}</th>
					{rows.map((row) => <th key={runKey(row)} scope="col">#{row.experiment}</th>)}
				</tr>
			</thead>
			<tbody>
				{names.map((name) => (
					<tr key={name}>
						<td className="mono">{name}</td>
						{flat.map((run) => <td key={run.key} className="mono">{run.config[name] ?? '—'}</td>)}
					</tr>
				))}
			</tbody>
		</DataTable>
	);
}

/** 학습 기록이에요: 모든 LM run 을 표로 보고, 골라서 손실을 겹쳐 보고 설정 차이를 봐요. */
export function LmRunsPage(): ReactElement
{
	const runs = useFetched(fetchRuns);
	const [chosen, setChosen] = useState<string[]>([]);
	const rows = useMemo(() => runs.data ?? [], [runs.data]);
	const picked = useMemo(
		() => rows.filter((row) => chosen.includes(runKey(row))),
		[chosen, rows],
	);
	const losses = useLosses(chosen);
	const specs = useMemo<LineSpec[]>(() => picked.map((row, i) => ({
		name: `#${row.experiment}${row.note ? ` ${row.note}` : ''}`,
		kind: 'line',
		color: RUN_COLORS[i] ?? '--color-primary',
		axis: 'left',
		format: '#.000',
	})), [picked]);
	const data = picked.map((row) => losses[runKey(row)] ?? []);
	const maxX = Math.max(1, ...data.flat().map((point) => point.x));
	return (
		<div className="lm-steps">
			<PageHeader
				step={t('기록', 'History')}
				title={t('학습 기록', 'Run history')}
				aside={rows.length > 0 && <Button size="sm" onClick={() => download(rows)}>{t('CSV 내려받기', 'Download CSV')}</Button>}
			>
				{t('지금까지 학습한 run 을 모아 봐요. 최대 5개를 골라 손실을 겹쳐 보고, 무엇이 달랐는지 비교해요.', 'All runs so far. Pick up to 5 to overlay their loss and compare what differed.')}
			</PageHeader>
			{runs.error && <Alert>{runs.error}</Alert>}
			{runs.data && rows.length === 0 && <Alert tone="info">{t('아직 학습한 run 이 없어요. 빠른 시작에서 시작해요.', 'No runs yet. Start from Quick start.')}</Alert>}
			{rows.length > 0 && <Card title={t('run', 'Runs')}><RunTable rows={rows} chosen={chosen} onToggle={(key) => setChosen((now) => toggle(now, key))} /></Card>}
			{picked.length > 0 && (
				<>
					<Card title={t('학습 손실 겹쳐 보기', 'Training loss overlay')}>
						<LineChart specs={specs} data={data} maxX={maxX} label={t('고른 run 의 학습 손실', 'Training loss of the chosen runs')} />
					</Card>
					<Card title={t('다른 설정', 'Settings that differ')}>
						<DiffTable rows={picked} />
					</Card>
				</>
			)}
		</div>
	);
}
