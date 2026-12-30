import { type CSSProperties, type ReactElement, useCallback, useState } from 'react';

import { errorText } from '@/shared/api/http';

import { t } from '@/shared/i18n';
import { Alert, Badge, Card, ChipGroup, ToggleChip } from '@/shared/ui';

import { fetchRunRecord, nameExpert } from '../api/lmApi';
import { fetchRuns } from '../api/storeApi';
import { useFetched } from '../hooks/useFetched';
import type { Moe } from '../model/recipe';
import type { LmExperiment, LmProgress, LmRunRecord } from '../model/types';

const BALANCE_NAMES: Record<Moe['balance'], string> = {
	bias: t('bias 방식', 'bias'),
	aux: t('보조 loss', 'aux loss'),
	none: t('부하 분산 끔', 'balancing off'),
};

/** 전문가 색이에요. 9번째부터 다시 E1 색이라 번호를 같이 적어요. */
const expertColor = (expert: number): string => `var(--color-expert-${(expert % 8) + 1})`;

const percent = (share: number): string => `${Math.round(share * 100)}%`;

/** 실험 config 의 MoE 설정이에요 (없으면 null). */
export function moeOf(experiment: Pick<LmExperiment, 'kind' | 'config'>): Moe | null
{
	const model = experiment.config.model as { moe?: Partial<Moe> | null } | undefined;
	return experiment.kind === 'pretrain' && model?.moe ? { experts: 8, top_k: 2, shared: 0, balance: 'bias', ...model.moe } : null;
}

type Names = Record<string, string>;

interface NamesProps
{
	run: { experiment: number; seed: number };
	layer: number;
	experts: number;
	names: Names;
	onNamed: (names: Names) => void;
}

/** 이 레이어의 전문가마다 역할 이름 칸이에요 (조사 · 숫자 …). 칸을 벗어나면 저장해요. */
function ExpertNames({ run, layer, experts, names, onNamed }: NamesProps): ReactElement
{
	const [error, setError] = useState('');
	const save = (expert: number, name: string): void =>
	{
		if (name.trim() === (names[`${layer}:${expert}`] ?? ''))
		{
			return;
		}
		nameExpert(run, layer, expert, name)
			.then(onNamed)
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	return (
		<>
			<div className="lm-moe__names">
				{Array.from({ length: experts }, (_, expert) => (
					<label key={`${layer}:${expert}`} className="lm-moe__name">
						<span className="mono" style={{ '--expert': expertColor(expert) } as CSSProperties}>E{expert + 1}</span>
						<input
							defaultValue={names[`${layer}:${expert}`] ?? ''}
							maxLength={40}
							placeholder={t('역할', 'Role')}
							onBlur={(event) => save(expert, event.target.value)}
						/>
					</label>
				))}
			</div>
			{error && <Alert>{error}</Alert>}
		</>
	);
}

interface RoutingProps
{
	run: { experiment: number; seed: number };
	experts: number;
	record: LmRunRecord;
}

/** 토큰마다 고른 전문가예요. 레이어를 바꿔 가며 같은 종류의 토큰이 모이는지 보고, 전문가에 역할 이름을 붙여요. */
function RoutingView({ run, experts, record }: RoutingProps): ReactElement
{
	const routing = record.samples.findLast((checkpoint) => checkpoint.routing)?.routing;
	const [picked, setPicked] = useState<number | null>(null);
	const [names, setNames] = useState<Names>(record.expert_names ?? {});
	if (!routing?.experts.length)
	{
		return <p className="muted">{t('첫 체크포인트를 저장하면 보여요.', 'Shown after the first checkpoint.')}</p>;
	}
	const layer = Math.min(picked ?? routing.experts.length - 1, routing.experts.length - 1);
	const chosen = routing.experts[layer] ?? [];
	return (
		<>
			<ChipGroup label={t('레이어', 'Layer')}>
				{routing.experts.map((_, index) => (
					<ToggleChip
						key={index}
						pressed={index === layer}
						onClick={() => setPicked(index)}
					>
						L{index + 1}
					</ToggleChip>
				))}
			</ChipGroup>
			<p className="lm-moe__tokens">
				{routing.tokens.map((token, index) =>
				{
					const expert = chosen[index] ?? 0;
					const style = { '--expert': expertColor(expert) } as CSSProperties;
					return (
						<span key={index} className="lm-moe__token" style={style}>
							{token}<small className="mono">{names[`${layer}:${expert}`] ?? `E${expert + 1}`}</small>
						</span>
					);
				})}
			</p>
			<ExpertNames
				key={layer}
				run={run}
				layer={layer}
				experts={experts}
				names={names}
				onNamed={setNames}
			/>
		</>
	);
}

/** 레이어 × 전문가 사용률 칸이에요. 진할수록 많이 써요 (고르게 쓰면 모두 옅은 같은 색). */
function UsageGrid({ usage }: { usage: number[][] }): ReactElement
{
	const experts = usage[0]?.length ?? 0;
	const style = { gridTemplateColumns: `auto repeat(${experts}, 1fr)` };
	return (
		<div className="lm-moe__grid" style={style} role="table" aria-label={t('전문가 사용률', 'Expert usage')}>
			<span role="columnheader" />
			{usage[0]?.map((_, expert) => <span key={expert} role="columnheader" className="mono">E{expert + 1}</span>)}
			{usage.map((layer, row) => [
				<span key={`l${row}`} role="rowheader" className="mono">L{row + 1}</span>,
				...layer.map((share, expert) =>
				{
					// 고르게 쓸 때(1 / 전문가 수)가 1/3 진하기, 세 배 넘게 쏠리면 가장 진해요
					const strength = Math.min(1, share * experts / 3);
					const cell = { '--strength': `${Math.round(6 + strength * 94)}%` } as CSSProperties;
					return (
						<span key={`${row}-${expert}`} role="cell" className="lm-moe__cell" style={cell} title={`L${row + 1} E${expert + 1} ${percent(share)}`} />
					);
				}),
			])}
		</div>
	);
}

interface Panel
{
	key: string;
	title: string;
	mine: boolean;
	usage: number[][];
	valLoss: number | null;
}

function PanelView({ panel }: { panel: Panel }): ReactElement
{
	const all = panel.usage.flat();
	return (
		<div className={`lm-moe__panel${panel.mine ? ' lm-moe__panel--mine' : ''}`}>
			<div className="lm-moe__panel-head">
				<b>{panel.title}</b>
				<Badge tone={panel.mine ? 'primary' : 'neutral'}>{panel.mine ? t('이번 학습', 'This run') : t('이전 학습', 'Earlier run')}</Badge>
			</div>
			<UsageGrid usage={panel.usage} />
			<span className="muted mono">
				{t('최대', 'max')} {percent(Math.max(...all))} · {t('최소', 'min')} {percent(Math.min(...all))}
				{panel.valLoss !== null && ` · val loss ${panel.valLoss.toFixed(3)}`}
			</span>
		</div>
	);
}

/** 같은 전문가 수로 학습한 다른 MoE 학습(최대 2개)의 마지막 사용률이에요. 부하 분산 방식끼리 비교해요. */
function useOtherRuns(experiment: LmExperiment, experts: number): Panel[]
{
	const load = useCallback(async () =>
	{
		const runs = await fetchRuns();
		const others = runs
			.filter((run) => run.experiment !== experiment.id)
			.filter((run) => moeOf(run)?.experts === experts)
			.slice(0, 2);
		const records = await Promise.all(
			others.map((run) => fetchRunRecord(run.experiment, run.seed)),
		);
		return others.flatMap((run, index): Panel[] =>
		{
			const usage = records[index]?.experts;
			const moe = moeOf(run);
			return usage && moe
				? [{ key: `${run.experiment}-${run.seed}`, title: `#${run.experiment} ${BALANCE_NAMES[moe.balance]}`, mine: false, usage, valLoss: run.val_loss }]
				: [];
		});
	}, [experiment.id, experts]);
	return useFetched(load).data ?? [];
}

interface MoeCardProps
{
	experiment: LmExperiment;
	seed: number;
	moe: Moe;
	rows: LmProgress[];
	record: LmRunRecord;
}

/** 6단계 MoE 카드예요: 토큰이 간 전문가 · 레이어별 전문가 사용률 · 부하 분산 방식 비교. */
export function MoeCard({ experiment, seed, moe, rows, record }: MoeCardProps): ReactElement
{
	const others = useOtherRuns(experiment, moe.experts);
	const usage = rows.findLast((row) => row.experts)?.experts ?? record.experts;
	const mine: Panel[] = usage
		? [{ key: 'mine', title: BALANCE_NAMES[moe.balance], mine: true, usage, valLoss: record.samples.at(-1)?.val_loss ?? null }]
		: [];
	return (
		<Card title={t(`MoE 라우팅 · 전문가 ${moe.experts} · top-${moe.top_k} · 공유 ${moe.shared}`, `MoE routing · ${moe.experts} experts · top-${moe.top_k} · ${moe.shared} shared`)}>
			<h3 className="lm-moe__heading">{t('토큰이 간 전문가', 'Where each token went')}</h3>
			<p className="muted">{t('첫 프롬프트로 쓴 글의 토큰마다 1순위로 고른 전문가예요 (마지막 체크포인트).', 'The top expert for each token of the first prompt\'s text (latest checkpoint).')}</p>
			<RoutingView
				run={{ experiment: experiment.id, seed }}
				experts={moe.experts}
				record={record}
			/>
			<h3 className="lm-moe__heading">{t('전문가 사용률 · 부하 분산 방식별', 'Expert usage · by balancing method')}</h3>
			<p className="muted">{t('행은 레이어, 열은 전문가, 진할수록 많이 써요. 같은 전문가 수로 학습한 이전 학습도 같이 보여요.', 'Rows are layers, columns are experts; darker means used more. Earlier runs with the same expert count are shown too.')}</p>
			{mine.length + others.length
				? <div className="lm-moe__panels">{[...mine, ...others].map((panel) => <PanelView key={panel.key} panel={panel} />)}</div>
				: <p className="muted">{t('첫 진행 줄이 나오면 보여요.', 'Shown after the first progress line.')}</p>}
		</Card>
	);
}
