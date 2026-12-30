import './LmBenchPage.css';

import { type ReactElement, useState } from 'react';

import { BarChart, type BarItem, ScatterChart, type ScatterGroup } from '@/shared/charts';
import { t } from '@/shared/i18n';
import { Card, ChipGroup, DataTable, Field, ToggleChip } from '@/shared/ui';

import type { SpecState } from '../hooks/useSpecs';
import {
	type Aliases,
	type BenchScore,
	type BoardBench,
	boardBenchmarks,
	boardGrid,
	lowerIsBetter,
	measured,
	type Ranked,
	rankBy,
} from '../model/bench';

/** 표에 같이 보여 줄 벤치마크 수예요 (고른 것 포함). 나머지는 고르기로 봐요. */
const COLUMNS = 6;
/** 칩으로 바로 고를 벤치마크 수예요 (점수가 있는 모델이 많은 것부터). 나머지는 목록에서 골라요. */
const CHIPS = 8;

type View = 'table' | 'bar' | 'size' | 'date';

const VIEWS: readonly [View, string][] = [
	['table', t('표', 'Table')],
	['bar', t('막대', 'Bars')],
	['size', t('크기 대비', 'vs size')],
	['date', t('공개일 대비', 'vs release')],
];

type Specs = ReadonlyMap<string, SpecState>;

const shortName = (model: string): string => model.split('/').pop() ?? model;
const authorOf = (model: string, specs: Specs): string =>
	specs.get(model)?.spec?.author ?? model.split('/')[0] ?? model;

/** 만든 곳마다 차트 색이에요 (이름 순으로 1 ~ 8, 9번째부터 다시 1). */
function authorColors(models: readonly string[], specs: Specs): Map<string, string>
{
	const authors = [...new Set(models.map((model) => authorOf(model, specs)))].sort();
	return new Map(authors.map((author, index) => [author, `--color-series-${(index % 8) + 1}`]));
}

const paramsText = (params: number | null | undefined): string =>
	(params ? `${(params / 1e9).toFixed(params < 1e10 ? 2 : 1)}B` : '—');

/** 점수예요. 출처 주소가 있으면 누르면 열리고, 이 PC 에서 잰 점수는 메모만 보여요. */
export function ScoreLink({ score }: { score: BenchScore }): ReactElement
{
	if (measured(score))
	{
		return <span title={score.note}>{score.score.toLocaleString()}</span>;
	}
	return (
		<a href={score.source} target="_blank" rel="noreferrer" title={score.note || score.source}>
			{score.score.toLocaleString()}
		</a>
	);
}

/** 점수 칸이에요. 누르면 출처가 열리고, 메모(shot · 설정)는 마우스를 올리면 보여요. */
function ScoreCell(
	{ score, strong }: { score: BenchScore | undefined; strong: boolean },
): ReactElement
{
	if (!score)
	{
		return <td className="data-table__num muted">—</td>;
	}
	return (
		<td className={`data-table__num${strong ? ' lm-board__picked' : ''}`}>
			<ScoreLink score={score} />
		</td>
	);
}

interface TableProps
{
	ranked: Ranked[];
	columns: BoardBench[];
	benchmark: string;
	grid: Map<string, Map<string, BenchScore>>;
	specs: Specs;
	onPick: (benchmark: string) => void;
}

/** 순위 표예요. 벤치마크 머리 칸을 누르면 그 점수로 다시 줄 세워요. */
function BoardTable({ ranked, columns, benchmark, grid, specs, onPick }: TableProps): ReactElement
{
	return (
		<div className="lm-board__table">
			<DataTable label={t('공개 모델 리더보드', 'Open model leaderboard')}>
				<thead>
					<tr>
						<th scope="col">#</th>
						<th scope="col">{t('모델', 'Model')}</th>
						<th scope="col">{t('만든 곳', 'Made by')}</th>
						<th scope="col" className="data-table__num">{t('파라미터', 'Params')}</th>
						<th scope="col">{t('공개일', 'Released')}</th>
						{columns.map(({ key, label }) => (
							<th
								key={key}
								scope="col"
								className="data-table__num"
								aria-sort={key === benchmark ? 'descending' : undefined}
							>
								<button
									type="button"
									className="lm-board__sort"
									aria-pressed={key === benchmark}
									title={label}
									onClick={() => onPick(key)}
								>
									{label}{key === benchmark ? ' ↓' : ''}
								</button>
							</th>
						))}
					</tr>
				</thead>
				<tbody>
					{ranked.map(({ model, rank }) =>
					{
						const spec = specs.get(model)?.spec;
						const medal = rank && rank <= 3 ? ` lm-board__rank--${rank}` : '';
						return (
							<tr key={model}>
								<td><span className={`lm-board__rank${medal}`}>{rank ?? '—'}</span></td>
								<td>
									<a className="mono" href={`https://huggingface.co/${model}`} target="_blank" rel="noreferrer">
										{shortName(model)}
									</a>
								</td>
								<td>{authorOf(model, specs)}</td>
								<td className="data-table__num">{paramsText(spec?.params)}</td>
								<td className="mono">{spec?.created?.slice(0, 7) ?? '—'}</td>
								{columns.map(({ key }) => (
									<ScoreCell
										key={key}
										score={grid.get(key)?.get(model)}
										strong={key === benchmark}
									/>
								))}
							</tr>
						);
					})}
				</tbody>
			</DataTable>
		</div>
	);
}

/** 막대 색이 무엇인지예요 (색만으로 알리지 않게 이름을 같이). */
function Legend({ colors }: { colors: Map<string, string> }): ReactElement
{
	return (
		<ul className="lm-board__legend">
			{[...colors].map(([author, color]) => (
				<li key={author}>
					<span className="lm-board__swatch" style={{ background: `var(${color})` }} />
					{author}
				</li>
			))}
		</ul>
	);
}

/** 점수가 있는 모델을 만든 곳별 점 묶음으로 모아요. x 값이 없는 모델은 빼요. */
function scatterGroups(
	ranked: Ranked[],
	colors: Map<string, string>,
	specs: Specs,
	x: (spec: SpecState['spec']) => number | null,
): ScatterGroup[]
{
	const groups = new Map<string, ScatterGroup>();
	for (const { model, score } of ranked)
	{
		const value = x(specs.get(model)?.spec ?? null);
		if (score && value)
		{
			const author = authorOf(model, specs);
			const color = colors.get(author) ?? '--color-series-1';
			const group = groups.get(author) ?? { name: author, color, points: [] };
			const point = { x: value, y: score.score, label: shortName(model) };
			groups.set(author, { ...group, points: [...group.points, point] });
		}
	}
	return [...groups.values()];
}

const paramsOf = (spec: SpecState['spec']): number | null => spec?.params ?? null;
const createdOf = (spec: SpecState['spec']): number | null => (spec?.created ? Date.parse(spec.created) : null);

interface ChartProps
{
	view: Exclude<View, 'table'>;
	ranked: Ranked[];
	label: string;
	specs: Specs;
	colors: Map<string, string>;
}

/** 고른 벤치마크의 차트예요: 막대 · 크기(로그) 대비 · 공개일 대비. */
function BoardChart({ view, ranked, label: name, specs, colors }: ChartProps): ReactElement
{
	const bars: BarItem[] = ranked.flatMap(({ model, score }) =>
	{
		const color = colors.get(authorOf(model, specs)) ?? '--color-series-1';
		return score ? [{ label: shortName(model), value: score.score, color }] : [];
	});
	const groups = scatterGroups(ranked, colors, specs, view === 'size' ? paramsOf : createdOf);
	const label = t(`${name} 점수 차트`, `${name} score chart`);
	if (view === 'bar')
	{
		const shown = new Set(bars.map((bar) => bar.color));
		const used = new Map([...colors].filter(([, color]) => shown.has(color)));
		return <><BarChart items={bars} format="#.#" label={label} /><Legend colors={used} /></>;
	}
	const x = view === 'size' ? 'log' : 'date';
	return <ScatterChart groups={groups} x={x} xFormat="#.#a" format="#.#" label={label} />;
}

interface BoardProps
{
	models: readonly string[];
	specs: Specs;
	scores: readonly BenchScore[];
}

interface PickerProps
{
	benchmarks: BoardBench[];
	benchmark: string;
	onPick: (key: string) => void;
}

/** 기준 벤치마크 고르기예요: 많이 쓰인 것은 칩으로, 전부는 목록으로. */
function BenchPicker({ benchmarks, benchmark, onPick }: PickerProps): ReactElement
{
	return (
		<>
			<ChipGroup label={t('기준 벤치마크', 'Ranked by')} showLabel>
				{benchmarks.slice(0, CHIPS).map(({ key, label, models }) => (
					<ToggleChip key={key} pressed={key === benchmark} onClick={() => onPick(key)}>
						{label} <span className="muted">{models}</span>
					</ToggleChip>
				))}
			</ChipGroup>
			<Field label={t(`모든 벤치마크 (${benchmarks.length})`, `All benchmarks (${benchmarks.length})`)}>
				<select value={benchmark} onChange={(event) => onPick(event.target.value)}>
					{benchmarks.map(({ key, label, models }) => (
						<option key={key} value={key}>{t(`${label} · 모델 ${models}개`, `${label} · ${models} models`)}</option>
					))}
				</select>
			</Field>
		</>
	);
}

interface BoardProps
{
	models: readonly string[];
	specs: Specs;
	scores: readonly BenchScore[];
	aliases: Aliases;
}

/** 공개 모델 리더보드예요: 기준 벤치마크로 순위 표 · 막대 · 크기 대비 · 공개일 대비 차트. */
export function BenchBoard({ models, specs, scores, aliases }: BoardProps): ReactElement
{
	const benchmarks = boardBenchmarks(scores, aliases);
	const [picked, setPicked] = useState('');
	const [view, setView] = useState<View>('table');
	const current = benchmarks.find(({ key }) => key === picked) ?? benchmarks[0];
	if (!current)
	{
		return (
			<Card title={t('리더보드', 'Leaderboard')}>
				<p className="muted">
					{t(
						'아직 점수가 없어요. 아래 "모델 카드에서 가져오기" 로 만든 곳이 적은 점수를 가져오거나 직접 적어요.',
						'No scores yet. Use "Import from the model card" below for the scores the maker published, or type them in.',
					)}
				</p>
			</Card>
		);
	}
	const grid = boardGrid(scores, aliases);
	const lower = lowerIsBetter(current.label);
	const ranked = rankBy(models, grid, current.key, lower);
	const colors = authorColors(models, specs);
	const others = benchmarks.filter(({ key }) => key !== current.key);
	const columns = [current, ...others].slice(0, COLUMNS);
	return (
		<Card title={t('리더보드', 'Leaderboard')}>
			<div className="lm-board__controls">
				<BenchPicker benchmarks={benchmarks} benchmark={current.key} onPick={setPicked} />
				<ChipGroup label={t('보기', 'View')} showLabel>
					{VIEWS.map(([key, name]) => (
						<ToggleChip key={key} pressed={view === key} onClick={() => setView(key)}>
							{name}
						</ToggleChip>
					))}
				</ChipGroup>
			</div>
			{view === 'table'
				? (
					<BoardTable
						ranked={ranked}
						columns={columns}
						benchmark={current.key}
						grid={grid}
						specs={specs}
						onPick={setPicked}
					/>
				)
				: (
					<BoardChart
						view={view}
						ranked={ranked}
						label={current.label}
						specs={specs}
						colors={colors}
					/>
				)}
			<p className="muted">
				{t(
					'칩 옆 숫자는 점수가 있는 모델 수예요. 점수를 누르면 출처가 열려요. 같은 이름이어도 shot 수 · 설정이 다르면 메모(마우스를 올리면 보여요)를 보고 견줘요. 공개일은 Hugging Face 에 올린 날이에요.',
					'The number on a chip is how many models have that score. Click a score to open its source. Even under one name, different shots or settings change scores; hover to see the note. Release is the day it went up on Hugging Face.',
				)}
				{lower && t(' 이 벤치마크는 낮을수록 좋아서 작은 점수가 1등이에요.', ' Lower is better on this benchmark, so the smallest score ranks first.')}
			</p>
		</Card>
	);
}
