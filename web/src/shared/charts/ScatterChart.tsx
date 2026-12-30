import './LineChart.css';

import { Bullet, Circle, Label, Legend, p50, p100, Tooltip } from '@amcharts/amcharts5';
import {
	type AxisRenderer,
	AxisRendererX,
	AxisRendererY,
	type DateAxis,
	DateAxis as DateAxisClass,
	LineSeries,
	ValueAxis,
	XYChart,
} from '@amcharts/amcharts5/xy';
import { type ReactElement, useEffect, useRef } from 'react';

import { makeRoot, tokenColor } from './root';

export interface ScatterPoint
{
	/** x 값 (date 면 밀리초 시각). */
	x: number;
	y: number;
	/** 점에 마우스를 올리면 보이는 이름. */
	label: string;
}

/** 같은 색으로 그릴 점 묶음이에요 (예: 만든 곳 하나). */
export interface ScatterGroup
{
	name: string;
	/** tokens.css 변수 이름. */
	color: string;
	points: readonly ScatterPoint[];
}

export interface ScatterChartProps
{
	/** 바뀌면 차트를 새로 그려요. */
	groups: readonly ScatterGroup[];
	/** x 축: log = 크기처럼 몇 배씩 차이 나는 값, date = 날짜. */
	x: 'log' | 'date';
	/** x 값을 보여 줄 형식 ('#.#a' 처럼). date 면 쓰지 않아요. */
	xFormat: string;
	/** amCharts 숫자 형식 (y). */
	format: string;
	label: string;
}

type Axis = ValueAxis<AxisRenderer> | DateAxis<AxisRenderer>;

const MONTH = 30 * 24 * 3600 * 1000;

/** 첫 자리만 남겨 내리거나 올린 값이에요 (258M → 200M, 1.7B → 2B). 눈금이 둥근 수에서 시작해요. */
function round1(value: number, up: boolean): number
{
	const unit = 10 ** Math.floor(Math.log10(value));
	return (up ? Math.ceil(value / unit) : Math.floor(value / unit)) * unit;
}

/** x 축 범위예요: 끝에 있는 점의 이름표가 잘리지 않게 양끝에 여유를 둬요 (log 는 1.4배, 날짜는 한 달 이상). */
function xRange(groups: readonly ScatterGroup[], x: 'log' | 'date'): { min?: number; max?: number }
{
	const values = groups.flatMap((group) => group.points.map((point) => point.x));
	if (values.length === 0)
	{
		return {};
	}
	const low = Math.min(...values);
	const high = Math.max(...values);
	if (x === 'log')
	{
		return { min: round1(low / 1.4, false), max: round1(high * 1.4, true) };
	}
	const pad = Math.max((high - low) * 0.1, MONTH);
	return { min: low - pad, max: high + pad };
}

/** amCharts 로 그린 점 그래프예요. 묶음마다 색과 범례가 있어요. */
export function ScatterChart({ groups, x, xFormat, format, label }: ScatterChartProps): ReactElement
{
	const box = useRef<HTMLDivElement>(null);
	useEffect(() =>
	{
		if (!box.current)
		{
			return undefined;
		}
		const root = makeRoot(box.current);
		const chart = root.container.children.push(XYChart.new(root, {
			panX: false, panY: false, wheelX: 'none', wheelY: 'none', paddingLeft: 0, paddingRight: 0,
			// 끝에 있는 점의 이름표가 그림 칸 밖으로 조금 나가도 보이게
			maskContent: false, layout: root.verticalLayout,
		}));
		const room = { ...xRange(groups, x), strictMinMax: true };
		const renderer = AxisRendererX.new(root, { minGridDistance: 70 });
		const xAxis: Axis = chart.xAxes.push(x === 'date'
			? DateAxisClass.new(root, {
				...room, baseInterval: { timeUnit: 'day', count: 1 }, renderer,
			})
			: ValueAxis.new(root, { ...room, logarithmic: true, numberFormat: xFormat, renderer }));
		const yAxis = chart.yAxes.push(ValueAxis.new(root, {
			extraMin: 0.05, extraMax: 0.1, numberFormat: format,
			renderer: AxisRendererY.new(root, {}),
		}));
		const xText = x === 'date' ? "{valueX.formatDate('yyyy-MM')}" : `{valueX.formatNumber('${xFormat}')}`;
		for (const group of groups)
		{
			const fill = tokenColor(group.color);
			const series = chart.series.push(LineSeries.new(root, {
				name: group.name, xAxis, yAxis, valueXField: 'x', valueYField: 'y', stroke: fill, fill,
				tooltip: Tooltip.new(root, { labelText: `{label} · ${xText} · {valueY.formatNumber('${format}')}` }),
			}));
			series.strokes.template.set('visible', false);
			series.bullets.push((bulletRoot) => Bullet.new(bulletRoot, {
				sprite: Circle.new(bulletRoot, { radius: 6, fill, tooltipText: series.get('tooltip')?.get('labelText') }),
			}));
			// 점 옆에 모델 이름을 적어요 (색만으로 알리지 않게)
			series.bullets.push((bulletRoot) => Bullet.new(bulletRoot, {
				sprite: Label.new(bulletRoot, {
					text: '{label}', populateText: true, centerX: p50, centerY: p100, dy: -8, fontSize: 11,
				}),
			}));
			series.data.setAll([...group.points]);
		}
		const legend = chart.children.unshift(Legend.new(root, { paddingBottom: 12 }));
		legend.data.setAll(chart.series.values);
		return () => root.dispose();
	}, [groups, x, xFormat, format]);
	return (
		<figure className="line-chart">
			<figcaption className="sr-only">{label}</figcaption>
			<div ref={box} className="line-chart__plot line-chart__plot--tall" />
		</figure>
	);
}
