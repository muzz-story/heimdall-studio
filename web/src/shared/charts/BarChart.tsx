import './LineChart.css';

import { Tooltip } from '@amcharts/amcharts5';
import { AxisRendererX, AxisRendererY, CategoryAxis, ColumnSeries, ValueAxis, XYChart } from '@amcharts/amcharts5/xy';
import { type ReactElement, useEffect, useRef } from 'react';

import { makeRoot, tokenColor } from './root';

/** 막대 하나예요. */
export interface BarItem
{
	label: string;
	value: number;
	/** 색을 정하는 tokens.css 변수 이름 ('--color-series-1'). */
	color: string;
}

export interface BarChartProps
{
	/** 그릴 막대들 (준 순서대로). 바뀌면 차트를 새로 그려요. */
	items: readonly BarItem[];
	/** amCharts 숫자 형식 ('#.0'). */
	format: string;
	/** 화면 읽기 프로그램이 읽는 차트 설명. */
	label: string;
}

/** amCharts 로 그린 세로 막대 그래프예요. 막대마다 색이 달라요 (예: 만든 곳별). */
export function BarChart({ items, format, label }: BarChartProps): ReactElement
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
		}));
		const xRenderer = AxisRendererX.new(root, { minGridDistance: 10 });
		// 이름이 길어서 비스듬히 눕혀요
		xRenderer.labels.template.setAll({
			rotation: -40, centerY: 0, centerX: 1, oversizedBehavior: 'truncate', maxWidth: 140,
		});
		const xAxis = chart.xAxes.push(CategoryAxis.new(root, {
			categoryField: 'label', renderer: xRenderer,
		}));
		const yAxis = chart.yAxes.push(ValueAxis.new(root, {
			min: 0, numberFormat: format, renderer: AxisRendererY.new(root, {}),
		}));
		const series = chart.series.push(ColumnSeries.new(root, {
			xAxis, yAxis, valueYField: 'value', categoryXField: 'label',
			tooltip: Tooltip.new(root, { labelText: `{categoryX} {valueY.formatNumber('${format}')}` }),
		}));
		series.columns.template.setAll({
			cornerRadiusTL: 4, cornerRadiusTR: 4, strokeOpacity: 0, width: 28,
		});
		series.columns.template.adapters.add('fill', (fill, target) =>
		{
			const item = target.dataItem?.dataContext as BarItem | undefined;
			return item ? tokenColor(item.color) : fill;
		});
		xAxis.data.setAll([...items]);
		series.data.setAll([...items]);
		return () => root.dispose();
	}, [items, format]);
	return (
		<figure className="line-chart">
			<figcaption className="sr-only">{label}</figcaption>
			<div ref={box} className="line-chart__plot line-chart__plot--tall" />
		</figure>
	);
}
