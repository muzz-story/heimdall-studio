import { type Color, color, Root } from '@amcharts/amcharts5';
import koKR from '@amcharts/amcharts5/locales/ko_KR';
import AnimatedTheme from '@amcharts/amcharts5/themes/Animated';
import ResponsiveTheme from '@amcharts/amcharts5/themes/ResponsiveMax';

import { lang } from '../i18n';
import { cssVar } from '../lib/cssVar';

/** tokens.css 색 변수를 amCharts 색으로 바꿔요. */
export function tokenColor(name: string): Color
{
	return color(cssVar(name));
}

/** 차트 바탕이에요: 글꼴 · 화면 언어 · 눈금선 · 글자색을 토큰으로 맞춰요. */
export function makeRoot(element: HTMLDivElement): Root
{
	const root = Root.new(element, { fontFamily: cssVar('--font-sans'), fontSize: 12 });
	root.setThemes([AnimatedTheme.new(root), ResponsiveTheme.new(root)]);
	if (lang === 'ko')
	{
		root.locale = koKR;
	}
	// 큰 수 줄임은 G 대신 B(billion)예요 (모델 크기 1.2B)
	root.numberFormatter.set('bigNumberPrefixes', [{ number: 1e6, suffix: 'M' }, { number: 1e9, suffix: 'B' }]);
	root.interfaceColors.setAll({
		grid: tokenColor('--color-border'),
		text: tokenColor('--color-text-tertiary'),
	});
	return root;
}
