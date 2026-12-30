// 학습 기록 화면의 순수 규칙이에요: 겹쳐 볼 run 고르기 · 표 내려받기.

import type { LmRunRow } from '../api/storeApi';

/** 겹쳐 볼 수 있는 최대 run 수 · 선 색이에요 (tokens.css 변수). */
export const RUN_COLORS: readonly string[] = ['--color-primary', '--color-warning', '--color-success', '--color-dev', '--color-neutral'];

export function runKey(row: Pick<LmRunRow, 'experiment' | 'seed'>): string
{
	return `${row.experiment}-${row.seed}`;
}

/** 고른 목록에 넣거나 빼요. 다 찼으면 넣지 않아요. */
export function toggle(chosen: readonly string[], key: string): string[]
{
	if (chosen.includes(key))
	{
		return chosen.filter((item) => item !== key);
	}
	return chosen.length < RUN_COLORS.length ? [...chosen, key] : [...chosen];
}

/** run 이 쓴 데이터예요 (SFT 는 학습 대화, 처음부터 학습은 토큰 데이터셋). */
export function dataOf(row: LmRunRow): string
{
	return String(row.config.train ?? row.config.dataset ?? '');
}

/** 표를 CSV 로 만들어요. 쉼표 · 따옴표 · 줄바꿈이 있는 칸은 따옴표로 감싸요. */
export function toCsv(rows: readonly LmRunRow[]): string
{
	const cell = (value: unknown): string =>
	{
		const text = value === null || value === undefined ? '' : String(value);
		return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
	};
	const head = ['experiment', 'seed', 'kind', 'status', 'base', 'data', 'loss', 'val_loss', 'steps', 'note', 'created'];
	const body = rows.map((row) => [
		row.experiment, row.seed, row.kind, row.status,
		row.config.base ?? row.config.preset, dataOf(row),
		row.loss, row.val_loss, row.steps, row.note, row.created,
	].map(cell).join(','));
	return [head.join(','), ...body].join('\n');
}
