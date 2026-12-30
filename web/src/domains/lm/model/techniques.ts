// 기법 라이브러리예요: 학습 코어의 기법 카드(techniques/*.yaml)와, 카드의 스위치를 초안 · 지난 학습에 맞춰 보는 규칙.

import { t } from '@/shared/i18n';

import type { LmRunRow } from '../api/storeApi';
import { ARCH_PRESETS, DEFAULT_MOE, gqaHeads, type Moe, type Recipe, withMethod } from './recipe';

export interface Bilingual
{
	ko: string;
	en: string;
}

export type TechniqueGroup = 'arch' | 'moe' | 'train' | 'post';

/** 기법 카드 하나예요 (GET /api/lm/techniques). switch 가 없으면 설명 카드만 있어요. */
export interface Technique
{
	id: string;
	name: string;
	group: TechniqueGroup;
	paper: string;
	url: string;
	preset: string | null;
	/** ok = 8GB 에서 돼요, small = 0.6B 안팎까지만. */
	fits: 'ok' | 'small';
	/** 켜는 자리: `model.rope` 는 켜기, `optimizer=muon` 은 그 값으로 바꾸기. */
	switch: string | null;
	title: Bilingual;
	idea: Bilingual;
	metric: Bilingual;
	cautions: Bilingual[];
	/** 내가 라이브러리에 더한 카드예요 (데이터 폴더, 스위치 없음). */
	mine?: boolean;
}

export const GROUPS: readonly [TechniqueGroup, string][] = [
	['arch', t('모델 구조', 'Model structure')],
	['moe', 'MoE'],
	['train', t('학습', 'Training')],
	['post', t('사후학습', 'Post-training')],
];

/** 지금 화면 언어로 고른 글이에요. */
export function say(text: Bilingual): string
{
	return t(text.ko, text.en);
}

/** 프리셋이 켜 두는 옵티마이저 · 스케줄이에요 (학습 코어 PRESETS 와 같아요). */
const PRESET_TRAINING = {
	gpt2: { optimizer: 'adamw', schedule: 'cosine' },
	modern: { optimizer: 'muon', schedule: 'wsd' },
} as const;

/** 처음부터 학습 config 에 프리셋을 깔아요. 적은 값이 프리셋보다 먼저예요 (학습 코어와 같아요). */
function resolved(config: Record<string, unknown>): Record<string, unknown>
{
	const preset = config.preset === 'gpt2' ? 'gpt2' : 'modern';
	const model = (config.model ?? {}) as Record<string, unknown>;
	return { ...PRESET_TRAINING[preset], ...config, model: { ...ARCH_PRESETS[preset], ...model } };
}

function at(values: Record<string, unknown>, path: string): unknown
{
	return path.split('.').reduce<unknown>(
		(node, key) => (node && typeof node === 'object' ? (node as Record<string, unknown>)[key] : undefined),
		values,
	);
}

/** 처음부터 학습 config 에서 이 스위치가 켜져 있는지예요. */
export function isOn(config: Record<string, unknown>, switchPath: string): boolean
{
	const [path = '', value] = switchPath.split('=');
	const found = at(resolved(config), path);
	return value === undefined ? Boolean(found) : found === value;
}

/** 초안에서 이 스위치를 켜요. SFT 초안이면 처음부터 학습으로 바꿔요 (기법은 처음부터 학습에만 있어요). */
export function turnOn(recipe: Recipe, switchPath: string): Recipe
{
	const base = recipe.method === 'scratch' ? recipe : withMethod(recipe, 'scratch');
	const [path = '', value] = switchPath.split('=');
	if (path === 'optimizer' || path === 'schedule')
	{
		return { ...base, [path]: value };
	}
	const key = path.replace(/^model\./, '');
	const moe = base.arch.moe ?? DEFAULT_MOE;
	const changes: Record<string, Partial<Recipe['arch']>> = {
		'moe': { moe },
		'moe.balance': { moe: { ...moe, balance: value as Moe['balance'] } },
		'kv_heads': { kv_heads: gqaHeads(base.arch.heads) },
		'mla': { mla: { latent: null } },
	};
	// `model.gated_attention=element` 처럼 값이 있으면 그 값을 넣어요
	return { ...base, arch: { ...base.arch, ...(changes[key] ?? { [key]: value ?? true }) } };
}

/** 끝난 처음부터 학습을 이 기법을 켠 것 · 끈 것으로 나눠요 (검증 손실이 낮은 순). */
export function triedRuns(runs: LmRunRow[], switchPath: string): { on: LmRunRow[]; off: LmRunRow[] }
{
	const done = runs
		.filter((run) => run.kind === 'pretrain' && run.status === 'done' && run.val_loss !== null)
		.sort((left, right) => (left.val_loss ?? 0) - (right.val_loss ?? 0));
	return {
		on: done.filter((run) => isOn(run.config, switchPath)),
		off: done.filter((run) => !isOn(run.config, switchPath)),
	};
}

/** 검색어 · 묶음에 맞는 카드예요. 이름 · 요약 · 논문을 두 언어로 찾아요. */
export function findTechniques(
	cards: Technique[],
	query: string,
	group: TechniqueGroup | null,
): Technique[]
{
	const words = query.trim().toLowerCase();
	return cards.filter((card) =>
	{
		const text = [card.name, card.paper, card.title.ko, card.title.en].join(' ').toLowerCase();
		return (group === null || card.group === group) && text.includes(words);
	});
}
