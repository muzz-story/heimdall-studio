import { type ReactElement, useState } from 'react';

import { useEnv } from '@/domains/environment';
import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Badge, Button, Field, type Tone } from '@/shared/ui';

import { formatDuration } from '@/shared/lib/format';

import { createLmExperiment, fetchLmSources, trainLm } from '../api/lmApi';
import { fetchRuns } from '../api/storeApi';
import { useFetched } from '../hooks/useFetched';
import {
	effectiveBatch,
	estimateSeconds,
	estimateVram,
	type Fit,
	FIT_LABEL,
	fitOf,
	kindOf,
	lengthText,
	type Method,
	missing,
	paceOf,
	type Recipe,
	rolloutVram,
	toConfig,
	totalSteps,
	withMethod,
} from '../model/recipe';
import { evalBeside } from '../model/train';

const FIT_TONE: Readonly<Record<Fit, Tone>> = { ok: 'success', tight: 'warning', no: 'warning' };

/** 이 PC 첫 GPU 의 VRAM(GB)이에요. 모르면 undefined. */
export function useVram(): number | undefined
{
	return useEnv().env?.gpus[0]?.vram_gb;
}

interface VramProps
{
	vram: number | undefined;
}

interface RecipeProps
{
	recipe: Recipe;
}

/** 이 GPU 에서 돌릴 수 있는지 배지예요. */
export function FitBadge({ need, vram }: VramProps & { need: number }): ReactElement | null
{
	const fit = fitOf(need, vram);
	return fit && <Badge tone={FIT_TONE[fit]}>{FIT_LABEL[fit]}</Badge>;
}

/** 학습 방식 카드에 보일 설명이에요. */
const METHODS: readonly { id: Method; name: string; badge: string; does: string }[] = [
	{
		id: 'qlora',
		name: 'QLoRA 4bit',
		badge: t('추천', 'Recommended'),
		does: t('모델을 4bit 로 줄여 올리고 작은 어댑터만 학습해요. 8GB 에서 가장 여유 있어요.', 'Loads the model in 4-bit and trains a small adapter. Most room on 8GB.'),
	},
	{
		id: 'lora',
		name: 'LoRA 16bit',
		badge: t('메모리 더 씀', 'More memory'),
		does: t('모델은 16bit 그대로 두고 어댑터만 학습해요. 품질이 조금 낫지만 메모리를 더 써요.', 'Keeps the model in 16-bit and trains an adapter. Slightly better, more memory.'),
	},
	{
		id: 'full',
		name: t('전체 파인튜닝', 'Full fine-tuning'),
		badge: t('메모리 가장 많이', 'Most memory'),
		does: t('어댑터 없이 모든 가중치를 32bit 로 고쳐요. 8GB 에서는 0.5B 안팎까지만 돼요.', 'Updates every weight in 32-bit, no adapter. Around 0.5B max on 8GB.'),
	},
	{
		id: 'scratch',
		name: t('처음부터 학습 (from scratch)', 'From scratch'),
		badge: t('학습용', 'For learning'),
		does: t('빈 모델에서 시작해 토크나이저 · 사전학습까지 작은 GPT 를 직접 학습해요 (흔히 "from scratch" 라고 불러요). 모델이 말을 배우는 과정을 볼 수 있어요.', 'Starts from an empty model and trains a small GPT yourself, tokenizer and pretraining included. Watch a model learn language.'),
	},
];

/** 학습 방식 고르기예요 (3단계 · 빠른 시작). */
export function MethodCards(
	{ recipe, onChange }: RecipeProps & { onChange: (recipe: Recipe) => void },
): ReactElement
{
	return (
		<div className="lm-steps__methods" role="radiogroup" aria-label={t('학습 방식', 'Training method')}>
			{METHODS.map((method) => (
				<button
					key={method.id}
					type="button"
					role="radio"
					aria-checked={recipe.method === method.id}
					className={`lm-steps__method${recipe.method === method.id ? ' lm-steps__method--on' : ''}`}
					onClick={() => onChange(withMethod(recipe, method.id))}
				>
					<span className="lm-steps__method-name">{method.name} <Badge tone="neutral">{method.badge}</Badge></span>
					<span className="lm-steps__method-does">{method.does}</span>
				</button>
			))}
		</div>
	);
}

/** 레시피 흐름의 칸 하나예요: 이름 · 설명 · 사람이 하는 단계인지. */
export type FlowNode = readonly [string, string, boolean];

/** 2단계 레시피 흐름이에요 (주황 칸은 사람이 하는 단계). */
export function RecipeFlow({ nodes }: { nodes: readonly FlowNode[] }): ReactElement
{
	return (
		<ol className="lm-recipe__flow" aria-label={t('레시피 흐름', 'Recipe flow')}>
			{nodes.map(([name, sub, human], index) => (
				<li key={name} className={`lm-recipe__node${human ? ' lm-recipe__node--human' : ''}`}>
					<span className="mono muted">{String(index + 1).padStart(2, '0')}</span>
					<strong>{name}</strong>
					<span className="muted">{sub}</span>
				</li>
			))}
		</ol>
	);
}

/** 초안 요약 한 줄이에요 (3 · 4 · 5단계 위). */
export function RecipeSummary({ recipe }: RecipeProps): ReactElement
{
	const scratch = recipe.method === 'scratch';
	const what = scratch ? t(`처음부터 · ${recipe.preset}`, `From scratch · ${recipe.preset}`) : `${recipe.method.toUpperCase()} · ${recipe.base}`;
	const data = (scratch ? recipe.dataset : recipe.train) || t('데이터 안 고름', 'no data yet');
	const length = lengthText(recipe);
	const gap = missing(recipe);
	return (
		<div className="lm-steps__summary">
			<span className="muted">{t('지금 초안', 'Current draft')}</span>
			<span className="mono">{what}</span>
			<span className="mono">{data}</span>
			<span className="mono">{length}</span>
			{gap ? <Badge tone="warning">{gap}</Badge> : <Badge tone="success">{t('학습 준비됨', 'Ready to train')}</Badge>}
		</div>
	);
}

/** [주소, 글] 이에요. */
type Link = [string, string];

/** 앞뒤 단계로 가는 링크예요. */
export function StepNav({ prev, next }: { prev?: Link; next?: Link }): ReactElement
{
	return (
		<nav className="lm-steps__nav" aria-label={t('단계 이동', 'Step navigation')}>
			{prev ? <a href={prev[0]}>← {prev[1]}</a> : <span />}
			{next && <a href={next[0]}>{next[1]} →</a>}
		</nav>
	);
}

/** 예상 시간 글이에요. 같은 베이스 · 방식으로 학습한 적이 없거나 길이를 모르면 그 이유예요. */
function timeText(recipe: Recipe, pace: number | null): string
{
	const seconds = estimateSeconds(recipe, pace);
	if (seconds !== null)
	{
		return t(`약 ${formatDuration(seconds)}`, `about ${formatDuration(seconds)}`);
	}
	if (!pace)
	{
		return t('[같은 모델 · 방식으로 한 번 학습하면 그 속도로 계산]', '[known after one run with this model and method]');
	}
	return t('[4단계에서 살펴보면 계산]', '[known after step 4 check]');
}

/** 한 스텝에 보는 양이에요. GRPO 는 문제 수 × 문제마다 답 수예요. */
function batchText(recipe: Recipe): string
{
	if (recipe.objective === 'grpo' && recipe.method !== 'scratch')
	{
		const answers = recipe.grad_accum * recipe.group;
		return t(`문제 ${recipe.grad_accum} × 답 ${recipe.group} = ${answers}`, `${recipe.grad_accum} problems × ${recipe.group} answers = ${answers}`);
	}
	return `${recipe.batch_size} × ${recipe.grad_accum} = ${effectiveBatch(recipe)}`;
}

/** 예상 VRAM · 스텝 · 실질 배치 · 시간이에요. */
export function Estimates({ recipe, vram }: RecipeProps & VramProps): ReactElement
{
	const rollout = rolloutVram(recipe, vram);
	const need = estimateVram(recipe) + rollout;
	const steps = totalSteps(recipe);
	const runs = useFetched(fetchRuns);
	const pace = paceOf(recipe, runs.data ?? []);
	return (
		<dl className="lm-steps__estimates">
			<div>
				<dt>{t('예상 VRAM', 'Estimated VRAM')}</dt>
				<dd className="mono">{need.toFixed(1)}{vram ? ` / ${vram.toFixed(1)}` : ''} GB <FitBadge need={need} vram={vram} /></dd>
				{rollout > 0 && (
					<dd className="muted">{t(`vLLM 몫 ${rollout.toFixed(1)}GB 포함`, `Includes ${rollout.toFixed(1)}GB for vLLM`)}</dd>
				)}
			</div>
			<div>
				<dt>{t('전체 스텝', 'Total steps')}</dt>
				<dd className="mono">{steps?.toLocaleString() ?? t('[4단계에서 살펴보면 계산]', '[known after step 4 check]')}</dd>
			</div>
			<div>
				<dt>{t('실질 배치', 'Effective batch')}</dt>
				<dd className="mono">{batchText(recipe)}</dd>
			</div>
			<div>
				<dt>{t('예상 시간', 'Estimated time')}</dt>
				<dd className="mono" title={pace ? t(`지난 학습 속도 ${pace.toLocaleString()} 토큰/초`, `Past speed ${pace.toLocaleString()} tokens/s`) : undefined}>{timeText(recipe, pace)}</dd>
			</div>
		</dl>
	);
}

/** 설정 저장 · 학습 시작 단추예요. 만든 뒤 6단계 학습 화면으로 가요. */
export function StartButtons({ recipe }: RecipeProps): ReactElement
{
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState('');
	const gap = missing(recipe);
	const make = async (train: boolean): Promise<void> =>
	{
		setBusy(true);
		setError('');
		try
		{
			const id = await createLmExperiment(kindOf(recipe), toConfig(recipe), recipe.note);
			if (train)
			{
				await trainLm(id, false);
			}
			window.location.hash = `#/lm/train/${id}`;
		}
		catch (reason)
		{
			setError(errorText(reason));
			setBusy(false);
		}
	};
	return (
		<div className="lm-steps__start">
			{error && <Alert>{error}</Alert>}
			{gap && <p className="muted">{gap}</p>}
			<div className="lm-chat__actions">
				<Button disabled={busy || Boolean(gap)} onClick={() => void make(false)}>{t('설정 저장', 'Save settings')}</Button>
				<Button variant="primary" disabled={busy || Boolean(gap)} onClick={() => void make(true)}>{t('학습 시작', 'Start training')}</Button>
			</div>
		</div>
	);
}

interface PathPickProps
{
	value: string;
	paths: readonly string[];
	onPick: (path: string) => void;
	/** 안 고른 칸의 글. 없으면 빈 칸을 두지 않아요. */
	none?: string;
}

/** 경로 하나 고르기예요 (데이터 폴더 기준). */
export function PathPick({ value, paths, onPick, none }: PathPickProps): ReactElement
{
	const shown = paths.includes(value) || !value ? paths : [value, ...paths];
	return (
		<select className="mono" value={value} onChange={(event) => onPick(event.target.value)}>
			{none !== undefined && <option value="">{none}</option>}
			{shown.map((path) => <option key={path} value={path}>{path}</option>)}
		</select>
	);
}

const DATA_WORDS = {
	scratch: {
		label: t('토큰 데이터셋 (lm/datasets/)', 'Token dataset (lm/datasets/)'),
		empty: t('토큰 데이터셋이 없어요. heimdall-lm tokenizer · dataset 으로 만들어요.', 'No token dataset yet. Make one with heimdall-lm tokenizer · dataset.'),
	},
	sft: {
		label: t('학습 대화 (lm/sft/ 의 jsonl)', 'Training chats (jsonl in lm/sft/)'),
		empty: t('학습 대화가 없어요. 4단계에서 원본을 올려 만들어요.', 'No training chats yet. Upload a raw file in step 4.'),
	},
	dpo: {
		label: t('선호 쌍 (lm/dpo/ 의 jsonl)', 'Preference pairs (jsonl in lm/dpo/)'),
		empty: t('선호 쌍이 없어요. 7단계 블라인드 투표에서 모아 내보내요.', 'No preference pairs yet. Collect them in step 7 blind votes and export.'),
	},
	grpo: {
		label: t('문제 (lm/grpo/ 의 jsonl)', 'Problems (jsonl in lm/grpo/)'),
		empty: t('문제가 없어요. 4단계 "예시 문제 만들기" 로 만들거나 lm/grpo/ 에 jsonl 을 둬요.', 'No problems yet. Use "Make sample problems" in step 4 or put a jsonl in lm/grpo/.'),
	},
};
// 자기 개선은 GRPO 와 같은 문제 파일로, 자기 대국 · 자기 보상은 SFT 와 같은 대화 파일로 배워요
const PROBLEM_WORDS = {
	...DATA_WORDS, rest: DATA_WORDS.grpo, spin: DATA_WORDS.sft, self_reward: DATA_WORDS.sft,
};

/** 학습 데이터 고르기예요: SFT 는 대화 (옆 eval.jsonl 을 평가로), 처음부터 학습은 토큰 데이터셋. */
export function DataPick(
	{ recipe, change }: RecipeProps & { change: (values: Partial<Recipe>) => void },
): ReactElement
{
	const sources = useFetched(fetchLmSources);
	const { datasets = [], chats = [], pairs = [], problems = [] } = sources.data ?? {};
	// 평가 파일은 학습 파일을 고르면 옆 eval.jsonl 이 같이 골라져요
	const byObjective = {
		sft: chats, dpo: pairs, grpo: problems, rest: problems, spin: chats, self_reward: chats,
	};
	const files = byObjective[recipe.objective];
	const kind = recipe.method === 'scratch'
		? {
			...DATA_WORDS.scratch,
			list: datasets,
			value: recipe.dataset,
			pick: (path: string) => change({ dataset: path }),
		}
		: {
			...PROBLEM_WORDS[recipe.objective],
			list: files.filter((path) => !path.endsWith('/eval.jsonl')),
			value: recipe.train,
			pick: (path: string) =>
				change({ train: path, eval: evalBeside(path, files), count: null }),
		};
	const empty = sources.data && kind.list.length === 0;
	return (
		<>
			{sources.error && <Alert>{sources.error}</Alert>}
			<Field label={kind.label} hint={empty ? kind.empty : undefined}>
				<PathPick value={kind.value} paths={kind.list} onPick={kind.pick} none={t('고르기', 'Pick one')} />
			</Field>
		</>
	);
}
