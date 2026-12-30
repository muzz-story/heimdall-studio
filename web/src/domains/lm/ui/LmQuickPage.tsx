import './LmSteps.css';

import { type ReactElement, useState } from 'react';

import { t } from '@/shared/i18n';
import { Badge, Card, Field, PageHeader } from '@/shared/ui';

import { useRecipe } from '../hooks/useRecipe';
import {
	CATALOG, DEFAULT_RECIPE, inRounds, isVision, type Recipe, solvesProblems, withMethod,
	withObjective,
} from '../model/recipe';
import { GrpoProblemsCard } from './GrpoProblemsCard';
import { NumberField } from './NumberField';
import { DataPick, Estimates, PathPick, StartButtons, useVram } from './RecipeParts';

interface Preset
{
	id: string;
	name: string;
	does: string;
	/** 누르면 초안을 이 값으로 바꿔요. */
	recipe: () => Recipe;
	/** 지금 초안이 이 프리셋 모양인지예요. */
	on: (recipe: Recipe) => boolean;
	badge: string;
}

const VLM_BASE = 'Qwen/Qwen3-VL-2B-Instruct';

/** 공개 모델을 다듬는 초안인지예요 (처음부터 학습이 아니고, 학습 단계 · 이미지 모델이 맞는지). */
function tunes(recipe: Recipe, objective: Recipe['objective'], vision: boolean): boolean
{
	return recipe.method !== 'scratch' && recipe.objective === objective && isVision(recipe) === vision;
}

const PRESETS: readonly Preset[] = [
	{
		id: 'sft',
		name: t('SFT 챗봇', 'SFT chatbot'),
		does: t('Qwen3-0.6B 에 내 대화를 QLoRA 로 가르쳐요. 8GB 에서 20분 안팎.', 'Teach Qwen3-0.6B your chats with QLoRA. About 20 minutes on 8GB.'),
		recipe: () => ({ ...DEFAULT_RECIPE }),
		on: (recipe) => tunes(recipe, 'sft', false),
		badge: t('추천', 'Recommended'),
	},
	{
		id: 'scratch',
		name: t('작은 GPT 처음부터 (from scratch)', 'Small GPT from scratch'),
		does: t('6층 · 384폭 Modern GPT 를 토큰 데이터셋으로 사전학습해요.', 'Pretrain a 6-layer, 384-wide Modern GPT on a token dataset.'),
		recipe: () => withMethod({ ...DEFAULT_RECIPE }, 'scratch'),
		on: (recipe) => recipe.method === 'scratch',
		badge: t('학습용', 'For learning'),
	},
	{
		id: 'vlm',
		name: t('이미지 보는 모델 (VLM)', 'Vision model (VLM)'),
		does: t('Qwen3-VL-2B 에 이미지 + 글 대화를 QLoRA 로 가르쳐요. 비전 인코더는 얼려요.', 'Teach Qwen3-VL-2B image + text chats with QLoRA. The vision encoder stays frozen.'),
		recipe: () => ({ ...DEFAULT_RECIPE, base: VLM_BASE }),
		on: (recipe) => tunes(recipe, 'sft', true),
		badge: t('이미지', 'Images'),
	},
	{
		id: 'grpo',
		name: 'GRPO',
		does: t('정답이 있는 문제로 답을 여러 개 써 보고 맞은 쪽으로 배워요 (추론). 아래에서 예시 문제를 만들 수 있어요.', 'Write several answers to problems with known answers and learn toward the right ones (reasoning). Sample problems below.'),
		recipe: () => withObjective({ ...DEFAULT_RECIPE }, 'grpo'),
		on: (recipe) => recipe.method !== 'scratch' && recipe.objective === 'grpo',
		badge: t('추론', 'Reasoning'),
	},
	{
		id: 'rest',
		name: t('자기 개선 (ReST-EM)', 'Self-improve (ReST-EM)'),
		does: t('바퀴마다 스스로 문제를 풀고 맞은 답만 골라 다시 배워요. GRPO 와 같은 문제 파일을 써요.', 'Each round it solves problems itself and learns again from its right answers. Uses the same problem files as GRPO.'),
		recipe: () => withObjective({ ...DEFAULT_RECIPE }, 'rest'),
		on: (recipe) => recipe.method !== 'scratch' && recipe.objective === 'rest',
		badge: t('자기 개선', 'Self-improve'),
	},
	{
		id: 'spin',
		name: t('자기 대국 (SPIN)', 'Self-play (SPIN)'),
		does: t('바퀴마다 내 대화의 사람 답과 지난 바퀴 모델의 답을 쌍으로 DPO 해요. SFT 와 같은 대화 파일을 써요.', 'Each round runs DPO with your chats\' human answers against the last round\'s model answers. Uses the same chat files as SFT.'),
		recipe: () => withObjective({ ...DEFAULT_RECIPE }, 'spin'),
		on: (recipe) => recipe.method !== 'scratch' && recipe.objective === 'spin',
		badge: t('자기 대국', 'Self-play'),
	},
	{
		id: 'self_reward',
		name: t('자기 보상 (Self-Rewarding)', 'Self-rewarding'),
		does: t('바퀴마다 답을 여러 개 써서 스스로 점수를 매기고, 가장 좋은 답 · 나쁜 답 쌍으로 DPO 해요. 대화 파일의 질문만 써요.', 'Each round it writes several answers, scores them itself and runs DPO on the best vs worst. Uses only the questions from chat files.'),
		recipe: () => withObjective({ ...DEFAULT_RECIPE }, 'self_reward'),
		on: (recipe) => recipe.method !== 'scratch' && recipe.objective === 'self_reward',
		badge: t('자기 보상', 'Self-rewarding'),
	},
];

const BASES = CATALOG.map((model) => model.id);

/** 학습 길이예요: 처음부터 학습은 스텝, 자기 개선 · 자기 대국은 바퀴 수, 나머지는 에폭. */
function LengthField(
	{ recipe, change }: { recipe: Recipe; change: (values: Partial<Recipe>) => void },
): ReactElement
{
	if (recipe.method === 'scratch')
	{
		return <NumberField label={t('스텝', 'Steps')} value={recipe.steps} min={10} max={200000} step={100} onChange={(steps) => change({ steps })} />;
	}
	if (inRounds(recipe.objective))
	{
		return <NumberField label={t('바퀴 수', 'Rounds')} value={recipe.rounds} min={1} max={10} step={1} onChange={(rounds) => change({ rounds })} />;
	}
	return <NumberField label={t('에폭', 'Epochs')} value={recipe.epochs} min={1} max={20} step={1} onChange={(epochs) => change({ epochs })} />;
}

/** 빠른 시작이에요: 프리셋 하나 · 데이터 하나만 고르고 바로 학습해요. 나머지는 기본값이에요. */
export function LmQuickPage(): ReactElement
{
	const { recipe, change, replace } = useRecipe();
	const vram = useVram();
	const [version, setVersion] = useState(0);
	return (
		<div className="lm-steps">
			<PageHeader step={t('시작', 'Start')} title={t('빠른 시작', 'Quick start')}>
				{t(
					'프리셋과 데이터만 고르면 바로 학습해요. 자세히 바꾸고 싶으면 3 · 4 · 5단계에서 같은 초안을 고쳐요.',
					'Pick a preset and data, then train. To fine-tune the details, steps 3 · 4 · 5 edit the same draft.',
				)}
			</PageHeader>
			<div className="lm-steps__methods" role="radiogroup" aria-label={t('프리셋', 'Preset')}>
				{PRESETS.map((preset) => (
					<button
						key={preset.id}
						type="button"
						role="radio"
						aria-checked={preset.on(recipe)}
						className={`lm-steps__method${preset.on(recipe) ? ' lm-steps__method--on' : ''}`}
						onClick={() => replace(preset.recipe())}
					>
						<span className="lm-steps__method-name">{preset.name} <Badge tone="neutral">{preset.badge}</Badge></span>
						<span className="lm-steps__method-does">{preset.does}</span>
					</button>
				))}
			</div>
			<Card title={t('모델 · 데이터', 'Model · data')}>
				<div className="lm-chat__form">
					<div className="lm-steps__row">
						{recipe.method !== 'scratch' && (
							<Field label={t('베이스 모델', 'Base model')}>
								<PathPick
									value={recipe.base}
									paths={BASES}
									onPick={(base) => change({ base })}
								/>
							</Field>
						)}
						{/* 예시 문제를 만들면 key 가 바뀌어 고를 파일 목록을 다시 읽어요 */}
						<DataPick key={version} recipe={recipe} change={change} />
						<LengthField recipe={recipe} change={change} />
					</div>
					<Estimates recipe={recipe} vram={vram} />
					<StartButtons recipe={recipe} />
				</div>
			</Card>
			{recipe.method !== 'scratch' && solvesProblems(recipe.objective) && (
				<GrpoProblemsCard
					recipe={recipe}
					change={change}
					onMade={() => setVersion((now) => now + 1)}
				/>
			)}
		</div>
	);
}
