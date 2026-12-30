import type { ReactElement } from 'react';

import { t } from '@/shared/i18n';
import { Card, ChipGroup, Field, ToggleChip } from '@/shared/ui';

import { fetchStore, type MyModel } from '../api/storeApi';
import { useFetched } from '../hooks/useFetched';
import { type Objective, type Recipe, stageLabel, withObjective, writesAnswers } from '../model/recipe';

const STAGES: readonly [Objective, string, string][] = [
	['sft', 'SFT', t('좋은 답을 보고 따라 써요. 대화 파일로 배워요.', 'Learns to write like good answers, from chat files.')],
	['dpo', 'DPO', t(
		'같은 질문에 고른 답 쪽으로, 안 고른 답에서 멀어지게 배워요. 블라인드 투표로 모은 선호 쌍으로 배워요.',
		'Moves toward the picked answer and away from the other, from preference pairs (e.g. blind votes).',
	)],
	['grpo', 'GRPO', t(
		'정답을 기계로 확인할 수 있는 문제로, 모델이 스스로 여러 답을 써 보고 맞은 답 쪽으로 배워요.',
		'On problems whose answers a program can check, the model writes several answers and learns toward the right ones.',
	)],
	['rest', t('자기 개선 (ReST-EM)', 'Self-improve (ReST-EM)'), t(
		'바퀴마다 모델이 정답 있는 문제를 스스로 풀고, 맞은 답만 골라 다시 SFT 해요. 나아진 모델이 다음 바퀴를 풀어요.',
		'Each round the model solves problems with known answers, keeps only its right answers and SFTs on them again. The better model solves the next round.',
	)],
	['spin', t('자기 대국 (SPIN)', 'Self-play (SPIN)'), t(
		'바퀴마다 모델이 학습 대화의 질문에 스스로 답하고, 사람 답을 고른 답 · 모델 답을 안 고른 답으로 DPO 해요. 선호 쌍 없이 대화 파일만으로 배워요.',
		'Each round the model answers the training chats\' questions itself, then runs DPO with the human answer as chosen and its own as rejected. Needs only chat files, no preference pairs.',
	)],
	['self_reward', t('자기 보상 (Self-Rewarding)', 'Self-rewarding'), t(
		'바퀴마다 모델이 질문마다 답을 여러 개 쓰고, 같은 모델이 심사위원이 되어 점수를 매겨요. 가장 높은 답 · 낮은 답 쌍으로 DPO 해요. 사람 답도 선호 쌍도 없이 질문만으로 배워요.',
		'Each round the model writes several answers per question and, acting as its own judge, scores them. DPO on the best vs worst answer. Learns from questions alone, no human answers or preference pairs.',
	)],
];

const START_HINTS: Readonly<Record<Objective, string>> = {
	sft: t('내 어댑터를 고르면 새 어댑터 대신 그 어댑터를 이어서 고쳐요.', 'Pick your adapter to keep training it instead of a new one.'),
	dpo: t('DPO 는 보통 SFT 로 다듬은 내 어댑터에서 시작해요. 학습 전 이 모델이 기준 모델이 돼요.', 'DPO usually starts from your SFT adapter. That model, before training, is the reference.'),
	grpo: t('GRPO 는 보통 SFT 로 다듬은 내 어댑터에서 시작해요. 학습 전 이 모델이 KL 의 기준 모델이 돼요.', 'GRPO usually starts from your SFT adapter. That model, before training, is the KL reference.'),
	spin: t('SPIN 은 보통 같은 대화로 SFT 한 내 어댑터에서 시작해요. 바퀴마다 그 바퀴를 시작한 모델이 기준 모델이자 상대예요.', 'SPIN usually starts from your adapter SFT\'d on the same chats. Each round, the model that started it is both the reference and the opponent.'),
	self_reward: t('자기 보상은 대화를 잘 따르고 점수를 매길 줄 아는 모델에서 시작해요 (0.6B 는 심사가 약해요). 바퀴마다 그 바퀴를 시작한 모델이 기준 모델이자 심사위원이에요.', 'Self-rewarding needs a model that already chats well and can grade (0.6B is a weak judge). Each round, the model that started it is both the reference and the judge.'),
	rest: t('바퀴마다 이 모델(고르지 않으면 베이스)로 되돌려서 다시 배워요. 대화를 잘 따르는 모델에서 시작하면 첫 바퀴에 맞은 답이 많아요.', 'Each round goes back to this model (the base if none) and learns again. A model that already chats well gets more right answers in round 1.'),
};

/** 이어서 고칠 수 있는 내 어댑터예요: 같은 베이스로 LoRA · QLoRA 학습한 것. */
function adaptersFor(mine: readonly MyModel[], base: string): MyModel[]
{
	return mine.filter((model) => model.kind === 'sft' && model.base === base
		&& (model.method === 'lora' || model.method === 'qlora'));
}

interface StageCardProps
{
	recipe: Recipe;
	change: (values: Partial<Recipe>) => void;
	replace: (recipe: Recipe) => void;
}

/** 3단계 학습 단계예요: SFT · DPO · GRPO 를 고르고, 이어서 고칠 내 어댑터(시작 모델)를 골라요. */
export function StageCard({ recipe, change, replace }: StageCardProps): ReactElement
{
	const store = useFetched(fetchStore);
	const adapters = adaptersFor(store.data?.mine ?? [], recipe.base);
	const canContinue = recipe.method === 'lora' || recipe.method === 'qlora';
	const stages = STAGES.filter(([id]) => canContinue || !writesAnswers(id));
	return (
		<Card title={t('학습 단계 · 시작 모델', 'Training stage · start from')}>
			<div className="lm-chat__form">
				<ChipGroup label={t('학습 단계', 'Training stage')} showLabel>
					{/* GRPO · 자기 개선 · 자기 대국은 어댑터를 바꿔 끼워 답을 써서 전체 파인튜닝에서는 안 보여요 */}
					{stages.map(([id, name]) => (
						<ToggleChip
							key={id}
							pressed={recipe.objective === id}
							onClick={() => replace(withObjective(recipe, id))}
						>
							{name}
						</ToggleChip>
					))}
				</ChipGroup>
				<p className="muted">{STAGES.find(([id]) => id === recipe.objective)?.[2]}</p>
				{canContinue && (
					<Field
						label={t('시작 모델', 'Start from')}
						hint={START_HINTS[recipe.objective]}
					>
						<select
							value={recipe.adapter}
							onChange={(event) => change({ adapter: event.target.value })}
						>
							<option value="">
								{t(`${recipe.base} 원본 (새 어댑터)`, `${recipe.base} original (new adapter)`)}
							</option>
							{adapters.map((model) => (
								<option key={model.final} value={model.final}>
									{t(`#${model.experiment} 시드 ${model.seed}`, `#${model.experiment} seed ${model.seed}`)}
									{' · '}{(model.method ?? '').toUpperCase()}
									{model.objective && model.objective !== 'sft' ? ` ${stageLabel(model.objective)}` : ''}{model.note ? ` · ${model.note}` : ''}
								</option>
							))}
						</select>
					</Field>
				)}
			</div>
		</Card>
	);
}
