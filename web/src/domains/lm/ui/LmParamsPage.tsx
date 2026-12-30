import './LmSteps.css';

import type { ReactElement } from 'react';

import { t } from '@/shared/i18n';
import { Card, Checkbox, ChipGroup, CodeBlock, Field, PageHeader, TechNote, TechNoteGrid, ToggleChip } from '@/shared/ui';

import { useRecipe } from '../hooks/useRecipe';
import { inRounds, isVision, type Preference, PREFERENCE_BETA, type Recipe, selfPairs, toConfig, toYaml } from '../model/recipe';
import { GrpoCard, RestCard, SpinCard } from './GrpoCard';
import { NumberField } from './NumberField';
import { Estimates, RecipeSummary, StartButtons, StepNav, useVram } from './RecipeParts';

interface PartProps
{
	recipe: Recipe;
	change: (values: Partial<Recipe>) => void;
}

// DPO 는 기준 모델 근처에서 조금씩 움직여서 1e-6 (전체) · 5e-5 (어댑터) 처럼 낮게 써요
const RATES: readonly number[] = [1e-6, 1e-5, 5e-5, 1e-4, 2e-4, 3e-4, 6e-4, 1e-3];

/** 학습 길이 · 학습률 · 배치예요 (두 방식 공통). */
function CoreCard({ recipe, change }: PartProps): ReactElement
{
	const scratch = recipe.method === 'scratch';
	return (
		<Card title={t('얼마나 · 얼마나 빨리', 'How long · how fast')}>
			<div className="lm-chat__form">
				<div className="lm-steps__row">
					{scratch && <NumberField label={t('스텝', 'Steps')} value={recipe.steps} min={10} max={200000} step={100} onChange={(steps) => change({ steps })} />}
					{/* 자기 개선 · 자기 대국은 길이를 아래 카드의 바퀴 수 · 바퀴마다 스텝으로 정해요 */}
					{!scratch && !inRounds(recipe.objective) && <NumberField label={t('에폭', 'Epochs')} value={recipe.epochs} min={1} max={20} step={1} hint={t('데이터를 몇 번 돌지', 'Passes over the data')} onChange={(epochs) => change({ epochs })} />}
					{!scratch && <NumberField label={t('컨텍스트 (토큰)', 'Context (tokens)')} value={recipe.context} min={128} max={8192} step={128} hint={t('넘는 대화는 뒤가 잘려요', 'Longer chats get cut')} onChange={(context) => change({ context })} />}
					{isVision(recipe) && <NumberField label={t('이미지 최대 크기 (한 변 px)', 'Max image size (px per side)')} value={recipe.image_side} min={64} max={1280} step={32} hint={t('448 이면 약 196 토큰 · 글씨가 작은 문서는 올려요 (토큰 · 메모리가 넓이만큼 늘어요)', '448 is ~196 tokens · raise it for small text (tokens and memory grow with the area)')} onChange={(image_side) => change({ image_side })} />}
					<NumberField label={t('배치', 'Batch')} value={recipe.batch_size} min={1} max={256} step={1} onChange={(batch_size) => change({ batch_size })} />
					<NumberField label={t('기울기 누적', 'Grad accum')} value={recipe.grad_accum} min={1} max={128} step={1} onChange={(grad_accum) => change({ grad_accum })} />
					<NumberField label={t('워밍업 스텝', 'Warmup steps')} value={recipe.warmup_steps} min={0} max={5000} step={10} onChange={(warmup_steps) => change({ warmup_steps })} />
				</div>
				<ChipGroup label={t('학습률', 'Learning rate')} showLabel>
					{RATES.map((rate) => (
						<ToggleChip
							key={rate}
							pressed={recipe.learning_rate === rate}
							onClick={() => change({ learning_rate: rate })}
						>
							{rate.toExponential(0)}
						</ToggleChip>
					))}
				</ChipGroup>
				<div className="lm-steps__row">
					<ChipGroup label={t('스케줄', 'Schedule')} showLabel>
						{(['cosine', 'wsd'] as const).map((schedule) => (
							<ToggleChip
								key={schedule}
								pressed={recipe.schedule === schedule}
								onClick={() => change({ schedule })}
							>
								{schedule}
							</ToggleChip>
						))}
					</ChipGroup>
					<ChipGroup label={t('옵티마이저', 'Optimizer')} showLabel>
						{(scratch ? ['adamw', 'muon'] as const : ['adamw', 'adamw_8bit'] as const).map((optimizer) => (
							<ToggleChip
								key={optimizer}
								pressed={recipe.optimizer === optimizer}
								onClick={() => change({ optimizer })}
							>
								{optimizer}
							</ToggleChip>
						))}
					</ChipGroup>
				</div>
			</div>
		</Card>
	);
}

/** LoRA 어댑터 크기예요 (전체 파인튜닝은 어댑터가 없어요). */
function LoraParts({ recipe, change }: PartProps): ReactElement
{
	return (
		<>
			<div className="lm-steps__row">
				<ChipGroup label={t('r (어댑터 폭)', 'r (adapter width)')} showLabel>
					{[8, 16, 32, 64].map((r) => (
						<ToggleChip
							key={r}
							pressed={recipe.lora_r === r}
							onClick={() => change({ lora_r: r, lora_alpha: r * 2 })}
						>
							{r}
						</ToggleChip>
					))}
				</ChipGroup>
				<NumberField label={t('alpha (세기)', 'alpha (scale)')} value={recipe.lora_alpha} min={1} max={512} step={1} hint={t('보통 r 의 2배', 'Usually 2 × r')} onChange={(lora_alpha) => change({ lora_alpha })} />
			</div>
			<p className="muted">{t('어댑터를 다는 곳: 어텐션 q · k · v · o 와 MLP gate · up · down (전부)', 'Adapters on attention q · k · v · o and MLP gate · up · down (all)')}</p>
		</>
	);
}

/** LoRA · 메모리 아끼기 · 묶기예요 (SFT 만). */
function LoraCard({ recipe, change }: PartProps): ReactElement
{
	const full = recipe.method === 'full';
	return (
		<Card title={full ? t('메모리 · 묶기', 'Memory · packing') : 'LoRA'}>
			<div className="lm-chat__form">
				{!full && <LoraParts recipe={recipe} change={change} />}
				<Checkbox
					checked={recipe.gradient_checkpointing}
					onChange={(event) => change({ gradient_checkpointing: event.target.checked })}
					label={t('gradient checkpointing — 느려지는 대신 메모리를 크게 아껴요', 'Gradient checkpointing — slower, but saves a lot of memory')}
				/>
				{recipe.objective === 'sft' && (
					<Checkbox
						checked={recipe.packing}
						onChange={(event) => change({ packing: event.target.checked })}
						label={t('packing — 짧은 대화를 컨텍스트 한 줄에 이어 붙여 빈칸 계산을 줄여요', 'Packing — join short chats into one context-long row to skip padding')}
					/>
				)}
			</div>
		</Card>
	);
}

/** 선호 쌍 손실마다 이름 · beta 설명이에요. */
const LOSSES: readonly [Preference, string, string][] = [
	['dpo', t('DPO — 기준 모델과 비교', 'DPO — against the reference'), t('작을수록 기준 모델에서 많이 바뀌어요 (보통 0.1)', 'Smaller lets it move further from the reference (usually 0.1)')],
	['simpo', t('SimPO — 기준 모델 없이 평균 확률로', 'SimPO — mean probability, no reference'), t('보상 크기예요 (보통 2 ~ 2.5)', 'Reward scale (usually 2 to 2.5)')],
	['orpo', t('ORPO — 기준 모델 없이 SFT + 오즈비', 'ORPO — SFT + odds ratio, no reference'), t('오즈비 손실의 무게예요 (보통 0.1)', 'Weight of the odds-ratio loss (usually 0.1)')],
];

/** 선호 쌍 손실과 beta · gamma 예요. */
function DpoCard({ recipe, change }: PartProps): ReactElement
{
	const hint = LOSSES.find(([id]) => id === recipe.preference)?.[2];
	return (
		<Card title={t('선호 쌍 학습', 'Preference training')}>
			<div className="lm-chat__form">
				<ChipGroup label={t('손실', 'Loss')} showLabel>
					{LOSSES.map(([id, label]) => (
						<ToggleChip
							key={id}
							pressed={recipe.preference === id}
							onClick={() => change({ preference: id, beta: PREFERENCE_BETA[id] })}
						>
							{label}
						</ToggleChip>
					))}
				</ChipGroup>
				<NumberField
					label="beta"
					value={recipe.beta}
					min={0.01}
					max={5}
					step={0.05}
					hint={hint}
					onChange={(beta) => change({ beta })}
				/>
				{recipe.preference === 'simpo' && (
					<NumberField
						label="gamma"
						value={recipe.gamma}
						min={0}
						max={10}
						step={0.1}
						hint={t('고른 답이 이만큼은 앞서야 해요 (보통 0.5)', 'The picked answer should lead by this much (usually 0.5)')}
						onChange={(gamma) => change({ gamma })}
					/>
				)}
				{recipe.preference !== 'dpo' && (
					<p className="muted">
						{t(
							'기준 모델 확률을 미리 재지 않아서 시작이 빨라요. 답 토큰 평균 확률로 비교해서 긴 답이 손해 보지 않아요.',
							'No reference pass before training, so it starts sooner. Comparing mean token probability keeps long answers from being penalized.',
						)}
					</p>
				)}
				<p className="muted">
					{t(
						'한 스텝에 고른 답 · 안 고른 답을 같이 올려서, 배치 1 이 SFT 배치 2 만큼 메모리를 써요. 학습 화면의 "선호 맞힘" 이 오르고 margin 이 커지면 고른 답 쪽으로 가고 있어요.',
						'Each step loads the picked and the other answer together, so batch 1 uses as much memory as SFT batch 2. Rising "preference accuracy" and margin on the training screen mean it is moving toward the picks.',
					)}
				</p>
			</div>
		</Card>
	);
}

/** 5단계 파라미터예요: 학습 길이 · 학습률 · 배치 · LoRA 를 정하고, 예상치와 config.yaml 을 보고 학습을 시작해요. */
export function LmParamsPage(): ReactElement
{
	const { recipe, change } = useRecipe();
	const vram = useVram();
	return (
		<div className="lm-steps">
			<PageHeader step={5} title={t('파라미터', 'Parameters')}>
				{t(
					'학습을 얼마나 오래 · 얼마나 크게 할지 정해요. 처음이면 기본값 그대로 시작해도 돼요.',
					'Set how long and how big the training run is. The defaults are fine for a first run.',
				)}
			</PageHeader>
			<RecipeSummary recipe={recipe} />
			<CoreCard recipe={recipe} change={change} />
			{recipe.method !== 'scratch' && <LoraCard recipe={recipe} change={change} />}
			{recipe.objective === 'dpo' && <DpoCard recipe={recipe} change={change} />}
			{recipe.objective === 'grpo' && <GrpoCard recipe={recipe} change={change} />}
			{recipe.objective === 'rest' && <RestCard recipe={recipe} change={change} />}
			{selfPairs(recipe.objective) && <SpinCard recipe={recipe} change={change} />}
			<Card title={t('예상 · 시작', 'Estimate · start')}>
				<div className="lm-chat__form">
					<Estimates recipe={recipe} vram={vram} />
					<Field label={t('메모 (학습 기록에 보여요)', 'Note (shown in the run history)')}>
						<input
							value={recipe.note}
							maxLength={200}
							onChange={(event) => change({ note: event.target.value })}
						/>
					</Field>
					<Field label="config.yaml">
						<CodeBlock>{toYaml(toConfig(recipe))}</CodeBlock>
					</Field>
					<StartButtons recipe={recipe} />
				</div>
			</Card>
			<TechNoteGrid>
				{recipe.objective === 'rest' && (
					<TechNote title={t('왜 바퀴마다 처음부터 다시 배워요?', 'Why start over each round?')}>
						<p>
							{t(
								'ReST-EM 논문(Singh 외, 2023)처럼 바퀴마다 시작 모델에서 다시 SFT 해요. 지난 바퀴 모델 위에 계속 쌓으면 한쪽으로 치우친 답이 점점 커져요. 대신 다음 바퀴의 답은 나아진 모델이 써서, 바퀴가 갈수록 맞은 답이 많고 다양해져요. 사람 정답 대신 모델이 쓴 풀이로 배우되, 맞았는지는 문제의 정답으로 가려요.',
								'As in the ReST-EM paper (Singh et al., 2023), each round SFTs again from the start model. Stacking on the last round\'s model would keep amplifying its biases. The next round\'s answers are written by the improved model, so later rounds have more and more varied right answers. It learns from the model\'s own solutions, checked against each problem\'s answer.',
							)}
						</p>
					</TechNote>
				)}
				{recipe.objective === 'spin' && (
					<TechNote title={t('사람 답과 내 답을 어떻게 가려요?', 'How does it tell human from its own answers?')}>
						<p>
							{t(
								'SPIN 논문(Chen 외, 2024)처럼 바퀴마다 지난 바퀴 모델이 상대예요. 그 모델이 쓴 답을 안 고른 답, 사람 답을 고른 답으로 두고 DPO 해요. 기준 모델도 그 바퀴를 시작한 모델이라, 모델은 "지난 나보다 사람 답에 더 가깝게" 를 배워요. 모델 답이 사람 답과 같아지면 배울 것이 없어져 저절로 멈춰요. 학습 화면의 "사람 답과 같음" 이 그 비율이에요.',
								'As in the SPIN paper (Chen et al., 2024), each round plays against the last round\'s model: its answers are the rejected side and the human answers the chosen side of a DPO pair. The reference is that same model, so it learns to be "closer to the human answers than my past self". When its answers match the human ones there is nothing left to learn and it stops by itself. "Same as human" on the training screen shows that share.',
							)}
						</p>
					</TechNote>
				)}
				{recipe.objective === 'self_reward' && (
					<TechNote title={t('모델이 제 답을 어떻게 매겨요?', 'How does the model grade its own answers?')}>
						<p>
							{t(
								'Self-Rewarding 논문(Yuan 외, 2024)처럼 같은 모델에 "이 질문에 이 답이면 1 ~ 5점 중 몇 점?" 을 물어요. 답을 쓰게 하지 않고 "점수: " 다음에 올 숫자의 확률로 기댓값을 내서 (예: 4 가 60%, 5 가 40% 면 4.4점) 작은 모델도 답끼리 점수가 갈려요. 질문마다 가장 높은 답을 고른 답, 가장 낮은 답을 안 고른 답으로 DPO 하고, 점수 차가 0.5 보다 작은 질문은 빼요. 심사도 학습하는 모델이 해서 작은 모델은 점수가 흔들려요. 논문은 70B 에서 시작했어요.',
								'As in the Self-Rewarding paper (Yuan et al., 2024), the same model is asked "for this question, how many points out of 5 is this answer?". Instead of letting it write a number, the score is the expected value of the next token after "Score: " (e.g. 60% on 4 and 40% on 5 gives 4.4), so even small models tell answers apart. The highest-scored answer per question is chosen and the lowest rejected for DPO; questions with a gap under 0.5 are skipped. The model being trained is also the judge, so small models score noisily. The paper started from 70B.',
							)}
						</p>
					</TechNote>
				)}
				{recipe.objective === 'grpo' && (
					<TechNote title={t('왜 답을 여러 개씩 만들어요?', 'Why several answers per problem?')}>
						<p>
							{t(
								'GRPO 는 같은 문제에 쓴 답들의 점수를 서로 견줘요. 평균보다 잘한 답은 더 자주, 못한 답은 덜 나오게 배워요. 그래서 점수 매기는 모델(가치 모델)이 따로 없어 메모리를 아껴요. 답이 모두 맞거나 모두 틀린 문제는 견줄 게 없어서 건너뛰어요.',
								'GRPO compares the scores of the answers to one problem. Better-than-average answers get more likely, worse ones less. No separate value model is needed, which saves memory. Problems where every answer is right (or wrong) have nothing to compare and are skipped.',
							)}
						</p>
					</TechNote>
				)}
				<TechNote title={t('배치와 기울기 누적은 뭐가 달라요?', 'Batch vs gradient accumulation?')}>
					<p>
						{t(
							'배치는 한 번에 GPU 에 올리는 대화 수예요. 기울기 누적은 여러 번 계산한 뒤 한 번에 고쳐요. 둘을 곱한 실질 배치가 같으면 학습 결과는 비슷하고, 배치를 줄이면 메모리를 덜 써요.',
							'Batch is how many chats go on the GPU at once. Accumulation sums several passes before one update. Same product, similar result; a smaller batch uses less memory.',
						)}
					</p>
				</TechNote>
				<TechNote title={t('예상 VRAM 은 얼마나 맞아요?', 'How accurate is the VRAM estimate?')}>
					<p>
						{t(
							'대략이에요. 가장 큰 몫은 어휘 × 길이 × 배치만큼의 출력 점수예요. 실제 사용량은 6단계 학습 화면에서 스텝마다 보여요.',
							'Rough. The biggest part is the output scores (vocab × length × batch). Real usage is shown each step on the step 6 training screen.',
						)}
					</p>
				</TechNote>
			</TechNoteGrid>
			<StepNav prev={['#/lm/dataset', t('4 데이터셋', '4 Dataset')]} next={['#/lm/train', t('6 학습', '6 Train')]} />
		</div>
	);
}
