import { type ReactElement, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Button, Card, ChipGroup, DataTable, ToggleChip } from '@/shared/ui';

import { fetchProblems, type Problem, type Scored, scoreAnswers, trialAnswer } from '../api/grpoApi';
import { isVision, type Recipe, type Reward } from '../model/recipe';
import { NumberField } from './NumberField';

const REWARDS: readonly [Reward, string, string][] = [
	['answer', t('정답 비교', 'Answer match'), t('마지막 줄(또는 <answer>) 이 정답과 같으면 1점 · 정답이 숫자면 숫자만 비교', '1 point if the last line (or <answer>) matches · numbers only when the answer is a number')],
	['format', t('형식 검사', 'Format check'), t('<answer> … </answer> 태그를 한 번 지키면 0.2점', '0.2 points for one <answer> … </answer> tag')],
];

interface PartProps
{
	recipe: Recipe;
	change: (values: Partial<Recipe>) => void;
}

/** 검증기를 켜고 꺼요. 하나는 늘 켜 둬요. */
function RewardPick({ recipe, change }: PartProps): ReactElement
{
	const toggle = (id: Reward): void =>
	{
		const next = recipe.rewards.includes(id)
			? recipe.rewards.filter((reward) => reward !== id)
			: [...recipe.rewards, id];
		if (next.length > 0)
		{
			change({ rewards: next });
		}
	};
	return (
		<>
			<ChipGroup label={t('검증기 · 무엇을 맞다고 볼까요?', 'Checker · what counts as right?')} showLabel>
				{REWARDS.map(([id, name]) => (
					<ToggleChip
						key={id}
						pressed={recipe.rewards.includes(id)}
						onClick={() => toggle(id)}
					>
						{name}
					</ToggleChip>
				))}
			</ChipGroup>
			<ul className="muted">
				{REWARDS.filter(([id]) => recipe.rewards.includes(id)).map(([id, name, does]) => (
					<li key={id}><b>{name}</b> · {does}</li>
				))}
			</ul>
		</>
	);
}

interface Trial
{
	problem: Problem;
	scored: Scored;
}

/** 시작 모델로 앞쪽 문제 3개를 풀어 보고 학습과 같은 검증기로 채점해요. */
function TrialGrade({ recipe }: { recipe: Recipe }): ReactElement
{
	const [trials, setTrials] = useState<Trial[]>([]);
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState('');
	const run = async (): Promise<void> =>
	{
		setBusy(true);
		try
		{
			const { problems } = await fetchProblems(recipe.train);
			const model = recipe.adapter || recipe.base;
			const answers: string[] = [];
			for (const problem of problems)
			{
				// 문제마다 채팅 프로세스가 모델을 불러서, 한 번에 하나씩 보내요
				answers.push(await trialAnswer(model, problem.prompt, recipe.answer_tokens));
			}
			const items = answers.map((answer, i) => ({ answer, gold: problems[i]?.answer ?? '' }));
			const scored = await scoreAnswers(recipe.rewards, items);
			const paired = problems.map((problem, i) => ({ problem, scored: scored[i] }));
			setTrials(paired.filter((trial): trial is Trial => trial.scored !== undefined));
			setError('');
		}
		catch (reason)
		{
			setError(errorText(reason));
		}
		setBusy(false);
	};
	return (
		<>
			<div>
				<Button disabled={busy || !recipe.train} onClick={() => void run()}>
					{busy ? t('시작 모델이 푸는 중…', 'The start model is solving…') : t('시험 채점 · 앞쪽 3문제', 'Trial grading · first 3 problems')}
				</Button>
			</div>
			{error && <Alert>{error}</Alert>}
			{trials.length > 0 && (
				<DataTable label={t('시험 채점', 'Trial grading')}>
					<thead>
						<tr>
							<th scope="col">{t('문제', 'Problem')}</th>
							<th scope="col">{t('모델 답 (채점한 부분)', 'Model answer (graded part)')}</th>
							<th scope="col">{t('정답', 'Answer')}</th>
							<th scope="col">{t('점수', 'Score')}</th>
						</tr>
					</thead>
					<tbody>
						{trials.map(({ problem, scored }) => (
							<tr key={problem.prompt.at(-1)?.content}>
								<td>{problem.prompt.at(-1)?.content}</td>
								<td className="mono">{scored.final || '—'}</td>
								<td className="mono">{scored.gold}</td>
								<td className="mono">{scored.score.toFixed(1)}</td>
							</tr>
						))}
					</tbody>
				</DataTable>
			)}
		</>
	);
}

/** 답을 transformers 로 쓸지 vLLM 으로 쓸지예요 (이미지 문제는 transformers 만). */
function WriterPick({ recipe, change }: PartProps): ReactElement
{
	const vision = isVision(recipe);
	return (
		<>
			{!vision && (
				<ChipGroup label={t('답 쓰기', 'Answer writing')} showLabel>
					<ToggleChip pressed={!recipe.vllm} onClick={() => change({ vllm: false })}>
						transformers
					</ToggleChip>
					<ToggleChip pressed={recipe.vllm} onClick={() => change({ vllm: true })}>
						{t('vLLM (빠르게)', 'vLLM (fast)')}
					</ToggleChip>
				</ChipGroup>
			)}
			<p className="muted">
				{vision
					? t('이미지 문제는 transformers 로 써요.', 'Image problems use transformers.')
					: t(
						'vLLM 은 같은 GPU 에 베이스를 한 벌 더 올려서 답을 한 번에 써요 (0.6B 에서 약 2.5배). 1단계 환경 점검에서 설치를 확인해요.',
						'vLLM loads a second copy of the base on the same GPU and writes all answers at once (about 2.5× on 0.6B). Check it is installed in step 1.',
					)}
			</p>
		</>
	);
}

/** 써 본 답으로 몇 번 고칠지 · 잘라내기 폭 · 답 쓰기예요. */
function Updates({ recipe, change }: PartProps): ReactElement
{
	return (
		<>
			<div className="lm-steps__row">
				<NumberField
					label={t('같은 답으로 고치는 횟수', 'Updates per answer batch')}
					value={recipe.updates}
					min={1}
					max={8}
					step={1}
					hint={t('2 이상이면 두 번째부터 비율을 잘라요', 'From the 2nd, the ratio is clipped')}
					onChange={(updates) => change({ updates })}
				/>
				{recipe.updates > 1 && (
					<NumberField
						label={t('잘라내기 폭 (clip)', 'Clip range')}
						value={recipe.clip}
						min={0.05}
						max={1}
						step={0.05}
						hint={t('비율을 1 ± 이 값까지만 믿어요', 'Trusts the ratio within 1 ± this')}
						onChange={(clip) => change({ clip })}
					/>
				)}
			</div>
			<WriterPick recipe={recipe} change={change} />
		</>
	);
}

/** 5단계 GRPO 예요: 검증기 · 시험 채점 · 그룹 크기 · 답 길이 · KL β · 고치는 횟수 · 답 쓰기. */
export function GrpoCard({ recipe, change }: PartProps): ReactElement
{
	return (
		<Card title="GRPO">
			<div className="lm-chat__form">
				<RewardPick recipe={recipe} change={change} />
				<TrialGrade recipe={recipe} />
				<div className="lm-steps__row">
					<NumberField
						label={t('한 문제에 답 몇 개 (그룹 크기)', 'Answers per problem (group size)')}
						value={recipe.group}
						min={2}
						max={32}
						step={1}
						onChange={(group) => change({ group })}
					/>
					<NumberField
						label={t('최대 답 길이 (토큰)', 'Max answer length (tokens)')}
						value={recipe.answer_tokens}
						min={16}
						max={2048}
						step={32}
						onChange={(answer_tokens) => change({ answer_tokens })}
					/>
					<NumberField
						label={t('KL 계수 β', 'KL weight β')}
						value={recipe.beta}
						min={0.01}
						max={1}
						step={0.01}
						hint={t('원래 모델에서 너무 멀어지지 않게', 'Keeps it near the start model')}
						onChange={(beta) => change({ beta })}
					/>
					<NumberField
						label={t('평가 문제 수', 'Eval problems')}
						value={recipe.eval_problems}
						min={8}
						max={2000}
						step={8}
						hint={t('체크포인트마다 greedy 로 풀어요. 많을수록 덜 흔들려요', 'Solved greedily at each checkpoint. More is steadier')}
						onChange={(eval_problems) => change({ eval_problems })}
					/>
				</div>
				<Updates recipe={recipe} change={change} />
				<p className="muted">
					{t(
						'GRPO 에서 배치는 한 번에 GPU 에 올리는 답 수, 기울기 누적은 한 스텝에 푸는 문제 수예요. 학습 화면의 "답 점수" · "정답 비율" 이 오르면 맞는 쪽으로 가고 있어요.',
						'In GRPO, batch is how many answers go on the GPU at once and accumulation is problems per step. Rising "answer score" and "solved" on the training screen mean it is learning.',
					)}
				</p>
			</div>
		</Card>
	);
}

/** 5단계 자기 개선(ReST-EM)이에요: 시험 채점 · 바퀴 수 · 바퀴마다 문제 · SFT 스텝 · 답 수 · 답 길이 · 답 쓰기. */
export function RestCard({ recipe, change }: PartProps): ReactElement
{
	return (
		<Card title={t('자기 개선 (ReST-EM)', 'Self-improve (ReST-EM)')}>
			<div className="lm-chat__form">
				<p className="muted">
					{t(
						'한 바퀴 = 학습 문제를 풀어 보기 → 정답과 같은 답만 남기기 → 시작 모델에서 그 답으로 SFT. 다음 바퀴는 나아진 모델이 다시 풀어요. 맞았는지는 "정답 비교" 검증기로 가려요.',
						'One round = solve training problems → keep only answers that match → SFT from the start model on them. The improved model solves the next round. Right answers are found with the "answer match" checker.',
					)}
				</p>
				<TrialGrade recipe={recipe} />
				<div className="lm-steps__row">
					<NumberField
						label={t('바퀴 수', 'Rounds')}
						value={recipe.rounds}
						min={1}
						max={10}
						step={1}
						onChange={(rounds) => change({ rounds })}
					/>
					<NumberField
						label={t('바퀴마다 풀 문제 수', 'Problems per round')}
						value={recipe.round_problems}
						min={8}
						max={5000}
						step={8}
						onChange={(round_problems) => change({ round_problems })}
					/>
					<NumberField
						label={t('바퀴마다 SFT 스텝', 'SFT steps per round')}
						value={recipe.round_steps}
						min={1}
						max={2000}
						step={10}
						hint={t('바퀴 끝마다 저장 · 평가해요', 'Saved and evaluated at each round end')}
						onChange={(round_steps) => change({ round_steps })}
					/>
				</div>
				<div className="lm-steps__row">
					<NumberField
						label={t('한 문제에 답 몇 개', 'Answers per problem')}
						value={recipe.group}
						min={1}
						max={32}
						step={1}
						hint={t('맞은 답은 문제마다 2개까지 남겨요', 'Up to 2 right answers are kept per problem')}
						onChange={(group) => change({ group })}
					/>
					<NumberField
						label={t('최대 답 길이 (토큰)', 'Max answer length (tokens)')}
						value={recipe.answer_tokens}
						min={16}
						max={2048}
						step={32}
						hint={t('끝까지 못 쓴 답은 맞아도 빼요', 'Cut-off answers are dropped even if right')}
						onChange={(answer_tokens) => change({ answer_tokens })}
					/>
					<NumberField
						label={t('평가 문제 수', 'Eval problems')}
						value={recipe.eval_problems}
						min={8}
						max={2000}
						step={8}
						hint={t('체크포인트마다 greedy 로 풀어요. 많을수록 덜 흔들려요', 'Solved greedily at each checkpoint. More is steadier')}
						onChange={(eval_problems) => change({ eval_problems })}
					/>
				</div>
				<div className="lm-steps__row">
					<NumberField
						label={t('지난 바퀴 데이터', 'Past rounds reused')}
						value={recipe.past_rounds}
						min={0}
						max={5}
						step={1}
						hint={t('지난 몇 바퀴에 만든 것도 같이 배워요. 0 이면 이번 바퀴만', 'Also learn what the last N rounds made. 0 = this round only')}
						onChange={(past_rounds) => change({ past_rounds })}
					/>
				</div>
				<WriterPick recipe={recipe} change={change} />
			</div>
		</Card>
	);
}

const SPIN_WORDS = t(
	'한 바퀴 = 학습 대화의 질문에 지금 모델이 답 쓰기 → 사람 답(고른 답) · 모델 답(안 고른 답) 쌍으로 DPO. 다음 바퀴는 나아진 모델이 다시 답해요. 모델 답이 사람 답과 똑같은 대화는 빼요. 지난 바퀴 쌍도 같이 배울 수 있어요.',
	'One round = the current model answers the training chats\' questions → DPO on human (chosen) vs model (rejected) answers. The improved model answers again next round. Chats where it already matches the human answer are skipped. Pairs from past rounds can be learned again too.',
);

const SELF_REWARD_WORDS = t(
	'한 바퀴 = 질문마다 지금 모델이 답을 여러 개 쓰기 → 같은 모델이 1 ~ 5점 매기기 → 가장 높은 답(고른 답) · 낮은 답(안 고른 답) 쌍으로 DPO. 점수 차가 기준보다 작은 질문은 빼요. 사람 답은 안 써요. 새 질문도 모델이 만들 수 있어요.',
	'One round = the current model writes several answers per question → the same model scores them 1–5 → DPO on the best (chosen) vs worst (rejected). Questions with a score gap under the cut are skipped. Human answers are not used. The model can also write new questions.',
);

/** 5단계 자기 대국(SPIN) · 자기 보상이에요: 바퀴 수 · 바퀴마다 대화 · DPO 스텝 · 답 길이 · β · 답 쓰기. */
export function SpinCard({ recipe, change }: PartProps): ReactElement
{
	const judged = recipe.objective === 'self_reward';
	return (
		<Card title={judged ? t('자기 보상 (Self-Rewarding)', 'Self-rewarding') : t('자기 대국 (SPIN)', 'Self-play (SPIN)')}>
			<div className="lm-chat__form">
				<p className="muted">{judged ? SELF_REWARD_WORDS : SPIN_WORDS}</p>
				<div className="lm-steps__row">
					<NumberField
						label={t('바퀴 수', 'Rounds')}
						value={recipe.rounds}
						min={1}
						max={10}
						step={1}
						onChange={(rounds) => change({ rounds })}
					/>
					<NumberField
						label={t('바퀴마다 대화 수', 'Chats per round')}
						value={recipe.round_problems}
						min={8}
						max={5000}
						step={8}
						onChange={(round_problems) => change({ round_problems })}
					/>
					<NumberField
						label={t('바퀴마다 DPO 스텝', 'DPO steps per round')}
						value={recipe.round_steps}
						min={1}
						max={2000}
						step={10}
						hint={t('바퀴 끝마다 저장 · 평가해요', 'Saved and evaluated at each round end')}
						onChange={(round_steps) => change({ round_steps })}
					/>
				</div>
				<div className="lm-steps__row">
					<NumberField
						label={t('최대 답 길이 (토큰)', 'Max answer length (tokens)')}
						value={recipe.answer_tokens}
						min={16}
						max={2048}
						step={32}
						hint={t('사람 답 길이쯤으로', 'About as long as the human answers')}
						onChange={(answer_tokens) => change({ answer_tokens })}
					/>
					<NumberField
						label="β"
						value={recipe.beta}
						min={0.01}
						max={1}
						step={0.01}
						hint={t('바퀴 시작 모델에서 너무 멀어지지 않게', 'Keeps it near the round\'s start model')}
						onChange={(beta) => change({ beta })}
					/>
					{judged && (
						<NumberField
							label={t('질문마다 답 수', 'Answers per question')}
							value={recipe.group}
							min={2}
							max={16}
							step={1}
							hint={t('많을수록 심사도 오래 걸려요', 'More answers, longer judging')}
							onChange={(group) => change({ group })}
						/>
					)}
				</div>
				<div className="lm-steps__row">
					<NumberField
						label={t('지난 바퀴 데이터', 'Past rounds reused')}
						value={recipe.past_rounds}
						min={0}
						max={5}
						step={1}
						hint={t('지난 몇 바퀴에 만든 것도 같이 배워요. 0 이면 이번 바퀴만', 'Also learn what the last N rounds made. 0 = this round only')}
						onChange={(past_rounds) => change({ past_rounds })}
					/>
					{judged && (
						<NumberField
							label={t('최소 점수 차', 'Minimum score gap')}
							value={recipe.judge_gap}
							min={0}
							max={4}
							step={0.1}
							hint={t('작은 모델은 점수가 몰려서 낮춰야 쌍이 남아요', 'Small judges bunch scores, lower it to keep pairs')}
							onChange={(judge_gap) => change({ judge_gap })}
						/>
					)}
					{judged && !isVision(recipe) && (
						<NumberField
							label={t('바퀴마다 새 질문', 'New questions per round')}
							value={recipe.new_questions}
							min={0}
							max={2000}
							step={8}
							hint={t('학습 질문 4개를 보여 주고 모델이 비슷한 질문을 써요', 'The model writes questions like 4 shown training ones')}
							onChange={(new_questions) => change({ new_questions })}
						/>
					)}
				</div>
				<WriterPick recipe={recipe} change={change} />
			</div>
		</Card>
	);
}
