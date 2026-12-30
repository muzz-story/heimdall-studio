import { type ReactElement, useEffect, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Button, Card, CodeBlock } from '@/shared/ui';

import { fetchProblems, makeImageSampleProblems, makeSampleProblems, type Problem } from '../api/grpoApi';
import { isVision, type Recipe } from '../model/recipe';
import { GrpoHubImport } from './GrpoHubImport';

const SHAPE = [
	'{"question": "17 × 6 = ?", "answer": "102"}',
	'{"prompt": [{"role": "user", "content": "…"}], "answer": "720000"}',
	'{"question": "…", "answer": "풀이 … #### 72"}',
].join('\n');

const IMAGE_SHAPE = [
	'{"prompt": [{"role": "user", "content": "무슨 색이에요?", "image": "lm/grpo/colors/images/01.png"}],',
	' "answer": "빨강"}',
].join('\n');

/** 앞쪽 문제 미리 보기예요: 질문 → 정답, 이미지 문제면 그림도. */
function ProblemList({ problems }: { problems: Problem[] }): ReactElement
{
	return (
		<ul className="muted lm-grpo__problems">
			{problems.map((problem, index) => (
				<li key={index}>
					{problem.picture && <img src={problem.picture} alt="" className="lm-grpo__picture" />}
					<span>{problem.prompt.at(-1)?.content} → <b>{problem.answer}</b></span>
				</li>
			))}
		</ul>
	);
}

interface Props
{
	recipe: Recipe;
	change: (values: Partial<Recipe>) => void;
	/** 예시 문제를 만든 뒤 고를 파일 목록을 다시 읽게 해요. */
	onMade: () => void;
}

/** 고른 문제 파일의 문제 수 · 앞쪽 문제예요. 문제 수를 초안에 넣어 스텝을 어림해요. */
function usePreview(recipe: Recipe, change: Props['change']): { problems: Problem[]; error: string }
{
	const [problems, setProblems] = useState<Problem[]>([]);
	const [error, setError] = useState('');
	const { train, count } = recipe;
	useEffect(() =>
	{
		if (!train)
		{
			return;
		}
		fetchProblems(train)
			.then(({ total, problems: first }) =>
			{
				setProblems(first);
				setError('');
				if (total !== count)
				{
					change({ count: total });
				}
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	}, [train, count, change]);
	return { problems: train ? problems : [], error };
}

/** 4단계 GRPO 문제예요: 예시 문제 만들기 · 파일 모양 · 앞쪽 문제 미리 보기. */
export function GrpoProblemsCard({ recipe, change, onMade }: Props): ReactElement
{
	const preview = usePreview(recipe, change);
	const [error, setError] = useState('');
	const vision = isVision(recipe);
	const make = async (): Promise<void> =>
	{
		try
		{
			const made = await (vision ? makeImageSampleProblems() : makeSampleProblems());
			change({ train: made.train, eval: made.eval, count: null });
			onMade();
			setError('');
		}
		catch (reason)
		{
			setError(errorText(reason));
		}
	};
	return (
		<Card title={t('문제 · 정답', 'Problems · answers')}>
			<div className="lm-chat__form">
				<p className="muted">
					{t(
						'GRPO 는 정답이 정해진 문제가 있어야 해요. 줄마다 질문과 정답을 적은 jsonl 을 lm/grpo/ 에 두면 골라져요.',
						'GRPO needs problems with known answers. A jsonl with a question and an answer per line in lm/grpo/ shows up here.',
					)}
				</p>
				{vision && (
					<p className="muted">
						{t(
							'이미지 학습(VLM) 모델이라 질문 user 줄에 "image" (데이터 폴더 기준 경로) 가 있어야 해요.',
							'This is an image (VLM) model, so the question\'s user line needs an "image" path (from the data folder).',
						)}
					</p>
				)}
				<CodeBlock>{vision ? IMAGE_SHAPE : SHAPE}</CodeBlock>
				<div>
					<Button onClick={() => void make()}>
						{vision
							? t('이미지 예시 문제 만들기 (두 색 그림 · 학습 96 + 평가 16)', 'Make image sample problems (two-color pictures · 96 train + 16 eval)')
							: t('예시 문제 만들기 (두 자리 수 곱셈 400 + 평가 40)', 'Make sample problems (400 two-digit products + 40 eval)')}
					</Button>
				</div>
				<GrpoHubImport
					vision={vision}
					onMade={(made) =>
					{
						change({ train: made.train, eval: made.eval ?? '', count: null });
						onMade();
					}}
				/>
				{(error || preview.error) && <Alert>{error || preview.error}</Alert>}
				{recipe.count !== null && recipe.train && (
					<p>{t(`문제 ${recipe.count.toLocaleString()}개 · 앞쪽 문제`, `${recipe.count.toLocaleString()} problems · first ones`)}</p>
				)}
				{preview.problems.length > 0 && <ProblemList problems={preview.problems} />}
			</div>
		</Card>
	);
}
