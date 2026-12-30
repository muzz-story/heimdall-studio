import { type ReactElement, useEffect, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Button, Field } from '@/shared/ui';

import { type Columns, fetchColumns, importProblems, type ProblemsMade } from '../api/grpoApi';
import { HubRow } from './HubRow';

const IMAGE_WORDS = ['image', 'img', 'picture', '이미지'];

/** 이름이 question · answer 와 비슷한 열을 먼저 골라 둬요 (GSM8K 등은 그대로 맞아요). */
function guess(keys: string[], words: string[]): string
{
	return keys.find((key) => words.includes(key.toLowerCase())) ?? '';
}

interface ImportProps
{
	onMade: (made: ProblemsMade) => void;
	/** 이미지 학습(VLM) 모델이면 이미지 열도 골라요. */
	vision: boolean;
}

/**
 * Hugging Face 데이터셋에서 GRPO 문제를 받아요: 줄 받기(CPU 작업) → 질문 · 정답 열 고르기 → lm/grpo/<이름>/ 로 쓰기.
 * @param onMade 만든 train · eval 경로를 넘겨요.
 */
export function GrpoHubImport({ onMade, vision }: ImportProps): ReactElement
{
	const [path, setPath] = useState('');
	const [columns, setColumns] = useState<Columns | null>(null);
	const [error, setError] = useState('');
	useEffect(() =>
	{
		if (!path)
		{
			return;
		}
		fetchColumns(path)
			.then(setColumns)
			.catch((reason: unknown) => setError(errorText(reason)));
	}, [path]);
	return (
		<>
			<HubRow onFetched={setPath} />
			{error && <Alert>{error}</Alert>}
			{columns && (
				<ColumnPick
					path={path}
					columns={columns}
					vision={vision}
					onMade={onMade}
					onError={setError}
				/>
			)}
		</>
	);
}

interface PickProps
{
	path: string;
	columns: Columns;
	vision: boolean;
	onMade: (made: ProblemsMade) => void;
	onError: (error: string) => void;
}

/** 질문 · 정답 열과 이름을 고르고 문제 파일을 만들어요. */
function ColumnPick({ path, columns, vision, onMade, onError }: PickProps): ReactElement
{
	const questionWords = ['question', 'problem', 'query', 'prompt', '질문'];
	const [question, setQuestion] = useState(guess(columns.keys, questionWords));
	const [answer, setAnswer] = useState(guess(columns.keys, ['answer', 'solution', 'label', '정답', '답']));
	const [image, setImage] = useState(vision ? guess(columns.keys, IMAGE_WORDS) : '');
	const [name, setName] = useState(path.split('/').pop()?.replace(/\.jsonl$/, '') ?? '');
	const [made, setMade] = useState<ProblemsMade | null>(null);
	const make = async (): Promise<void> =>
	{
		try
		{
			const result = await importProblems(path, question, answer, name, image);
			setMade(result);
			onMade(result);
			onError('');
		}
		catch (reason)
		{
			onError(errorText(reason));
		}
	};
	const pick = (label: string, value: string, set: (key: string) => void): ReactElement => (
		<Field label={label} hint={columns.first[value]?.slice(0, 80)}>
			<select className="mono" value={value} onChange={(event) => set(event.target.value)}>
				<option value="">{t('고르기', 'Pick one')}</option>
				{columns.keys.map((key) => <option key={key} value={key}>{key}</option>)}
			</select>
		</Field>
	);
	return (
		<div className="lm-chat__form">
			<p className="muted">{t(`받은 줄 ${columns.count.toLocaleString()}개 · 정답이 "풀이 … #### 72" 모양이면 #### 뒤로 채점해요`, `${columns.count.toLocaleString()} rows · an answer like "work … #### 72" is scored on what follows ####`)}</p>
			<div className="lm-steps__row">
				{pick(t('질문 열', 'Question column'), question, setQuestion)}
				{pick(t('정답 열', 'Answer column'), answer, setAnswer)}
				{vision && pick(t('이미지 열', 'Image column'), image, setImage)}
				<Field label={t('만들 이름 (lm/grpo/<이름>/)', 'Name (lm/grpo/<name>/)')}>
					<input className="mono" value={name} onChange={(event) => setName(event.target.value.trim())} />
				</Field>
				<Button
					variant="primary"
					disabled={![question, answer, name, vision ? image : 'none'].every(Boolean)}
					onClick={() => void make()}
				>
					{t('문제 파일 만들기 (평가 10% 떼기)', 'Make problem files (hold out 10% for eval)')}
				</Button>
			</div>
			{made && (
				<p>{t(`학습 ${made.train_count}문제 · 평가 ${made.eval_count ?? 0}문제 · 빈 칸이라 뺀 줄 ${made.skipped}개`, `${made.train_count} train · ${made.eval_count ?? 0} eval problems · ${made.skipped} rows skipped (empty)`)}</p>
			)}
		</div>
	);
}
