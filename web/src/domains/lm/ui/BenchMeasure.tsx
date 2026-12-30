import { type ReactElement, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Badge, Button, Card, DataTable, Field } from '@/shared/ui';

import { addAlias, measureModel, removeAlias } from '../api/benchApi';
import { type Bench, boardBenchmarks } from '../model/bench';

/** 처음 고를 평가 대화예요 (빠른 시작 · SFT 가 받는 한국어 대화). */
const EVAL_CHATS = 'lm/sft/aya-ko/eval.jsonl';

const STATUS_TONE: Record<string, 'success' | 'warning' | 'neutral'> = {
	done: 'success',
	failed: 'warning',
};

/** 이 PC 에서 직접 재기예요: 공개 모델을 같은 평가 대화로 재서 bits per byte 를 리더보드에 넣어요. */
export function MeasureCard(
	{ bench, models, onChange }: { bench: Bench; models: string[]; onChange: () => void },
): ReactElement
{
	const [model, setModel] = useState('');
	const [data, setData] = useState(EVAL_CHATS);
	const [error, setError] = useState('');
	const picked = model || models[0] || '';
	const send = (): void =>
	{
		measureModel(picked, data.trim())
			.then(() =>
			{
				setError('');
				onChange();
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	return (
		<Card title={t('이 PC 에서 직접 재기', 'Measure on this PC')}>
			<div className="lm-chat__form">
				<p className="muted">
					{t(
						'같은 평가 대화의 답을 모델마다 얼마나 그럴듯하게 보는지 재요 (GPU 작업, 처음이면 모델을 받아요). 토크나이저가 달라도 견주게 perplexity 대신 답 글 바이트당 비트(bits per byte)로 적고, 낮을수록 좋아요.',
						'Measures how likely each model finds the answers of the same eval chats (a GPU job, downloads the model the first time). To compare across tokenizers it records bits per byte of answer text instead of perplexity; lower is better.',
					)}
				</p>
				<div className="lm-steps__row">
					<Field label={t('모델', 'Model')}>
						<select value={picked} onChange={(event) => setModel(event.target.value)}>
							{models.map((name) => <option key={name} value={name}>{name}</option>)}
						</select>
					</Field>
					<Field label={t('평가 대화 (데이터 폴더 기준)', 'Eval chats (in the data folder)')} hint={t('4단계에서 받거나 만든 .jsonl', 'A .jsonl fetched or made in step 4')}>
						<input value={data} onChange={(event) => setData(event.target.value)} />
					</Field>
				</div>
				<div><Button variant="primary" disabled={!picked || !data.trim().endsWith('.jsonl')} onClick={send}>{t('재기 줄 세우기', 'Queue measuring')}</Button></div>
				{error && <Alert tone="error">{error}</Alert>}
				{bench.jobs.length > 0 && (
					<DataTable label={t('재는 작업', 'Measuring jobs')}>
						<thead>
							<tr>
								<th scope="col">{t('작업', 'Job')}</th>
								<th scope="col">{t('모델', 'Model')}</th>
								<th scope="col">{t('평가 대화', 'Eval chats')}</th>
								<th scope="col">{t('상태', 'Status')}</th>
							</tr>
						</thead>
						<tbody>
							{bench.jobs.map((job) => (
								<tr key={job.id}>
									<td className="mono">#{job.id}</td>
									<td className="mono">{job.input.model}</td>
									<td className="mono">{job.input.data}</td>
									<td title={job.error ?? ''}><Badge tone={STATUS_TONE[job.status] ?? 'neutral'}>{job.status}</Badge></td>
								</tr>
							))}
						</tbody>
					</DataTable>
				)}
			</div>
		</Card>
	);
}

/** 벤치마크 이름 묶기예요: 카드마다 다르게 적은 같은 벤치마크(MMLU · MMLU (5-shot))를 한 줄로 봐요. */
export function AliasCard({ bench, onChange }: { bench: Bench; onChange: () => void }): ReactElement
{
	const names = boardBenchmarks(bench.scores).map(({ label }) => label);
	const option = (label: string): ReactElement => (
		<option key={label} value={label}>{label}</option>
	);
	const [name, setName] = useState('');
	const [canonical, setCanonical] = useState('');
	const [error, setError] = useState('');
	const from = name || names[0] || '';
	const to = canonical || names.find((other) => other !== from) || '';
	const run = (work: Promise<unknown>): void =>
	{
		work.then(() =>
		{
			setError('');
			onChange();
		}).catch((reason: unknown) => setError(errorText(reason)));
	};
	const merged = Object.entries(bench.aliases);
	return (
		<Card title={t('벤치마크 이름 묶기', 'Merge benchmark names')}>
			<div className="lm-chat__form">
				<p className="muted">
					{t(
						'대소문자 · 띄어쓰기만 다른 이름은 저절로 묶여요. 그 밖에 같은 벤치마크인데 이름이 다르면 (MMLU · MMLU (5-shot)) 여기서 묶어요. 설정이 정말 같은지는 메모를 보고 사람이 정해요.',
						'Names that differ only in case or spacing merge on their own. Merge other names for the same benchmark here (MMLU · MMLU (5-shot)). Check the notes to decide whether the setups really match.',
					)}
				</p>
				<div className="lm-steps__row">
					<Field label={t('이 이름을', 'This name')}>
						<select value={from} onChange={(event) => setName(event.target.value)}>
							{names.map(option)}
						</select>
					</Field>
					<Field label={t('이 이름과 같은 것으로', 'counts as')}>
						<select value={to} onChange={(event) => setCanonical(event.target.value)}>
							{names.filter((label) => label !== from).map(option)}
						</select>
					</Field>
				</div>
				<div><Button disabled={!from || !to} onClick={() => run(addAlias(from, to))}>{t('묶기', 'Merge')}</Button></div>
				{error && <Alert tone="error">{error}</Alert>}
				{merged.length > 0 && (
					<DataTable label={t('묶은 이름', 'Merged names')}>
						<tbody>
							{merged.map(([key, label]) => (
								<tr key={key}>
									<td className="mono">{key}</td>
									<td>→ {label}</td>
									<td><Button onClick={() => run(removeAlias(key))}>{t('풀기', 'Unmerge')}</Button></td>
								</tr>
							))}
						</tbody>
					</DataTable>
				)}
			</div>
		</Card>
	);
}
