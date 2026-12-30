import './LmBenchPage.css';

import { type ReactElement, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Button, Card, Checkbox, DataTable, Field } from '@/shared/ui';

import { addScores, fetchCard, type ScoreInput } from '../api/benchApi';
import {
	type BenchScore,
	type CardRow,
	cardRows,
	type CardTable,
	guessNameColumn,
	guessScoreColumn,
	type ModelCard,
	parseScore,
	startsOn,
} from '../model/bench';

/** 표마다 고른 것이에요: 가져올지 · 이름 열 · 점수 열. */
interface Pick
{
	on: boolean;
	name: number;
	score: number | null;
}

const cardUrl = (model: string): string => `https://huggingface.co/${model}`;

/** 이름 열을 바꿔요. */
const withName = (pick: Pick, value: string): Pick => ({ ...pick, name: Number(value) });

/** 점수 열을 바꿔요. "없음" 이면 그 표는 가져오지 않아요. */
const withScore = (pick: Pick, value: string): Pick =>
	(value === '' ? { ...pick, on: false, score: null } : { ...pick, on: true, score: Number(value) });

/** 숫자가 든 열만 점수 열 후보예요. */
const numberColumns = (table: CardTable): number[] => table.headers.map((_, index) => index)
	.filter((index) => table.rows.some((row) => parseScore(row[index] ?? '') !== null));

/** 고른 표 · 열에서 가져올 점수예요. 여러 표에 같은 이름이 있으면 앞 표 것을 써요. */
function picked(card: ModelCard, picks: Pick[]): (CardRow & { title: string })[]
{
	const rows: (CardRow & { title: string })[] = [];
	card.tables.forEach((table, index) =>
	{
		const pick = picks[index];
		if (pick?.on && pick.score !== null)
		{
			const fresh = cardRows(table, pick.name, pick.score)
				.filter((row) => !rows.some((done) => done.benchmark === row.benchmark));
			rows.push(...fresh.map((row) => ({ ...row, title: table.title })));
		}
	});
	return rows;
}

interface TableProps
{
	table: CardTable;
	pick: Pick;
	onChange: (pick: Pick) => void;
}

/** 카드의 표 하나예요: 가져올지 · 이름 열 · 이 모델 점수 열을 골라요. */
function TablePick({ table, pick, onChange }: TableProps): ReactElement
{
	const scores = numberColumns(table);
	const title = table.title || t('제목 없는 표', 'Untitled table');
	return (
		<div className="lm-card-import__table">
			<Checkbox
				checked={pick.on}
				disabled={pick.score === null}
				onChange={(event) => onChange({ ...pick, on: event.target.checked })}
				label={(
					<>
						<b>{title}</b> <span className="muted">{t(`${table.rows.length}줄`, `${table.rows.length} rows`)}</span>
					</>
				)}
			/>
			<div className="lm-steps__row">
				<Field label={t('이름 열', 'Name column')}>
					<select
						value={pick.name}
						onChange={(event) => onChange(withName(pick, event.target.value))}
					>
						{table.headers.map((header, index) => <option key={index} value={index}>{header || `#${index + 1}`}</option>)}
					</select>
				</Field>
				<Field label={t('이 모델 점수 열', 'This model\'s column')}>
					<select value={pick.score ?? ''} onChange={(event) => onChange(withScore(pick, event.target.value))}>
						<option value="">{t('없음', 'None')}</option>
						{scores.map((index) => <option key={index} value={index}>{table.headers[index] || `#${index + 1}`}</option>)}
					</select>
				</Field>
			</div>
		</div>
	);
}

/** 카드를 읽은 결과 한 줄 알림이에요 (승인 모델 · 표 없음). */
function CardNote({ card }: { card: ModelCard }): ReactElement | null
{
	if (card.gated)
	{
		return (
			<Alert tone="info">
				{t('승인이 필요한 모델이에요. 설정에 HF 토큰을 넣고 약관에 동의하면 읽혀요.', 'This model is gated. Add an HF token in Settings and accept its terms to read it.')}
			</Alert>
		);
	}
	if (card.tables.length === 0)
	{
		return (
			<Alert tone="info">
				{t('이 모델 카드에는 점수 표가 없어요 (Qwen3 처럼 기술 보고서에만 있는 곳도 있어요). 아래에서 출처와 같이 직접 적어요.', 'This card has no score tables (some makers, like Qwen3, publish them only in a tech report). Type them in below with the source.')}
			</Alert>
		);
	}
	return null;
}

type Row = CardRow & { title: string };

interface PreviewProps
{
	rows: Row[];
	have: Set<string>;
	onSave: () => void;
}

/** 가져올 점수 미리보기 · 저장 단추예요. 같은 출처로 이미 있는 것은 흐리게 두고 빼요. */
function Preview({ rows, have, onSave }: PreviewProps): ReactElement | null
{
	if (rows.length === 0)
	{
		return null;
	}
	const fresh = rows.filter((row) => !have.has(row.benchmark)).length;
	return (
		<>
			<DataTable label={t('가져올 점수', 'Scores to import')}>
				<thead>
					<tr>
						<th scope="col">{t('벤치마크', 'Benchmark')}</th>
						<th scope="col" className="data-table__num">{t('점수', 'Score')}</th>
						<th scope="col">{t('표 · 메모', 'Table · note')}</th>
					</tr>
				</thead>
				<tbody>
					{rows.map((row) =>
					{
						const old = have.has(row.benchmark);
						const note = [row.title, row.note, old ? t('이미 있어요', 'already saved') : ''];
						return (
							<tr key={row.benchmark} className={old ? 'muted' : undefined}>
								<td>{row.benchmark}</td>
								<td className="data-table__num">{row.score}</td>
								<td className="muted">{note.filter(Boolean).join(' · ')}</td>
							</tr>
						);
					})}
				</tbody>
			</DataTable>
			<div>
				<Button variant="primary" disabled={fresh === 0} onClick={onSave}>
					{t(`${fresh}개 저장`, `Save ${fresh}`)}
				</Button>
			</div>
		</>
	);
}

/** 카드를 읽고 표마다 어림한 열을 골라 둬요. */
function guessPicks(card: ModelCard, model: string): Pick[]
{
	return card.tables.map((table) =>
	{
		const score = guessScoreColumn(table, model);
		return { on: startsOn(table, model, score), name: guessNameColumn(table), score };
	});
}

const EMPTY_PICK: Pick = { on: false, name: 0, score: null };

interface ImportProps
{
	models: readonly string[];
	scores: readonly BenchScore[];
	onSaved: () => void;
}

/** 모델 카드(만든 곳이 적은 표)에서 점수를 가져와요. 사람이 열을 확인한 뒤에만 저장해요. */
export function BenchCardImport({ models, scores, onSaved }: ImportProps): ReactElement
{
	const [model, setModel] = useState('');
	const [card, setCard] = useState<ModelCard | null>(null);
	const [picks, setPicks] = useState<Pick[]>([]);
	const [error, setError] = useState('');
	const [saved, setSaved] = useState('');
	const name = model || models[0] || '';
	const fail = (reason: unknown): void => setError(errorText(reason));
	const read = (): void =>
	{
		setSaved('');
		fetchCard(name)
			.then((found) =>
			{
				setCard(found);
				setPicks(guessPicks(found, name));
				setError('');
			})
			.catch(fail);
	};
	const mine = scores.filter((score) => score.model === name && score.source === cardUrl(name));
	const have = new Set(mine.map((score) => score.benchmark));
	const rows = card ? picked(card, picks) : [];
	const save = (): void =>
	{
		const body: ScoreInput[] = rows.filter((row) => !have.has(row.benchmark)).map((row) => ({
			model: name,
			benchmark: row.benchmark,
			score: row.score,
			source: cardUrl(name),
			note: [t('모델 카드', 'Model card'), row.title, row.note].filter(Boolean).join(' · ').slice(0, 200),
		}));
		addScores(body)
			.then(({ added }) =>
			{
				setCard(null);
				setSaved(t(`${name} 점수 ${added}개를 저장했어요.`, `Saved ${added} scores for ${name}.`));
				onSaved();
			})
			.catch(fail);
	};
	const choose = (value: string): void =>
	{
		setModel(value);
		setCard(null);
	};
	return (
		<Card title={t('모델 카드에서 가져오기', 'Import from the model card')}>
			<p className="muted">
				{t(
					'모델을 만든 곳이 Hugging Face 모델 카드에 적은 점수 표를 읽어요. 이 모델 열을 어림해 골라 두니, 표 제목 · 열을 확인하고 저장해요. 출처는 모델 카드 주소로 남아요.',
					'Reads the score tables the maker put on the Hugging Face model card. This model\'s column is guessed for you; check each table and column before saving. The source stays the model card URL.',
				)}
			</p>
			<div className="lm-steps__row">
				<Field label={t('모델', 'Model')}>
					<select className="mono" value={name} onChange={(event) => choose(event.target.value)}>
						{models.map((option) => (
							<option key={option} value={option}>{option}</option>
						))}
					</select>
				</Field>
			</div>
			<div><Button onClick={read} disabled={!name}>{t('모델 카드 읽기', 'Read model card')}</Button></div>
			{error && <Alert tone="error">{error}</Alert>}
			{saved && <Alert tone="info">{saved}</Alert>}
			{card && <CardNote card={card} />}
			{card?.tables.map((table, index) => (
				<TablePick
					key={index}
					table={table}
					pick={picks[index] ?? EMPTY_PICK}
					onChange={(pick) => setPicks(picks.with(index, pick))}
				/>
			))}
			<Preview rows={rows} have={have} onSave={save} />
		</Card>
	);
}
