import { type ReactElement, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Button, Card, ChipGroup, Field, ToggleChip } from '@/shared/ui';

import { createAndTrainLm } from '../api/lmApi';
import { configOf, evalBeside, type NewRun } from '../model/train';
import type { LmKind, LmSources } from '../model/types';

/** 처음 고른 값이에요. 학습 코어 기본값과 같아요 (처음부터 8,000 스텝 · SFT 3 에폭). */
const FIRST: Record<LmKind, number> = { pretrain: 8000, sft: 3 };

interface FieldsProps
{
	run: NewRun;
	change: (values: Partial<NewRun>) => void;
	sources: LmSources;
	/** 고른 평가 파일 (안 골랐으면 학습 파일 옆의 eval.jsonl). */
	evalData: string;
}

/** 데이터 파일 고르기예요. */
interface PathSelectProps
{
	value: string;
	paths: string[];
	onPick: (path: string) => void;
}

function PathSelect({ value, paths, onPick }: PathSelectProps): ReactElement
{
	return (
		<select className="mono" value={value} onChange={(event) => onPick(event.target.value)}>
			{paths.map((path) => <option key={path} value={path}>{path}</option>)}
		</select>
	);
}

/** SFT 칸이에요: 베이스 모델 · 학습 대화 · 평가 대화. */
function SftFields({ run, change, sources, evalData }: FieldsProps): ReactElement
{
	const others = sources.chats.filter((path) => path !== run.data);
	return (
		<>
			<Field
				label={t('베이스 모델', 'Base model')}
				hint={t('Hugging Face 이름이나 데이터 폴더 안 경로', 'Hugging Face name or a path inside the data folder')}
			>
				<input className="mono" value={run.base} onChange={(event) => change({ base: event.target.value })} />
			</Field>
			<Field label={t('학습 대화', 'Training chats')}>
				<PathSelect value={run.data} paths={sources.chats} onPick={(data) => change({ data, evalData: '' })} />
			</Field>
			<Field
				label={t('평가 대화', 'Eval chats')}
				hint={t('학습에 섞지 않고 체크포인트마다 손실만 재요', 'Never trained on; only its loss is measured at each checkpoint')}
			>
				<select className="mono" value={evalData} onChange={(event) => change({ evalData: event.target.value })}>
					<option value="">{t('없음', 'None')}</option>
					{others.map((path) => <option key={path} value={path}>{path}</option>)}
				</select>
			</Field>
		</>
	);
}

/** 처음부터 학습 칸이에요: 프리셋 · 토큰 데이터셋. */
function PretrainFields({ run, change, sources }: FieldsProps): ReactElement
{
	return (
		<>
			<ChipGroup label={t('프리셋', 'Preset')} showLabel>
				<ToggleChip pressed={run.preset === 'modern'} onClick={() => change({ preset: 'modern' })}>Modern</ToggleChip>
				<ToggleChip pressed={run.preset === 'gpt2'} onClick={() => change({ preset: 'gpt2' })}>GPT-2</ToggleChip>
			</ChipGroup>
			<Field label={t('토큰 데이터셋', 'Token dataset')}>
				<PathSelect
					value={run.data}
					paths={sources.datasets}
					onPick={(data) => change({ data })}
				/>
			</Field>
		</>
	);
}

/** 고를 데이터가 없을 때 어디에 두면 되는지 알려줘요. */
function NoData({ kind }: { kind: LmKind }): ReactElement
{
	return (
		<Alert tone="info">
			{kind === 'sft'
				? t('데이터 폴더 lm/sft/ 에 대화 jsonl 이 없어요.', 'No chat jsonl in lm/sft/ of the data folder.')
				: t(
					'데이터 폴더 lm/datasets/ 에 토큰 데이터셋이 없어요 (heimdall-lm dataset).',
					'No token dataset in lm/datasets/ of the data folder (heimdall-lm dataset).',
				)}
		</Alert>
	);
}

/** 숫자 칸 값이에요. 비었거나 0 이하면 1 이에요. */
function atLeastOne(value: string): number
{
	return Math.max(1, Math.floor(Number(value)) || 1);
}

function firstRun(sources: LmSources): NewRun
{
	return {
		kind: 'sft',
		data: sources.chats.find((path) => path.endsWith('train.jsonl')) ?? sources.chats[0] ?? '',
		evalData: '',
		preset: 'modern',
		base: 'Qwen/Qwen3-0.6B',
		length: FIRST.sft,
		note: '',
	};
}

interface NewRunCardProps
{
	sources: LmSources;
	/** 만든 뒤 그 실험을 보여줘요. */
	onCreated: (experiment: number) => void;
}

/** 새 학습을 만드는 카드예요. 5단계 파라미터 화면이 생기기 전까지 꼭 필요한 칸만 있어요. */
export function NewRunCard({ sources, onCreated }: NewRunCardProps): ReactElement
{
	const [run, setRun] = useState(() => firstRun(sources));
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState('');
	const sft = run.kind === 'sft';
	const choices = sft ? sources.chats : sources.datasets;
	const evalData = run.evalData || evalBeside(run.data, sources.chats);
	const change = (values: Partial<NewRun>): void => setRun({ ...run, ...values });
	const pick = (kind: LmKind): void =>
	{
		const list = kind === 'pretrain' ? sources.datasets : sources.chats;
		change({ kind, data: list[0] ?? '', evalData: '', length: FIRST[kind] });
	};
	const start = (): void =>
	{
		setBusy(true);
		createAndTrainLm(run.kind, configOf({ ...run, evalData }), run.note)
			.then(onCreated)
			.catch((reason: unknown) => setError(errorText(reason)))
			.finally(() => setBusy(false));
	};
	const fields = { run, change, sources, evalData };
	return (
		<Card title={t('새 학습', 'New training')}>
			<div className="lm-train__form">
				<ChipGroup label={t('학습 종류', 'Training kind')} showLabel>
					<ToggleChip pressed={sft} onClick={() => pick('sft')}>{t('SFT (공개 모델 다듬기)', 'SFT (fine-tune)')}</ToggleChip>
					<ToggleChip pressed={!sft} onClick={() => pick('pretrain')}>{t('처음부터 학습 (from scratch)', 'From scratch')}</ToggleChip>
				</ChipGroup>
				{sft ? <SftFields {...fields} /> : <PretrainFields {...fields} />}
				<Field label={sft ? t('에폭', 'Epochs') : t('스텝', 'Steps')}>
					<input
						type="number"
						min={1}
						className="mono"
						value={run.length}
						onChange={(event) => change({ length: atLeastOne(event.target.value) })}
					/>
				</Field>
				<Field label={t('메모', 'Note')}>
					<input
						value={run.note}
						placeholder={t('무엇을 해 보는지 한 줄', 'What you are trying, in one line')}
						onChange={(event) => change({ note: event.target.value })}
					/>
				</Field>
				{choices.length === 0 && <NoData kind={run.kind} />}
				{error && <Alert>{error}</Alert>}
				<Button disabled={busy || !run.data} onClick={start}>{t('만들고 학습 시작', 'Create and start training')}</Button>
			</div>
		</Card>
	);
}
