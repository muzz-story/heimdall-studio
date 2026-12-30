import './LmSteps.css';
import './LmBenchPage.css';

import { type ReactElement, useState } from 'react';

import { useEnv } from '@/domains/environment';
import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { formatBytes } from '@/shared/lib/format';
import { Alert, Badge, Button, Card, DataTable, Field, PageHeader, TechNote, TechNoteGrid } from '@/shared/ui';

import { addBenchModel, addScore, fetchBench, removeBenchModel, removeScore } from '../api/benchApi';
import { useFetched } from '../hooks/useFetched';
import { type SpecState, useSpecs } from '../hooks/useSpecs';
import { type Bench, benchList, DEFAULT_BENCH, fitsOf, scoreGrid, type Spec } from '../model/bench';
import { BenchBoard, ScoreLink } from './BenchBoard';
import { BenchCardImport } from './BenchCardImport';
import { AliasCard, MeasureCard } from './BenchMeasure';
import { FitCell } from './LmEnvPage';

/** 예시로 보여 줄 벤치마크 이름이에요 (자유롭게 적어도 돼요). */
const BENCHMARKS = ['KMMLU', 'HAE-RAE', 'MMLU', 'MMLU-Pro', 'GSM8K', 'HumanEval', 'MMMU'];

const count = (value: number | null): string => (value === null ? '—' : value.toLocaleString());

/** 파라미터 수를 B · M 단위로 보여요. */
function paramsText(params: number | null): string
{
	if (params === null)
	{
		return '—';
	}
	// 999.9M 처럼 반올림하면 1000M 이 되는 값도 B 로 보여요
	return params >= 0.9995e9 ? `${(params / 1e9).toFixed(1)}B` : `${Math.round(params / 1e6)}M`;
}

/** 구조 칸이에요: dense · MoE(전문가 × 고르는 수) · 레이어 · 헤드/KV. */
function shapeText(spec: Spec): string
{
	if (!spec.config)
	{
		return t('승인 모델 · HF 토큰이 있어야 보여요', 'Gated · needs an HF token');
	}
	const kind = spec.experts ? `MoE ${spec.experts}×${spec.experts_per_token ?? '?'}` : 'dense';
	return `${kind} · ${count(spec.layers)}L · ${count(spec.hidden)} · ${count(spec.heads)}/${count(spec.kv_heads)}`;
}

/** 모델 이름 칸이에요: Hugging Face 주소 · 이미지 · 승인 표시 · 읽기 실패. */
function NameCell(
	{ name, spec, error }: { name: string; spec: Spec | null; error: string },
): ReactElement
{
	return (
		<td>
			<a className="mono" href={`https://huggingface.co/${name}`} target="_blank" rel="noreferrer">{name}</a>
			{spec?.vision && <> <Badge tone="primary">{t('이미지', 'Image')}</Badge></>}
			{spec?.gated && <> <Badge tone="neutral">{t('승인', 'Gated')}</Badge></>}
			{error && <p className="muted">{error}</p>}
		</td>
	);
}

/** 구조 칸들이에요 (파라미터 · 구조 · 컨텍스트 · 어휘 · 라이선스 · 받는 크기). */
function SpecCells({ spec }: { spec: Spec | null }): ReactElement
{
	if (!spec)
	{
		return <><td className="mono">…</td><td colSpan={5} /></>;
	}
	return (
		<>
			<td className="mono">{paramsText(spec.params)}</td>
			<td className="mono">{shapeText(spec)}</td>
			<td className="mono">{count(spec.context)}</td>
			<td className="mono">{count(spec.vocab)}</td>
			<td>{spec.license ?? '—'}</td>
			<td className="mono">{spec.bytes ? formatBytes(spec.bytes) : '—'}</td>
		</>
	);
}

interface RowProps
{
	name: string;
	state: SpecState | undefined;
	vram: number | undefined;
	ram: number;
	removable: boolean;
	onRemove: () => void;
}

/** 표의 한 줄이에요. 아직 못 읽은 모델은 … 으로 보여요. */
function SpecRow({ name, state, vram, ram, removable, onRemove }: RowProps): ReactElement
{
	const spec = state?.spec ?? null;
	const error = state?.error ?? '';
	const fits = spec ? fitsOf(spec, vram, ram) : null;
	return (
		<tr>
			<NameCell name={name} spec={spec} error={error} />
			<SpecCells spec={spec} />
			<td><FitCell fit={fits?.qlora} /></td>
			<td><FitCell fit={fits?.lora} /></td>
			<td><FitCell fit={fits?.gguf} /></td>
			<td>{removable && <Button onClick={onRemove}>{t('빼기', 'Remove')}</Button>}</td>
		</tr>
	);
}

/** 모델을 더하는 칸이에요. 서버가 Hugging Face 에 있는지 먼저 확인해요. */
function AddModel({ onAdded }: { onAdded: () => void }): ReactElement
{
	const [name, setName] = useState('');
	const [error, setError] = useState('');
	const add = (): void =>
	{
		addBenchModel(name.trim())
			.then(() =>
			{
				setName('');
				setError('');
				onAdded();
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	return (
		<div className="lm-chat__form">
			<Field label={t('Hugging Face 모델 이름', 'Hugging Face model name')} hint={t('조직/이름, 예: Qwen/Qwen3-4B', 'org/name, e.g. Qwen/Qwen3-4B')}>
				<input value={name} onChange={(event) => setName(event.target.value)} placeholder="org/model" />
			</Field>
			<div><Button disabled={!name.trim()} onClick={add}>{t('비교에 더하기', 'Add to compare')}</Button></div>
			{error && <Alert tone="error">{error}</Alert>}
		</div>
	);
}

/** 구조 · 이 PC 판정 표예요. */
interface SpecTableProps
{
	bench: Bench;
	specs: ReadonlyMap<string, SpecState>;
	vram: number | undefined;
	onChange: () => void;
}

function SpecTable({ bench, specs, vram, onChange }: SpecTableProps): ReactElement
{
	const remove = (name: string): void =>
	{
		void removeBenchModel(name).then(onChange);
	};
	return (
		<Card title={t('구조 · 이 PC 에서 되나요', 'Specs · does it fit this PC')}>
			<p className="muted">
				{t(
					`학습은 기본 레시피(컨텍스트 1,024 · 배치 2) 예상 VRAM 을 GPU ${vram ?? '?'}GB 에, CPU 채팅은 GGUF Q4_K_M 크기 + 1GB 를 메모리 ${bench.ram_gb.toFixed(0)}GB 에 견줘요.`,
					`Training compares the default recipe (context 1,024 · batch 2) VRAM estimate with ${vram ?? '?'}GB GPU; CPU chat compares GGUF Q4_K_M size + 1GB with ${bench.ram_gb.toFixed(0)}GB RAM.`,
				)}
			</p>
			<DataTable label={t('공개 모델 구조', 'Open model specs')}>
				<thead>
					<tr>
						<th scope="col">{t('모델', 'Model')}</th>
						<th scope="col">{t('파라미터', 'Params')}</th>
						<th scope="col">{t('구조 · 레이어 · 폭 · 헤드/KV', 'Shape · layers · width · heads/KV')}</th>
						<th scope="col">{t('컨텍스트', 'Context')}</th>
						<th scope="col">{t('어휘', 'Vocab')}</th>
						<th scope="col">{t('라이선스', 'License')}</th>
						<th scope="col">{t('받는 크기', 'Download')}</th>
						<th scope="col">QLoRA</th>
						<th scope="col">LoRA</th>
						<th scope="col">{t('CPU 채팅', 'CPU chat')}</th>
						<th scope="col"><span className="sr-only">{t('빼기', 'Remove')}</span></th>
					</tr>
				</thead>
				<tbody>
					{benchList(bench.models).map((name) => (
						<SpecRow
							key={name}
							name={name}
							state={specs.get(name)}
							vram={vram}
							ram={bench.ram_gb}
							removable={!DEFAULT_BENCH.includes(name)}
							onRemove={() => remove(name)}
						/>
					))}
				</tbody>
			</DataTable>
			<AddModel onAdded={onChange} />
		</Card>
	);
}

/** 벤치마크 × 모델 점수 표예요. 점수를 누르면 출처가 열려요. */
function ScoreTable(
	{ bench, onChange }: { bench: Bench; onChange: () => void },
): ReactElement | null
{
	const grid = scoreGrid(bench.scores);
	const models = [...new Set(bench.scores.map((score) => score.model))];
	if (grid.size === 0)
	{
		return <p className="muted">{t('아직 적어 둔 점수가 없어요.', 'No scores yet.')}</p>;
	}
	return (
		<DataTable label={t('공개 벤치마크 점수', 'Published benchmark scores')}>
			<thead>
				<tr>
					<th scope="col">{t('벤치마크', 'Benchmark')}</th>
					{models.map((model) => <th key={model} scope="col" className="mono">{model.split('/').pop()}</th>)}
				</tr>
			</thead>
			<tbody>
				{[...grid].map(([benchmark, row]) => (
					<tr key={benchmark}>
						<th scope="row">{benchmark}</th>
						{models.map((model) =>
						{
							const cell = row.get(model);
							return (
								<td key={model} className="mono">
									{cell
										? (
											<>
												<ScoreLink score={cell} />
												{' '}<Button onClick={() => void removeScore(cell.id).then(onChange)}>{t('지우기', 'Delete')}</Button>
											</>
										)
										: '—'}
								</td>
							);
						})}
					</tr>
				))}
			</tbody>
		</DataTable>
	);
}

const EMPTY = { model: '', benchmark: '', score: '', source: '', note: '' };

/** 점수 하나를 출처와 같이 적는 칸이에요. */
function ScoreForm({ models, onAdded }: { models: string[]; onAdded: () => void }): ReactElement
{
	const [form, setForm] = useState(EMPTY);
	const [error, setError] = useState('');
	const set = (key: keyof typeof EMPTY) => (event: { target: { value: string } }): void =>
		setForm({ ...form, [key]: event.target.value });
	const model = form.model || models[0] || '';
	const ready = model && form.benchmark.trim() && form.score !== '' && form.source.startsWith('https://');
	const send = (): void =>
	{
		addScore({ ...form, model, score: Number(form.score) })
			.then(() =>
			{
				setForm({ ...EMPTY, model });
				setError('');
				onAdded();
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	return (
		<div className="lm-chat__form">
			<Field label={t('모델', 'Model')}>
				<select value={model} onChange={set('model')}>
					{models.map((name) => <option key={name} value={name}>{name}</option>)}
				</select>
			</Field>
			<Field label={t('벤치마크', 'Benchmark')}>
				<input list="lm-bench-names" value={form.benchmark} onChange={set('benchmark')} maxLength={80} />
			</Field>
			<datalist id="lm-bench-names">{BENCHMARKS.map((name) => <option key={name} value={name} />)}</datalist>
			<Field label={t('점수', 'Score')}>
				<input type="number" step="any" value={form.score} onChange={set('score')} />
			</Field>
			<Field label={t('출처 주소', 'Source URL')} hint={t('모델 카드 · 리더보드 · 논문 (https 만)', 'Model card, leaderboard or paper (https only)')}>
				<input value={form.source} onChange={set('source')} placeholder="https://" />
			</Field>
			<Field label={t('메모', 'Note')} hint={t('shot 수 · 버전 · 설정처럼 같이 견줄 때 필요한 것', 'Shots, version, settings — what you need to compare fairly')}>
				<input value={form.note} onChange={set('note')} maxLength={200} />
			</Field>
			<div><Button variant="primary" disabled={!ready} onClick={send}>{t('점수 적기', 'Add score')}</Button></div>
			{error && <Alert tone="error">{error}</Alert>}
		</div>
	);
}

/** 공개 모델 비교: 벤치마크 리더보드 · 모델 카드에서 점수 가져오기 · 구조 · 이 PC 판정. */
export function LmBenchPage(): ReactElement
{
	const bench = useFetched(fetchBench);
	const { env } = useEnv();
	const vram = env?.gpus[0]?.vram_gb;
	const models = benchList(bench.data?.models ?? []);
	const specs = useSpecs(models);
	return (
		<div className="lm-steps">
			<PageHeader step={t('모델 비교', 'Model compare')} title={t('공개 모델 비교', 'Open model comparison')}>
				{t(
					'베이스로 쓸 공개 모델을 벤치마크 리더보드 · 차트로 줄 세우고, 구조 · 이 PC 에서 되는지를 나란히 봐요. 가중치는 받지 않아요.',
					'Rank open models you could start from on a benchmark leaderboard and charts, next to their specs and whether they fit this PC. No weights are downloaded.',
				)}
			</PageHeader>
			{bench.error && <Alert tone="error">{bench.error}</Alert>}
			{bench.data && (
				<>
					<BenchBoard
						models={models}
						specs={specs}
						scores={bench.data.scores}
						aliases={bench.data.aliases}
					/>
					<BenchCardImport
						models={models}
						scores={bench.data.scores}
						onSaved={bench.reload}
					/>
					<MeasureCard bench={bench.data} models={models} onChange={bench.reload} />
					<Card title={t('점수 직접 적기 · 지우기', 'Type in or delete scores')}>
						<ScoreTable bench={bench.data} onChange={bench.reload} />
						<ScoreForm models={models} onAdded={bench.reload} />
					</Card>
					<AliasCard bench={bench.data} onChange={bench.reload} />
					<SpecTable
						bench={bench.data}
						specs={specs}
						vram={vram}
						onChange={bench.reload}
					/>
				</>
			)}
			<TechNoteGrid>
				<TechNote title={t('점수는 어디서 와요?', 'Where do scores come from?')}>
					{t(
						'모델을 만든 곳이 모델 카드에 적은 표예요 (회사가 직접 잰 값). 카드마다 표 모양이 달라서 이 모델 열을 어림만 하고, 사람이 표 · 열을 확인한 뒤 저장해요. 카드에 없으면 기술 보고서 · 리더보드에서 출처와 같이 직접 적어요.',
						'From the tables the maker put on its model card (numbers the maker measured). Card layouts differ, so the column is only guessed and saved after you check it. When a card has none, type them in from a tech report or leaderboard with the source.',
					)}
				</TechNote>
				<TechNote title={t('같은 벤치마크면 바로 견줘도 돼요?', 'Same benchmark, directly comparable?')}>
					{t(
						'shot 수 · 프롬프트 · 버전이 다르면 같은 이름이어도 몇 점씩 차이 나요. 메모에 설정을 적고, 같은 곳(같은 리더보드)에서 잰 점수끼리 봐요.',
						'Different shots, prompts or versions move scores by several points even under one name. Note the setup and compare scores from the same source.',
					)}
				</TechNote>
				<TechNote title={t('Muse Glimmer 1.5 (30B) 는요?', 'What about Muse Glimmer 1.5 (30B)?')}>
					{t(
						'이미지와 글을 보는 dense 30B 예요. 4bit 로 줄여도 학습은 24GB 이상 GPU 가, CPU 채팅은 메모리 20GB 쯤이 필요해서 이 PC 에서는 비교만 해요. 학습하려면 클라우드로 보내요.',
						'A dense 30B that reads images and text. Even in 4-bit, training needs a 24GB+ GPU and CPU chat about 20GB RAM, so on this PC it is for comparison only. Send training to the cloud.',
					)}
				</TechNote>
			</TechNoteGrid>
		</div>
	);
}
