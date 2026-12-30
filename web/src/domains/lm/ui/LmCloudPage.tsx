import './LmSteps.css';

import { type ReactElement, useCallback, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { formatBytes } from '@/shared/lib/format';
import {
	Alert,
	Button,
	Card,
	CodeBlock,
	DataTable,
	JobStatusBadge,
	PageHeader,
	ProgressBar,
	TechNote,
	TechNoteGrid,
} from '@/shared/ui';

import { fetchPackPreview, type LmPackPreview, makePack, packUrl, uploadResult } from '../api/cloudApi';
import { useFetched } from '../hooks/useFetched';
import { useJobWatch } from '../hooks/useJobWatch';
import { useLmExperiments } from '../hooks/useLmExperiments';
import { experimentTitle } from '../model/train';
import { NumberField } from './NumberField';

const FIELDS: Record<string, string> = {
	train: t('학습 데이터', 'Training data'),
	eval: t('평가 데이터', 'Eval data'),
	adapter: t('시작 어댑터', 'Start adapter'),
	dataset: t('토큰 데이터셋', 'Token dataset'),
};

interface JobRun
{
	job: ReturnType<typeof useJobWatch>;
	error: string;
	start: (run: () => Promise<{ job: number }>) => void;
}

/** 작업 하나를 줄 세우고 끝날 때까지 따라가요. */
function useJob(): JobRun
{
	const [id, setId] = useState<number | null>(null);
	const [error, setError] = useState('');
	const job = useJobWatch(id, () => undefined);
	const start = (run: () => Promise<{ job: number }>): void =>
	{
		setError('');
		run()
			.then((made) => setId(made.job))
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	return { job, error, start };
}

/** 1 패키지 만들기: 들어갈 것 · 크기 · 만들기 · 받기. */
function PackCard({ preview, seed }: { preview: LmPackPreview; seed: number }): ReactElement
{
	const { job, error, start } = useJob();
	const done = job?.status === 'done';
	return (
		<Card title={t('1 패키지 만들기', '1 Make the package')}>
			<DataTable label={t('들어가는 것', 'Contents')}>
				<thead>
					<tr>
						<th scope="col">{t('들어간 것', 'Item')}</th>
						<th scope="col">{t('크기', 'Size')}</th>
					</tr>
				</thead>
				<tbody>
					{preview.parts.map((part) => (
						<tr key={part.field}>
							<td>{FIELDS[part.field] ?? part.field} <span className="mono muted">{part.path}</span></td>
							<td className="mono">{formatBytes(part.bytes)}</td>
						</tr>
					))}
					<tr>
						<td>{t('config.yaml · run.sh · requirements.lock (이 PC 와 같은 버전) · heimdall-lm 소스', 'config.yaml · run.sh · requirements.lock (same versions as this PC) · heimdall-lm source')}</td>
						<td className="mono">&lt; 1 MB</td>
					</tr>
				</tbody>
			</DataTable>
			<p className="muted">
				{t(
					'베이스 모델은 넣지 않고 클라우드에서 허깅페이스로 받아요. 키 · 토큰은 들어가지 않아요.',
					'The base model is not included; the cloud downloads it from Hugging Face. No keys or tokens go in.',
				)}
			</p>
			<div className="lm-chat__form">
				<div>
					{done
						? <a href={packUrl(job.id)} download>{t(`${preview.name}.zip 받기`, `Download ${preview.name}.zip`)}</a>
						: (
							<Button disabled={job?.status === 'queued' || job?.status === 'running'} onClick={() => start(() => makePack(preview.experiment, seed))}>
								{t('패키지 만들기', 'Make package')}
							</Button>
						)}
				</div>
				{job && <p><JobStatusBadge status={job.status} /> {job.error}</p>}
				{error && <Alert>{error}</Alert>}
			</div>
		</Card>
	);
}

/** 2 클라우드에서 돌리기: 한 줄 명령 · run.sh · config.yaml. */
function RunCard({ preview }: { preview: LmPackPreview }): ReactElement
{
	return (
		<Card title={t('2 클라우드에서 돌리기', '2 Run it in the cloud')}>
			<p>
				{t(
					'NVIDIA GPU 서버(이 학습이 들어가는 메모리)에 올리고 한 줄로 실행해요. 끝나면 result.tgz 가 생겨요 (어댑터 · 손실 기록 · 체크포인트마다 쓴 글).',
					'Upload it to an NVIDIA GPU server with enough memory and run one line. It ends with result.tgz (adapter, loss log, checkpoint samples).',
				)}
			</p>
			<CodeBlock>{`unzip ${preview.name}.zip -d ${preview.name} && cd ${preview.name}\nnohup bash run.sh > run.log 2>&1 & tail -f run.log`}</CodeBlock>
			<details>
				<summary>run.sh</summary>
				<CodeBlock>{preview.run_sh}</CodeBlock>
			</details>
			<details>
				<summary>config.yaml</summary>
				<CodeBlock>{preview.config}</CodeBlock>
			</details>
		</Card>
	);
}

/** 3 결과 가져오기: result.tgz 를 올리면 학습 기록에 run 으로 들어가요. */
function ResultCard(): ReactElement
{
	const { job, error, start } = useJob();
	const [sent, setSent] = useState<[number, number] | null>(null);
	const pick = (files: FileList | null): void =>
	{
		const file = files?.[0];
		if (file)
		{
			start(() => uploadResult(file, (done, total) => setSent([done, total])));
		}
	};
	const unpacking = job?.status === 'running' ? job.progress : null;
	return (
		<Card title={t('3 결과 가져오기', '3 Import the result')}>
			<label>
				<span>{t('클라우드에서 받은 result.tgz 를 골라요', 'Pick the result.tgz from the cloud')} </span>
				<input type="file" accept=".tgz,.gz,application/gzip" onChange={(event) => pick(event.target.files)} />
			</label>
			<p className="muted">
				{t(
					'가져오면 학습 기록에 이 실험의 run 으로 들어가고, 손실 · 체크포인트마다 쓴 글 · 채팅 · 내보내기를 이 PC 에서 학습한 것처럼 써요.',
					'Once imported it is a run of this experiment in the run history; loss, checkpoint samples, chat and export work as if trained here.',
				)}
			</p>
			{sent && !job && !error && (
				<>
					<ProgressBar value={sent[0]} max={sent[1]} label={t('result.tgz 올리기', 'Uploading result.tgz')} />
					<p className="muted">
						{t('올리는 중', 'Uploading')} {formatBytes(sent[0])} / {formatBytes(sent[1])}
					</p>
				</>
			)}
			{unpacking && (
				<ProgressBar value={unpacking.step} max={unpacking.of} label={t('결과 풀기', 'Unpacking the result')} />
			)}
			{job && (
				<p>
					<JobStatusBadge status={job.status} /> {job.error}
					{job.status === 'done' && <> · <a href="#/lm/runs">{t('학습 기록 보기', 'Open run history')}</a></>}
				</p>
			)}
			{error && <Alert>{error}</Alert>}
		</Card>
	);
}

/** 고른 실험 · 시드의 1 · 2 · 3 카드예요. 시드가 바뀌면 다시 읽어요. */
function PackSteps({ experiment, seed }: { experiment: number; seed: number }): ReactElement
{
	const load = useCallback(() => fetchPackPreview(experiment, seed), [experiment, seed]);
	const preview = useFetched(load);
	if (preview.error)
	{
		return <Alert>{preview.error}</Alert>;
	}
	if (!preview.data)
	{
		return <p className="muted">{t('불러오는 중…', 'Loading…')}</p>;
	}
	return (
		<>
			<PackCard preview={preview.data} seed={seed} />
			<RunCard preview={preview.data} />
			<ResultCard />
		</>
	);
}

function CloudNote(): ReactElement
{
	return (
		<TechNoteGrid>
			<TechNote
				title={t(
					'Heimdall 을 아예 클라우드에 띄우는 것과 뭐가 달라요?',
					'How is this different from running Heimdall in the cloud?',
				)}
			>
				<p>
					{t(
						'이 방식은 Heimdall 은 이 PC 에 두고 학습만 밖에서 돌려요. 데이터가 패키지 하나로만 나가고, 계정 · 기록은 그대로 이 PC 에 남아요. 자주 클라우드를 쓴다면 Heimdall 을 GPU 서버에 설치하는 게 더 편해요.',
						'Here Heimdall stays on this PC and only training runs elsewhere. Data leaves as one package; accounts and records stay here. If you use the cloud often, installing Heimdall on a GPU server is easier.',
					)}
				</p>
			</TechNote>
		</TechNoteGrid>
	);
}

/** LM 6단계 클라우드로 학습 보내기: 패키지 만들기 → 클라우드에서 돌리기 → 결과 가져오기. */
export function LmCloudPage({ experimentId }: { experimentId: number | null }): ReactElement
{
	const { experiments, error } = useLmExperiments();
	const list = experiments ?? [];
	const chosen = list.find((experiment) => experiment.id === experimentId) ?? list.at(0);
	const [seed, setSeed] = useState(1);
	return (
		<div className="lm-steps">
			<PageHeader step={6} title={t('클라우드로 학습 보내기', 'Send training to the cloud')}>
				{t(
					'이 PC 로 안 되는 학습은 데이터 · 설정 · 실행 스크립트를 묶어 클라우드 GPU 에서 돌리고, 결과만 다시 가져와요.',
					'Training this PC cannot run is bundled (data, settings, run script), run on a cloud GPU, and only the result comes back.',
				)}
			</PageHeader>
			{error && <Alert>{error}</Alert>}
			{experiments?.length === 0 && (
				<Alert>{t('먼저 5단계에서 학습 설정을 저장해요.', 'Save training settings in step 5 first.')}</Alert>
			)}
			{chosen && (
				<>
					<Card title={experimentTitle(chosen)}>
						<div className="lm-steps__row">
							<NumberField label={t('시드', 'Seed')} value={seed} min={0} max={9999} step={1} onChange={setSeed} />
						</div>
						<a href={`#/lm/train/${chosen.id}`}>{t('← 6단계 학습으로', '← Back to step 6 training')}</a>
					</Card>
					<PackSteps key={`${chosen.id}-${seed}`} experiment={chosen.id} seed={seed} />
				</>
			)}
			<CloudNote />
		</div>
	);
}
