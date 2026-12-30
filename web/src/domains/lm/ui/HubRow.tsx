import { type ReactElement, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Button, Field, JobStatusBadge } from '@/shared/ui';

import { fetchHubData } from '../api/storeApi';
import { useJobWatch } from '../hooks/useJobWatch';
import type { LmJob } from '../model/types';
import { NumberField } from './NumberField';

/** 저장소 이름에서 받을 파일 이름을 짐작해요 (nlpai-lab/kullm-v2 → kullm-v2). */
function nameOf(repo: string): string
{
	return (repo.split('/').pop() ?? '').replace(/[^\w.-]/g, '');
}

/**
 * Hugging Face 공개 데이터셋에서 줄을 받아 원본 파일로 둬요 (CPU 작업). 다 받으면 onFetched 로 그 파일을 골라요.
 * @param onFetched 받은 파일 경로 (데이터 폴더 기준).
 */
export function HubRow({ onFetched }: { onFetched: (path: string) => void }): ReactElement
{
	const [open, setOpen] = useState(false);
	const [repo, setRepo] = useState('');
	const [split, setSplit] = useState('train');
	const [limit, setLimit] = useState(5000);
	const [queued, setQueued] = useState<{ job: number; path: string } | null>(null);
	const [error, setError] = useState('');
	const job = useJobWatch(queued?.job ?? null, (done) =>
	{
		if (done.status === 'done' && queued)
		{
			onFetched(queued.path);
		}
	});
	const start = async (): Promise<void> =>
	{
		setError('');
		try
		{
			setQueued(await fetchHubData(repo.trim(), nameOf(repo), split, limit));
		}
		catch (reason)
		{
			setError(errorText(reason));
		}
	};
	if (!open)
	{
		return (
			<div className="lm-chat__actions">
				<Button size="sm" onClick={() => setOpen(true)}>{t('Hugging Face 데이터셋에서 받기', 'Get from a Hugging Face dataset')}</Button>
			</div>
		);
	}
	const form = { repo, setRepo, split, setSplit, limit, setLimit, job, queued };
	const ready = !busyWith(job, queued) && repo.includes('/') && Boolean(nameOf(repo));
	return <HubForm {...form} ready={ready} error={error} onStart={() => void start()} />;
}

interface FormProps
{
	repo: string;
	setRepo: (repo: string) => void;
	split: string;
	setSplit: (split: string) => void;
	limit: number;
	setLimit: (limit: number) => void;
	job: LmJob | null;
	queued: { job: number; path: string } | null;
	ready: boolean;
	error: string;
	onStart: () => void;
}

/** 받기를 줄 세운 뒤 끝나기 전이에요. */
function busyWith(job: LmJob | null, queued: FormProps['queued']): boolean
{
	if (!queued)
	{
		return false;
	}
	return !job || job.status === 'queued' || job.status === 'running';
}

/** 저장소 · split · 줄 수를 넣고 받는 칸이에요. */
function HubForm(props: FormProps): ReactElement
{
	const { repo, setRepo, split, setSplit, limit, setLimit } = props;
	const { job, queued, ready, error, onStart } = props;
	return (
		<div className="lm-chat__form">
			{error && <Alert>{error}</Alert>}
			{job?.error && <Alert>{job.error}</Alert>}
			<div className="lm-steps__row">
				<Field label={t('데이터셋 저장소', 'Dataset repo')} hint={t('예: nlpai-lab/kullm-v2 · 라이선스를 먼저 확인해요', 'e.g. nlpai-lab/kullm-v2 · check its license first')}>
					<input className="mono" value={repo} placeholder="owner/name" onChange={(event) => setRepo(event.target.value)} />
				</Field>
				<Field label={t('split (나눔)', 'Split')}>
					<input className="mono" value={split} onChange={(event) => setSplit(event.target.value.trim())} />
				</Field>
				<NumberField label={t('최대 줄 수', 'Max rows')} value={limit} min={1} max={200000} step={1000} onChange={setLimit} />
			</div>
			<div className="lm-chat__actions">
				<Button disabled={!ready} onClick={onStart}>{t('받기', 'Get')}</Button>
				{job && <JobStatusBadge status={job.status} />}
				{queued && <span className="muted mono">{queued.path}</span>}
			</div>
		</div>
	);
}
