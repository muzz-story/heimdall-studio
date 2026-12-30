import { type ReactElement, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Card, CodeBlock, Field } from '@/shared/ui';

import { uploadPairFile } from '../api/storeApi';

/** 선호 쌍 파일 한 줄의 모양이에요 (TRL 대화 모양, 답은 글만 있어도 돼요). */
const EXAMPLE = '{"prompt": [{"role": "user", "content": "수도는?"}], "chosen": "서울이에요.", "rejected": "부산이에요."}';

/** 4단계 선호 쌍 카드예요: 블라인드 투표로 모으거나, 만든 쌍 파일을 올려요. */
export function PairsCard(
	{ onUploaded }: { onUploaded: (path: string, count: number) => void },
): ReactElement
{
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState('');
	const [done, setDone] = useState('');
	const pick = (files: FileList | null): void =>
	{
		const file = files?.[0];
		if (!file)
		{
			return;
		}
		setBusy(true);
		setError('');
		uploadPairFile(file)
			.then(({ path, count }) =>
			{
				setDone(t(`올렸어요: ${path} · 쌍 ${count}개 (위에서 골랐어요)`, `Uploaded ${path} · ${count} pairs (picked above)`));
				onUploaded(path, count);
			})
			.catch((reason: unknown) => setError(errorText(reason)))
			.finally(() => setBusy(false));
	};
	return (
		<Card title={t('선호 쌍 모으기', 'Collect preference pairs')}>
			<div className="lm-chat__form">
				<p>
					{t('7단계 블라인드 투표에서 고르고 "DPO 선호 쌍으로 내보내기" 를 누르거나, 직접 만든 쌍 파일을 올려요. ', 'Vote in step 7 and press "Export as DPO pairs", or upload a pair file you made. ')}
					<a href="#/lm/chat/arena">{t('블라인드 투표로 가기', 'Go to blind votes')}</a>
				</p>
				<Field label={t('쌍 파일 올리기 (.jsonl, 줄마다 하나)', 'Upload a pair file (.jsonl, one per line)')}>
					<input type="file" accept=".jsonl" disabled={busy} onChange={(event) => pick(event.target.files)} />
				</Field>
				<CodeBlock>{EXAMPLE}</CodeBlock>
				{error && <Alert>{error}</Alert>}
				{done && <Alert tone="info">{done}</Alert>}
			</div>
		</Card>
	);
}
