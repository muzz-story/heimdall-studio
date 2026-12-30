import { type ReactElement, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Button, Card, Field } from '@/shared/ui';

import { draftTechnique, saveTechnique } from '../api/lmApi';
import type { Technique } from '../model/techniques';

/** JSON 글을 카드로 읽어요. 깨졌으면 null 이에요. */
function parseCard(text: string): Technique | null
{
	try
	{
		return JSON.parse(text) as Technique;
	}
	catch
	{
		return null;
	}
}

/**
 * 논문 카드 추가예요: 논문 주소(와 초록)를 넣으면 도우미가 카드 초안을 만들고, 사람이 고쳐서 저장해요.
 * 저장한 카드는 설명만 있어요 (켜고 끄려면 학습 코어에 구현이 필요해요).
 */
export function AddPaperCard({ onSaved }: { onSaved: (id: string) => void }): ReactElement
{
	const [url, setUrl] = useState('');
	const [abstract, setAbstract] = useState('');
	const [draft, setDraft] = useState('');
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState('');
	const run = (work: () => Promise<void>): void =>
	{
		setBusy(true);
		setError('');
		work()
			.catch((reason: unknown) => setError(errorText(reason)))
			.finally(() => setBusy(false));
	};
	const makeDraft = (): void => run(async () =>
	{
		const card = await draftTechnique(url.trim(), abstract);
		setDraft(JSON.stringify(card, null, 2));
	});
	const card = parseCard(draft);
	const save = (): void => run(async () =>
	{
		if (!card)
		{
			throw new Error(t('JSON 이 깨졌어요', 'The JSON is broken'));
		}
		const saved = await saveTechnique(card);
		setDraft('');
		setUrl('');
		setAbstract('');
		onSaved(saved.id);
	});
	return (
		<Card title={t('논문 카드 추가', 'Add a paper card')}>
			<div className="lm-chat__form">
				<Field label={t('논문 주소', 'Paper link')}>
					<input
						className="mono"
						value={url}
						placeholder="https://arxiv.org/abs/2505.06708"
						onChange={(event) => setUrl(event.target.value)}
					/>
				</Field>
				<Field label={t('초록 (arXiv 면 비워도 돼요)', 'Abstract (optional for arXiv)')}>
					<textarea
						rows={3}
						maxLength={20000}
						value={abstract}
						onChange={(event) => setAbstract(event.target.value)}
					/>
				</Field>
				<div>
					<Button onClick={makeDraft} disabled={busy || !/^https?:\/\//.test(url.trim())}>
						{busy && !draft ? t('도우미가 쓰는 중…', 'Drafting…') : t('도우미로 초안 만들기', 'Draft with the assistant')}
					</Button>
				</div>
				{draft && (
					<>
						<Field label={t('초안 (고쳐서 저장해요)', 'Draft (edit, then save)')}>
							<textarea
								className="mono"
								rows={14}
								value={draft}
								onChange={(event) => setDraft(event.target.value)}
							/>
						</Field>
						<div>
							<Button onClick={save} disabled={busy || !card}>
								{t('라이브러리에 저장', 'Save to the library')}
							</Button>
						</div>
					</>
				)}
				{error && <Alert>{error}</Alert>}
				<p className="lm-chat__note">
					{t(
						'도우미(설정에서 고른 공급자)에게 주소와 초록만 보내요. 카드는 설명용이라 학습 데이터가 되지 않아요.',
						'Only the link and abstract go to the assistant (the provider chosen in Settings). Cards are explanations, never training data.',
					)}
				</p>
			</div>
		</Card>
	);
}
