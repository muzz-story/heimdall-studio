import { type ReactElement, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Button, Card, ChipGroup, Field, ToggleChip } from '@/shared/ui';

import { fetchLmSources } from '../api/lmApi';
import { type Pieces, tokenizeText } from '../api/storeApi';
import { useFetched } from '../hooks/useFetched';

/** 토큰 수를 견줄 때 쓰는 문장이에요. */
export const SAMPLE = '옛날 옛적에 작은 마을에 한 소년이 살았습니다.';

const PUBLIC = 'Qwen/Qwen3-0.6B';

/** 토크나이저 이름을 짧게 보여요 (lm/tokenizers/kowiki-32k.json → kowiki-32k). */
function shortName(name: string): string
{
	return name.endsWith('.json') ? (name.split('/').pop() ?? name).replace(/\.json$/, '') : name;
}

/** 2단계 토크나이저: 문장을 넣으면 고른 토크나이저마다 어떻게 쪼개는지 · 토큰 수를 나란히 봐요. */
export function TokenizerCard(): ReactElement
{
	const sources = useFetched(fetchLmSources);
	const options = [...(sources.data?.tokenizers ?? []), PUBLIC];
	const [picked, setPicked] = useState<string[] | null>(null);
	const chosen = picked ?? options.slice(-2);
	const [text, setText] = useState(SAMPLE);
	const [results, setResults] = useState<Pieces[]>([]);
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState('');
	const toggle = (name: string): void =>
	{
		const on = chosen.includes(name);
		const next = on ? chosen.filter((one) => one !== name) : [...chosen, name];
		setPicked(next.slice(-3));
	};
	const run = async (): Promise<void> =>
	{
		setBusy(true);
		try
		{
			setResults(await tokenizeText(text, chosen));
			setError('');
		}
		catch (reason)
		{
			setError(errorText(reason));
		}
		setBusy(false);
	};
	return (
		<Card title={t('토크나이저 · 문장 넣어 보기', 'Tokenizer · try a sentence')}>
			<div className="lm-chat__form">
				<p className="muted">{t('모델은 이 조각 단위로 글을 읽고 써요. 말뭉치로 학습한 토크나이저와 공개 모델 토크나이저를 나란히 봐요.', 'Models read and write text in these pieces. Compare a tokenizer trained on your corpus with a public model\'s.')}</p>
				<ChipGroup label={t('토크나이저 (3개까지)', 'Tokenizers (up to 3)')} showLabel>
					{options.map((name) => (
						<ToggleChip
							key={name}
							pressed={chosen.includes(name)}
							onClick={() => toggle(name)}
						>
							{shortName(name)}
						</ToggleChip>
					))}
				</ChipGroup>
				<Field label={t('문장', 'Sentence')}>
					<textarea
						rows={2}
						value={text}
						maxLength={2000}
						onChange={(event) => setText(event.target.value)}
					/>
				</Field>
				<div>
					<Button variant="primary" disabled={busy || !text.trim() || chosen.length === 0} onClick={() => void run()}>
						{busy ? t('쪼개는 중… (처음엔 토크나이저를 받아요)', 'Splitting… (first time downloads the tokenizer)') : t('쪼개 보기', 'Split')}
					</Button>
				</div>
				{(error || sources.error) && <Alert>{error || sources.error}</Alert>}
				{results.map((result) => (
					<PiecesRow key={result.name} result={result} length={text.length} />
				))}
			</div>
		</Card>
	);
}

/** 토크나이저 하나의 조각들 · 토큰 수 · 글자당 토큰이에요. */
function PiecesRow({ result, length }: { result: Pieces; length: number }): ReactElement
{
	const perChar = length > 0 ? (result.count / length).toFixed(2) : '—';
	return (
		<div className="lm-tokens">
			<p className="lm-tokens__name">
				<b>{shortName(result.name)}</b>
				<span className="muted"> · {t(`어휘 ${result.vocab.toLocaleString()}`, `vocab ${result.vocab.toLocaleString()}`)}</span>
			</p>
			<div className="lm-tokens__pieces">
				{result.pieces.map((piece, index) => (
					<span key={index} className="lm-tokens__piece mono">
						{piece.replace(/ /g, '·')}
					</span>
				))}
			</div>
			<p className="muted">{t(`${result.count} 토큰 · 글자당 ${perChar}`, `${result.count} tokens · ${perChar} per character`)}</p>
		</div>
	);
}
