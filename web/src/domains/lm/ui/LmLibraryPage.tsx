import './LmSteps.css';

import { type ReactElement, useMemo, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Badge, Button, Card, ChipGroup, Field, PageHeader, TechNote, ToggleChip } from '@/shared/ui';

import { deleteTechnique, fetchTechniques } from '../api/lmApi';
import { fetchRuns, type LmRunRow } from '../api/storeApi';
import { useFetched } from '../hooks/useFetched';
import { saveRecipe, useRecipe } from '../hooks/useRecipe';
import {
	findTechniques, GROUPS, say, type Technique, type TechniqueGroup, triedRuns, turnOn,
} from '../model/techniques';
import { AddPaperCard } from './AddPaperCard';

const groupName = (group: TechniqueGroup): string =>
	GROUPS.find(([key]) => key === group)?.[1] ?? group;

/** 카드 위쪽 표시예요: 묶음 · 8GB 에서 되는지 · 켜는 프리셋. */
function CardTags({ card }: { card: Technique }): ReactElement
{
	return (
		<span className="lm-library__tags">
			<span className="muted">{groupName(card.group)}</span>
			<Badge tone={card.fits === 'ok' ? 'success' : 'warning'}>
				{card.fits === 'ok' ? t('8GB OK', '8GB OK') : t('0.6B 까지', 'up to 0.6B')}
			</Badge>
			{card.preset && <Badge tone="primary">{t(`${card.preset} 프리셋`, `${card.preset} preset`)}</Badge>}
			{!card.switch && <Badge tone="neutral">{t('카드만', 'card only')}</Badge>}
			{card.mine && <Badge tone="primary">{t('내가 더함', 'added by me')}</Badge>}
		</span>
	);
}

interface GridProps
{
	cards: Technique[];
	chosen: string | null;
	onPick: (id: string) => void;
}

function CardGrid({ cards, chosen, onPick }: GridProps): ReactElement
{
	if (!cards.length)
	{
		return <p className="muted">{t('맞는 기법이 없어요.', 'No technique matches.')}</p>;
	}
	return (
		<ul className="lm-library__grid">
			{cards.map((card) => (
				<li key={card.id}>
					<button
						type="button"
						className={`lm-library__card${card.id === chosen ? ' lm-library__card--on' : ''}`}
						aria-pressed={card.id === chosen}
						onClick={() => onPick(card.id)}
					>
						<CardTags card={card} />
						<b>{card.name}</b>
						<span>{say(card.title)}</span>
						<span className="muted">{card.paper}</span>
					</button>
				</li>
			))}
		</ul>
	);
}

/** 이 기법을 켠 학습 · 끈 학습의 검증 손실이에요 (학습 기록에서 왔어요). */
function Tried({ runs, switchPath }: { runs: LmRunRow[]; switchPath: string }): ReactElement
{
	const { on, off } = triedRuns(runs, switchPath);
	if (!on.length && !off.length)
	{
		return (
			<p className="muted">
				{t('아직 끝난 처음부터 학습이 없어요. 켜고 한 번, 끄고 한 번 학습하면 여기서 비교돼요.', 'No finished scratch runs yet. Train once with it on and once off to compare here.')}
			</p>
		);
	}
	const list = (rows: LmRunRow[], label: string): ReactElement => (
		<div>
			<h4>{label}</h4>
			{rows.length ? (
				<ul className="lm-library__tried">
					{rows.slice(0, 3).map((run) => (
						<li key={`${run.experiment}-${run.seed}`}>
							<span className="mono">#{run.experiment} · {t('시드', 'seed')} {run.seed}</span>
							<span className="muted">{run.note}</span>
							<b className="mono">{run.val_loss?.toFixed(3)}</b>
						</li>
					))}
				</ul>
			) : <p className="muted">—</p>}
		</div>
	);
	return (
		<div className="lm-library__compare">
			{list(on, t('켠 학습 · 검증 손실', 'On · validation loss'))}
			{list(off, t('끈 학습 · 검증 손실', 'Off · validation loss'))}
		</div>
	);
}

/** 고른 기법의 자세한 카드예요: 핵심 아이디어 · 비교할 지표 · 해 본 결과 · 주의 · 켜기. */
interface DetailProps
{
	card: Technique;
	runs: LmRunRow[];
	onDeleted: () => void;
}

/** 내가 더한 카드 지우기예요. */
function DeleteMine({ id, onDeleted }: { id: string; onDeleted: () => void }): ReactElement
{
	const [error, setError] = useState('');
	const remove = (): void =>
	{
		deleteTechnique(id).then(onDeleted).catch((reason: unknown) => setError(errorText(reason)));
	};
	return (
		<div>
			<Button variant="danger" onClick={remove}>{t('이 카드 지우기', 'Delete this card')}</Button>
			{error && <Alert>{error}</Alert>}
		</div>
	);
}

function Detail({ card, runs, onDeleted }: DetailProps): ReactElement
{
	const { recipe } = useRecipe();
	const turn = (switchPath: string): void =>
	{
		// 3단계 화면이 열리면서 초안을 다시 읽어서, 바꾼 초안을 먼저 저장해요
		saveRecipe(turnOn(recipe, switchPath));
		window.location.hash = '#/lm/model';
	};
	return (
		<Card
			title={<span>{groupName(card.group)} · {card.name}</span>}
			aside={<a href={card.url} target="_blank" rel="noreferrer">{card.paper} ↗</a>}
		>
			<div className="lm-library__detail">
				<section>
					<h3>{t('핵심 아이디어', 'Key idea')}</h3>
					<p>{say(card.idea)}</p>
				</section>
				<section>
					<h3>{t('비교할 지표', 'What to compare')}</h3>
					<p>{say(card.metric)}</p>
				</section>
				{card.switch && (
					<section>
						<h3>{t('내가 해 본 결과', 'My results')}</h3>
						<Tried runs={runs} switchPath={card.switch} />
						<a href="#/lm/runs">{t('학습 기록에서 겹쳐 보기 →', 'Overlay in Runs →')}</a>
					</section>
				)}
				{card.cautions.length > 0 && (
					<section>
						<h3>{t('주의', 'Watch out')}</h3>
						<ul>
							{card.cautions.map((caution) => (
								<li key={caution.ko}>{say(caution)}</li>
							))}
						</ul>
					</section>
				)}
				{card.switch
					? (
						<Button onClick={() => turn(card.switch ?? '')}>
							{t('3 모델 · 기법 스위치에서 켜기', 'Turn on in 3 Model · technique switches')}
						</Button>
					)
					: <p className="muted">{t('아직 켜고 끄는 스위치가 없어요. 설명만 봐요.', 'No switch yet; read-only card.')}</p>}
				{card.mine && <DeleteMine id={card.id} onDeleted={onDeleted} />}
			</div>
		</Card>
	);
}

/** "+ 논문 카드 추가" 버튼이에요. 누르면 추가 카드가 열리고, 저장하면 닫혀요. */
function AddCardSlot({ onSaved }: { onSaved: (id: string) => void }): ReactElement
{
	const [adding, setAdding] = useState(false);
	if (adding)
	{
		return (
			<AddPaperCard
				onSaved={(id) =>
				{
					setAdding(false);
					onSaved(id);
				}}
			/>
		);
	}
	return (
		<div>
			<Button onClick={() => setAdding(true)}>{t('+ 논문 카드 추가', '+ Add a paper card')}</Button>
		</div>
	);
}

/** 기법 라이브러리예요: 논문 카드를 찾아 보고, 처음부터 학습의 기법 스위치로 켜요. */
export function LmLibraryPage(): ReactElement
{
	const cards = useFetched(fetchTechniques);
	const runs = useFetched(fetchRuns);
	const [query, setQuery] = useState('');
	const [group, setGroup] = useState<TechniqueGroup | null>(null);
	const [chosen, setChosen] = useState<string | null>(null);
	const saved = (id: string): void =>
	{
		setChosen(id);
		cards.reload();
	};
	const deleted = (): void =>
	{
		setChosen(null);
		cards.reload();
	};
	const shown = useMemo(
		() => findTechniques(cards.data ?? [], query, group),
		[cards.data, query, group],
	);
	const card = (cards.data ?? []).find((one) => one.id === chosen) ?? shown.at(0);
	return (
		<div className="lm-steps">
			<PageHeader step={t('기법 라이브러리', 'Technique library')} title={t('논문에서 온 기법들', 'Techniques from papers')}>
				{t(
					'처음부터 학습할 때 켜고 끌 수 있는 기법이에요. 카드를 열면 핵심 아이디어와 비교할 지표, 해 본 학습 결과가 나와요.',
					'Techniques you can switch on and off when training from scratch. Open a card for the key idea, what to compare and your own results.',
				)}
			</PageHeader>
			{(cards.error || runs.error) && <Alert>{cards.error || runs.error}</Alert>}
			<Card>
				<div className="lm-steps__row">
					<Field label={t('검색', 'Search')}>
						<input value={query} onChange={(event) => setQuery(event.target.value)} />
					</Field>
					<ChipGroup label={t('묶음', 'Group')} showLabel>
						<ToggleChip pressed={group === null} onClick={() => setGroup(null)}>
							{t('전체', 'All')}
						</ToggleChip>
						{GROUPS.map(([key, label]) => (
							<ToggleChip
								key={key}
								pressed={group === key}
								onClick={() => setGroup(key)}
							>
								{label}
							</ToggleChip>
						))}
					</ChipGroup>
				</div>
				<CardGrid cards={shown} chosen={card?.id ?? null} onPick={setChosen} />
			</Card>
			{card && <Detail card={card} runs={runs.data ?? []} onDeleted={deleted} />}
			<AddCardSlot onSaved={saved} />
			<TechNote title={t('새 기법은 어떻게 넣어요?', 'How do I add a technique?')}>
				<p>
					{t(
						'"+ 논문 카드 추가" 는 도우미가 초록으로 초안을 만들고 데이터 폴더(lm/techniques/<id>.yaml)에 설명 카드로 저장해요. 코드에 든 카드는 packages/lm/src/heimdall/lm/techniques/<번호>-<id>.yaml 이에요. 실제로 켜고 끄려면 학습 코어(model.py · config.py)에 구현하고 switch 에 config 자리를 적어요.',
						'"+ Add a paper card" has the assistant draft a card from the abstract and saves it as a read-only card in the data folder (lm/techniques/<id>.yaml). Built-in cards are packages/lm/src/heimdall/lm/techniques/<number>-<id>.yaml. To switch one on and off, implement it in the core (model.py, config.py) and name its config field in switch.',
					)}
				</p>
			</TechNote>
		</div>
	);
}
