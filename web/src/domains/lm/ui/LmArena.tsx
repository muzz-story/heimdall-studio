import { type ReactElement, useRef, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Badge, Button, Card, Checkbox, DataTable, Field } from '@/shared/ui';

import { exportVotes, fetchVotes, sendVote, type Votes } from '../api/chatApi';
import { type Answer, useChatAnswer } from '../hooks/useChatAnswer';
import { useFetched } from '../hooks/useFetched';
import { saveRecipe, useRecipe } from '../hooks/useRecipe';
import { firstPlayers, MAX_PLAYERS, playable, shuffled, SLOTS, tallyName, type Verdict } from '../model/arena';
import { type ChatModel, DEFAULT_SETTINGS, type Message, modelLabel, oneQuestion, seesImages } from '../model/chat';
import { dpoStart } from '../model/recipe';
import { AnswerText } from './AnswerText';
import { QuestionImage } from './ImagePick';

interface PlayersProps
{
	models: ChatModel[];
	players: string[];
	disabled: boolean;
	onChange: (players: string[]) => void;
}

/** 참가 모델 고르기예요 (2 ~ 3개). */
function Players({ models, players, disabled, onChange }: PlayersProps): ReactElement
{
	const toggle = (id: string, on: boolean): void =>
		onChange(on ? [...players, id] : players.filter((one) => one !== id));
	return (
		<fieldset className="lm-arena__players" disabled={disabled}>
			<legend>{t(`참가 모델 (2 ~ ${MAX_PLAYERS}개 · 순서는 질문마다 섞여요)`, `Models (2 to ${MAX_PLAYERS} · order is shuffled for every question)`)}</legend>
			{models.map((model) => (
				<Checkbox
					key={model.id}
					checked={players.includes(model.id)}
					disabled={!players.includes(model.id) && players.length >= MAX_PLAYERS}
					onChange={(event) => toggle(model.id, event.target.checked)}
					label={modelLabel(model)}
				/>
			))}
		</fieldset>
	);
}

interface SlotProps
{
	name: string;
	answer: Answer;
	chosen: boolean;
	canPick: boolean;
	onPick: () => void;
}

/** 이름을 가린 답 하나와 고르기 버튼이에요. */
function Slot({ name, answer, chosen, canPick, onPick }: SlotProps): ReactElement
{
	return (
		<Card title={name} aside={chosen ? <Badge tone="success">{t('고름', 'Picked')}</Badge> : undefined}>
			<div className="lm-chat__compare-answer" aria-live="polite">
				{answer.pieces.length === 0 && !answer.summary && (
					<p className="muted">{answer.running ? t('모델을 불러오는 중…', 'Loading the model…') : t('차례를 기다려요', 'Waiting for its turn')}</p>
				)}
				<AnswerText pieces={answer.pieces} showProb={false} running={answer.running} />
				{answer.error && <Alert>{answer.error}</Alert>}
				{canPick && <Button onClick={onPick}>{t(`${name} 가 나아요`, `${name} is better`)}</Button>}
			</div>
		</Card>
	);
}

/** 투표를 DPO 선호 쌍으로 내보내고, 그 쌍으로 학습 초안을 준비해요. */
function ExportRow({ votes, onExported }: { votes: Votes; onExported: () => void }): ReactElement
{
	const { recipe } = useRecipe();
	const [exported, setExported] = useState<{ paths: string[]; count: number } | null>(null);
	// 이미지 투표(-images.jsonl)는 이미지를 보는 베이스로 따로 학습해요
	const text = exported?.paths.find((path) => !path.endsWith('-images.jsonl'));
	const images = exported?.paths.find((path) => path.endsWith('-images.jsonl'));
	const [error, setError] = useState('');
	const save = (): void =>
	{
		exportVotes()
			.then((done) =>
			{
				setExported(done);
				setError('');
				onExported();
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	const prepare = (path: string, vision: boolean): void =>
	{
		saveRecipe({ ...dpoStart(recipe, vision), train: path });
		window.location.hash = '#/lm/model';
	};
	return (
		<div className="lm-chat__form">
			<p className="muted">
				{t(
					`고른 답 = 좋은 답, 나머지 답마다 나쁜 답으로 선호 쌍이 돼요. 아직 안 내보낸 쌍 ${votes.pending}개.`,
					`Picked answer = good, each other answer = bad. ${votes.pending} pairs not exported yet.`,
				)}
			</p>
			<div className="lm-chat__actions">
				<Button disabled={votes.pending === 0} onClick={save}>{t('DPO 선호 쌍으로 내보내기', 'Export as DPO pairs')}</Button>
				{text && (
					<Button variant="primary" onClick={() => prepare(text, false)}>
						{t('이 쌍으로 DPO 준비 → 3 모델', 'Prepare DPO with these → 3 Model')}
					</Button>
				)}
				{images && (
					<Button onClick={() => prepare(images, true)}>
						{t('이미지 쌍으로 VLM DPO 준비 → 3 모델', 'Prepare VLM DPO with image pairs → 3 Model')}
					</Button>
				)}
			</div>
			{exported && (
				<p className="mono">
					{t(`${exported.paths.join(' · ')} · 쌍 ${exported.count}개`, `${exported.paths.join(' · ')} · ${exported.count} pairs`)}
				</p>
			)}
			{error && <Alert>{error}</Alert>}
		</div>
	);
}

/** 지금까지 투표 결과예요: 모델마다 뽑힌 수 / 나온 수. */
interface TallyProps
{
	models: ChatModel[];
	votes: Votes;
	onExported: () => void;
}

function Tally({ models, votes, onExported }: TallyProps): ReactElement
{
	return (
		<Card title={t(`지금까지 투표 · ${votes.votes}번`, `Votes so far · ${votes.votes}`)}>
			{votes.models.length > 0 && (
				<DataTable label={t('모델마다 투표', 'Votes per model')}>
					<thead>
						<tr>
							<th scope="col">{t('모델', 'Model')}</th>
							<th scope="col">{t('뽑힘', 'Picked')}</th>
							<th scope="col">{t('비슷해요', 'Tie')}</th>
							<th scope="col">{t('다 별로', 'All bad')}</th>
							<th scope="col">{t('나옴', 'Shown')}</th>
						</tr>
					</thead>
					<tbody>
						{votes.models.map((row) => (
							<tr key={row.model}>
								<td>{tallyName(models, row.model)}</td>
								<td className="mono">{row.wins}</td>
								<td className="mono">{row.ties}</td>
								<td className="mono">{row.bad}</td>
								<td className="mono">{row.shown}</td>
							</tr>
						))}
					</tbody>
				</DataTable>
			)}
			<ExportRow votes={votes} onExported={onExported} />
		</Card>
	);
}

/** 한 판이에요: 섞은 참가 모델 순서와 고른 칸. */
interface Round
{
	order: string[];
	messages: Message[];
	picked: Verdict | null;
}

const WAITING: Answer = { pieces: [], summary: null, cpu: false, error: null, running: false };

/** 한 판 진행이에요: 순서를 섞어 차례로 답을 받고, 고른 칸을 투표로 남겨요. */
function useRound(onVoted: () => void): {
	round: Round | null;
	answers: Answer[];
	running: boolean;
	canPick: boolean;
	error: string;
	send: (players: string[], question: string, image: string | null) => Promise<void>;
	stop: () => void;
	pick: (verdict: Verdict) => void;
}
{
	const [round, setRound] = useState<Round | null>(null);
	const [error, setError] = useState('');
	const slots = [useChatAnswer(), useChatAnswer(), useChatAnswer()];
	const stopped = useRef(false);
	const answers = slots.slice(0, round?.order.length ?? 0).map((slot) => slot.answer);
	const running = answers.some((answer) => answer.running);
	const answered = answers.length > 0 && answers.every((answer) => answer.summary !== null);
	const send = async (players: string[], question: string, image: string | null): Promise<void> =>
	{
		const messages = oneQuestion(question, image);
		const next = { order: shuffled(players), messages, picked: null };
		stopped.current = false;
		slots.forEach((slot) => slot.clear());
		setRound(next);
		setError('');
		for (const [index, model] of next.order.entries())
		{
			if (stopped.current)
			{
				break;
			}
			await slots[index]?.ask(model, next.messages, DEFAULT_SETTINGS);
		}
	};
	const stop = (): void =>
	{
		stopped.current = true;
		slots.forEach((slot) => slot.stop());
	};
	const pick = (verdict: Verdict): void =>
	{
		if (!round)
		{
			return;
		}
		const texts = round.order.map((model, slot) => ({ model, text: answers[slot]?.summary?.text ?? '' }));
		sendVote(round.messages, texts, verdict)
			.then(() =>
			{
				setRound({ ...round, picked: verdict });
				onVoted();
			})
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	const canPick = answered && !running && round?.picked === null;
	return { round, answers, running, canPick, error, send, stop, pick };
}

interface RoundViewProps
{
	models: ChatModel[];
	round: Round;
	answers: Answer[];
	canPick: boolean;
	onPick: (verdict: Verdict) => void;
}

/** 이름을 가린 답들과, 고른 뒤에 누구였는지예요. */
function RoundView({ models, round, answers, canPick, onPick }: RoundViewProps): ReactElement
{
	return (
		<>
			<div className="lm-arena__slots">
				{round.order.map((model, index) => (
					<Slot
						key={model}
						name={SLOTS[index] ?? String(index + 1)}
						answer={answers[index] ?? WAITING}
						chosen={round.picked === index}
						canPick={canPick}
						onPick={() => onPick(index)}
					/>
				))}
			</div>
			{canPick && (
				<div className="lm-chat__actions">
					<Button onClick={() => onPick('tie')}>{t('비슷해요', 'About the same')}</Button>
					<Button onClick={() => onPick('bad')}>{t('다 별로예요', 'All are bad')}</Button>
					<span className="muted">{t('(선호 쌍이 안 되고 기록만 남아요)', '(recorded, but no preference pair)')}</span>
				</div>
			)}
			{round.picked !== null && (
				<Card title={t('누구였을까요', 'Who was who')}>
					<ul className="lm-arena__reveal">
						{round.order.map((model, index) => (
							<li key={model}><b>{SLOTS[index]}</b> = {tallyName(models, model)}</li>
						))}
					</ul>
				</Card>
			)}
		</>
	);
}

/** 블라인드 투표예요: 모델 이름을 가리고 같은 질문의 답만 보고 골라요. 고른 것은 DPO 선호 쌍이 돼요. */
export function Arena({ models: all }: { models: ChatModel[] }): ReactElement
{
	const models = playable(all);
	const [players, setPlayers] = useState(() => firstPlayers(models));
	const [question, setQuestion] = useState('');
	const [picked, setPicked] = useState<string | null>(null);
	const vision = seesImages(models, players);
	const image = vision ? picked : null;
	const votes = useFetched(fetchVotes);
	const { round, answers, running, canPick, error, send, stop, pick } = useRound(votes.reload);
	const ready = question.trim() !== '' && players.length >= 2;
	return (
		<>
			<Players models={models} players={players} disabled={running} onChange={setPlayers} />
			<div className="lm-chat__ask">
				<Field label={t('모든 참가 모델에게 같은 질문 보내기', 'Send the same question to every model')}>
					<textarea
						rows={2}
						value={question}
						onChange={(event) => setQuestion(event.target.value)}
					/>
				</Field>
				{vision && <QuestionImage image={image} onPick={setPicked} />}
				<div className="lm-chat__actions">
					{running
						? <Button onClick={stop}>{t('멈추기', 'Stop')}</Button>
						: <Button variant="primary" disabled={!ready} onClick={() => void send(players, question, image)}>{t('보내기', 'Send')}</Button>}
				</div>
			</div>
			{error && <Alert>{error}</Alert>}
			{round && (
				<RoundView
					models={all}
					round={round}
					answers={answers}
					canPick={canPick}
					onPick={pick}
				/>
			)}
			{votes.error && <Alert>{votes.error}</Alert>}
			{votes.data && <Tally models={all} votes={votes.data} onExported={votes.reload} />}
		</>
	);
}
