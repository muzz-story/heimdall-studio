import './LmChat.css';

import { type KeyboardEvent, type ReactElement, useCallback, useEffect, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { Alert, Button, Card, PageHeader, TechNote, TechNoteGrid, ToggleChip } from '@/shared/ui';

import { exportAnswers, fetchSavedAnswers, type SavedAnswers, saveAnswer } from '../api/chatApi';
import { type Answer, type Done, useChatAnswer } from '../hooks/useChatAnswer';
import { useChatModels } from '../hooks/useChatModels';
import {
	type ChatModel,
	continuesOnly,
	DEFAULT_SETTINGS,
	firstOf,
	MAX_IMAGES,
	type Message,
	withSystem,
} from '../model/chat';
import { AnswerMeta, AnswerText, ModelPick, NoModels, ProbNote } from './AnswerText';
import { ChatSettingsCard, SavedCard } from './ChatSettingsCard';
import { ImagePick } from './ImagePick';

/** 대화의 말 하나예요. 모델이 쓴 답은 조각 · 요약 · 답한 모델이 같이 있어요. */
interface Turn extends Message
{
	done?: Done;
	model?: string;
	saved?: boolean;
}

/** 보낼 대화예요 (조각 · 요약은 빼요). 이미지를 못 보는 모델이면 이미지도 빼요. */
function plain(turns: Turn[], images: boolean): Message[]
{
	return turns.map(({ role, content, image }) =>
		(images && image ? { role, content, image } : { role, content }));
}

/** 한국어를 조합하는 중이 아닌 Enter 면 보내요 (Shift+Enter 는 줄바꿈). */
function sends(event: KeyboardEvent<HTMLTextAreaElement>): boolean
{
	return event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing;
}

interface LastActionsProps
{
	turn: Turn;
	showProb: boolean;
	onProb: () => void;
	onAgain: () => void;
	onSave: (text: string | null) => void;
}

/** 저장 단추 자리예요: 저장했다 · 좋은 답으로 저장 · 고쳐서 저장. */
function SaveButtons({ turn, onSave, onEdit }: { turn: Turn; onSave: LastActionsProps['onSave']; onEdit: () => void }): ReactElement
{
	if (turn.saved)
	{
		return <span className="muted">{t('저장했어요', 'Saved')}</span>;
	}
	return (
		<>
			<Button size="sm" onClick={() => onSave(null)}>{t('좋은 답으로 저장', 'Save as good answer')}</Button>
			<Button size="sm" onClick={onEdit}>{t('고쳐서 저장', 'Edit and save')}</Button>
		</>
	);
}

/** 마지막 답 아래 단추예요: 확률 보기 · 다시 생성 · 좋은 답으로 저장 · 고쳐서 저장. */
function LastActions({ turn, showProb, onProb, onAgain, onSave }: LastActionsProps): ReactElement
{
	const [editing, setEditing] = useState<string | null>(null);
	if (editing !== null)
	{
		return (
			<div className="lm-chat__edit">
				<textarea rows={4} value={editing} aria-label={t('고친 답', 'Edited answer')} onChange={(event) => setEditing(event.target.value)} />
				<div className="lm-chat__actions">
					<Button size="sm" variant="primary" disabled={!editing.trim()} onClick={() => onSave(editing)}>{t('고친 답 저장', 'Save edited answer')}</Button>
					<Button size="sm" onClick={() => setEditing(null)}>{t('취소', 'Cancel')}</Button>
				</div>
			</div>
		);
	}
	return (
		<div className="lm-chat__actions">
			<ToggleChip pressed={showProb} onClick={onProb}>{t('확률 보기', 'Show probabilities')}</ToggleChip>
			<Button size="sm" onClick={onAgain}>{t('다시 생성', 'Regenerate')}</Button>
			<SaveButtons turn={turn} onSave={onSave} onEdit={() => setEditing(turn.content)} />
		</div>
	);
}

interface TurnProps
{
	turn: Turn;
	showProb: boolean;
	actions?: ReactElement;
}

/** 말 하나예요. 질문은 오른쪽, 답은 왼쪽이에요. */
function TurnView({ turn, showProb, actions }: TurnProps): ReactElement
{
	if (turn.role === 'user')
	{
		return (
			<div className="lm-chat__bubble lm-chat__bubble--user">
				{turn.image && <img className="lm-chat__image" src={turn.image} alt={t('올린 이미지', 'Attached image')} />}
				{turn.content}
			</div>
		);
	}
	// 고친 답은 모델이 쓴 조각과 달라서 확률을 칠하지 않아요
	const pieces = turn.done?.summary.text === turn.content ? turn.done.pieces : null;
	return (
		<div className="lm-chat__bubble">
			{pieces && showProb ? <AnswerText pieces={pieces} showProb /> : <p className="lm-chat__text">{turn.content}</p>}
			{pieces && showProb && <ProbNote pieces={pieces} />}
			{turn.done && <AnswerMeta summary={turn.done.summary} cpu={turn.done.cpu} />}
			{actions}
		</div>
	);
}

/** 지금 쓰고 있는 답이에요. */
function Live({ answer, showProb }: { answer: Answer; showProb: boolean }): ReactElement | null
{
	if (!answer.running && !answer.error)
	{
		return null;
	}
	return (
		<div className="lm-chat__bubble" aria-live="polite">
			{answer.pieces.length === 0 && answer.running && <p className="muted">{t('모델을 불러오는 중…', 'Loading the model…')}</p>}
			<AnswerText pieces={answer.pieces} showProb={showProb} running={answer.running} />
			{answer.error && <Alert>{answer.error}</Alert>}
		</div>
	);
}

interface TurnsProps
{
	turns: Turn[];
	answer: Answer;
	showProb: boolean;
	onProb: () => void;
	onAgain: () => void;
	onSave: LastActionsProps['onSave'];
}

/** 주고받은 말이에요. 마지막 답 아래에만 단추가 있어요. */
function Turns(props: TurnsProps): ReactElement
{
	const { turns, answer, showProb, onProb, onAgain, onSave } = props;
	const last = turns.at(-1);
	const actions = last?.role === 'assistant' && !answer.running
		? (
			<LastActions
				key={last.content}
				turn={last}
				showProb={showProb}
				onProb={onProb}
				onAgain={onAgain}
				onSave={onSave}
			/>
		)
		: undefined;
	return (
		<div className="lm-chat__turns">
			{turns.length === 0 && !answer.running && (
				<p className="muted">{t('아래에 질문을 적어 보내요.', 'Type a question below and send it.')}</p>
			)}
			{turns.map((turn, index) => (
				<TurnView
					key={index}
					turn={turn}
					showProb={showProb}
					actions={index === turns.length - 1 ? actions : undefined}
				/>
			))}
			<Live answer={answer} showProb={showProb} />
		</div>
	);
}

/** 저장한 답 수와 내보내기예요. */
function useSaved(): {
	saved: SavedAnswers | null;
	reload: () => void;
	exported: string | null;
	busy: boolean;
	doExport: () => void;
	error: string | null;
}
{
	const [saved, setSaved] = useState<SavedAnswers | null>(null);
	const [exported, setExported] = useState<string | null>(null);
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const reload = useCallback(() =>
	{
		fetchSavedAnswers().then(setSaved).catch((reason: unknown) => setError(errorText(reason)));
	}, []);
	useEffect(reload, [reload]);
	const doExport = (): void =>
	{
		setBusy(true);
		exportAnswers()
			.then((result) => setExported(result.paths.join(' · ')))
			.then(reload)
			.catch((reason: unknown) => setError(errorText(reason)))
			.finally(() => setBusy(false));
	};
	return { saved, reload, exported, busy, doExport, error };
}

/** 다음 질문에 붙일 이미지 (data URL) 예요. 이미지를 못 보는 모델로 바꾸면 안 보내요. */
function useImage(model: ChatModel | undefined): [string | null, (image: string | null) => void]
{
	const [picked, setPicked] = useState<string | null>(null);
	return [model?.vision ? picked : null, setPicked];
}

interface NextImageProps
{
	turns: Turn[];
	image: string | null;
	onError: (message: string) => void;
	onPick: (image: string | null) => void;
}

/** 다음 질문에 붙일 이미지 고르기예요. 대화 하나에 MAX_IMAGES 장까지예요. */
function NextImage({ turns, image, onError, onPick }: NextImageProps): ReactElement
{
	const used = turns.filter((turn) => turn.image).length;
	if (used >= MAX_IMAGES)
	{
		return <p className="lm-chat__note">{t(`이미지는 대화 하나에 ${MAX_IMAGES}장까지예요.`, `Up to ${MAX_IMAGES} images per chat.`)}</p>;
	}
	return (
		<div className="lm-chat__question-image">
			<ImagePick
				label={t(`다음 질문에 이미지 붙이기 (${used} / ${MAX_IMAGES})`, `Attach an image to the next question (${used} / ${MAX_IMAGES})`)}
				onError={onError}
				onPick={onPick}
			/>
			{image && (
				<>
					<img className="lm-chat__image" src={image} alt={t('붙일 이미지', 'Image to attach')} />
					<Button size="sm" onClick={() => onPick(null)}>{t('이미지 빼기', 'Remove image')}</Button>
				</>
			)}
		</div>
	);
}

interface ConversationProps
{
	models: ChatModel[];
	settings: typeof DEFAULT_SETTINGS;
	onSaved: () => void;
}

/** 대화 카드예요: 모델 고르기 · 주고받은 말 · 입력칸. */
function Conversation({ models, settings, onSaved }: ConversationProps): ReactElement
{
	const [modelId, setModelId] = useState(() => firstOf(models, 'sft'));
	const model = models.find((one) => one.id === modelId) ?? models[0];
	const [turns, setTurns] = useState<Turn[]>([]);
	const [draft, setDraft] = useState('');
	const [showProb, setShowProb] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const [image, setPicked] = useImage(model);
	const { answer, ask, stop, clear } = useChatAnswer();

	const reply = async (history: Turn[]): Promise<void> =>
	{
		if (!model)
		{
			return;
		}
		setTurns(history);
		const messages = withSystem(settings.system, plain(history, Boolean(model.vision)));
		const done = await ask(model.id, messages, settings);
		if (done)
		{
			setTurns([...history, { role: 'assistant', content: done.summary.text, done, model: model.id }]);
			clear();
		}
	};
	const fresh = (): void =>
	{
		clear();
		setTurns([]);
		setPicked(null);
	};
	const send = (): void =>
	{
		if (draft.trim() && !answer.running)
		{
			const asked: Turn = { role: 'user', content: draft.trim() };
			void reply([...turns, image ? { ...asked, image } : asked]);
			setDraft('');
			setPicked(null);
		}
	};
	const save = (text: string | null): void =>
	{
		const last = turns.at(-1);
		if (!last?.model)
		{
			return;
		}
		const edited: Turn = { ...last, content: text ?? last.content, saved: true };
		const history = [...turns.slice(0, -1), edited];
		const messages = withSystem(settings.system, plain(history, Boolean(model?.vision)));
		saveAnswer(last.model, messages, text !== null)
			.then(() => setTurns(history))
			.then(onSaved)
			.catch((reason: unknown) => setError(errorText(reason)));
	};
	return (
		<Card
			title={t('대화', 'Chat')}
			aside={<Button size="sm" onClick={fresh}>{t('+ 새 대화', '+ New chat')}</Button>}
		>
			<div className="lm-chat__head">
				<ModelPick label={t('모델', 'Model')} models={models} value={modelId} onChange={setModelId} />
				<a href="#/lm/chat">{t('다른 모델과 비교', 'Compare with another model')}</a>
			</div>
			{continuesOnly(model) && (
				<p className="lm-chat__note">
					{t(
						'처음부터 학습한 모델은 대화 틀이 없어서 마지막 질문을 이어 쓰기만 해요.',
						'A from-scratch model has no chat template, so it only continues the last message.',
					)}
				</p>
			)}
			<Turns
				turns={turns}
				answer={answer}
				showProb={showProb}
				onProb={() => setShowProb(!showProb)}
				onAgain={() => void reply(turns.slice(0, -1))}
				onSave={save}
			/>
			{error && <Alert>{error}</Alert>}
			{model?.vision && (
				<NextImage turns={turns} image={image} onError={setError} onPick={setPicked} />
			)}
			<div className="lm-chat__composer">
				<textarea
					rows={2}
					value={draft}
					aria-label={t('메시지', 'Message')}
					placeholder={t('메시지 (Enter 로 보내기, Shift+Enter 줄바꿈)', 'Message (Enter to send, Shift+Enter for a new line)')}
					onChange={(event) => setDraft(event.target.value)}
					onKeyDown={(event) =>
					{
						if (sends(event))
						{
							event.preventDefault();
							send();
						}
					}}
				/>
				{answer.running
					? <Button onClick={stop}>{t('멈추기', 'Stop')}</Button>
					: <Button variant="primary" disabled={!draft.trim() || !model} onClick={send}>{t('보내기', 'Send')}</Button>}
			</div>
		</Card>
	);
}

/** 채팅해 보기예요: 내 모델과 대화하고, 토큰 확률을 보고, 좋은 답을 학습 데이터로 모아요. */
export function LmPlaygroundPage(): ReactElement
{
	const { models, error } = useChatModels();
	const [settings, setSettings] = useState(DEFAULT_SETTINGS);
	const saved = useSaved();
	return (
		<div className="lm-chat">
			<PageHeader step={t('바로가기', 'Shortcut')} title={t('채팅해 보기', 'Playground')}>
				{t(
					'학습한 모델과 직접 대화해요. 확률 보기를 켜면 모델이 어디서 망설였는지 보이고, 좋은 답은 저장해서 다음 학습 데이터로 써요.',
					'Chat with a model you trained. Turn on probabilities to see where it hesitated, and save good answers as data for the next training.',
				)}
			</PageHeader>
			{(error ?? saved.error) && <Alert>{error ?? saved.error}</Alert>}
			<div className="lm-chat__grid">
				<div className="lm-chat__main">
					{models?.length === 0 && <Card title={t('대화', 'Chat')}><NoModels /></Card>}
					{models && models.length > 0 && (
						<Conversation models={models} settings={settings} onSaved={saved.reload} />
					)}
				</div>
				<div className="lm-chat__side">
					<ChatSettingsCard settings={settings} onChange={setSettings} />
					<SavedCard
						saved={saved.saved}
						exported={saved.exported}
						busy={saved.busy}
						onExport={saved.doExport}
					/>
				</div>
			</div>
			<TechNoteGrid>
				<TechNote title={t('확률은 어디서 나와요?', 'Where do the probabilities come from?')}>
					<p>
						{t(
							'모델은 토큰마다 어휘 전체에 점수를 매기고, softmax 로 합이 1 인 확률로 바꿔요. 여기 보이는 확률은 온도를 넣기 전 모델 그대로의 값이에요. 온도 · top_p 는 그 확률에서 하나를 뽑는 방법만 바꿔요.',
							'For each token the model scores the whole vocabulary and softmax turns the scores into probabilities that sum to 1. The numbers here are the model’s own, before temperature. Temperature and top_p only change how one token is drawn from them.',
						)}
					</p>
				</TechNote>
				<TechNote title={t('저장한 답은 어떻게 쓰여요?', 'How are saved answers used?')}>
					<p>
						{t(
							'"다음 학습 데이터로 내보내기" 를 누르면 저장한 대화가 lm/sft/saved/ 아래 대화 파일 하나가 돼요. 6단계 새 SFT 학습에서 그 파일을 고르면 사람이 고른 답으로 다시 다듬어요. 평가 대화와는 섞이지 않게 따로 두어요.',
							'"Export as training data" turns the saved chats into one chat file under lm/sft/saved/. Pick that file for a new SFT run in step 6 to fine-tune on answers a person chose. It stays separate from the eval chats.',
						)}
					</p>
				</TechNote>
			</TechNoteGrid>
		</div>
	);
}
