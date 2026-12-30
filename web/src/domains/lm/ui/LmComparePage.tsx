import './LmChat.css';

import { type ReactElement, useRef, useState } from 'react';

import { t } from '@/shared/i18n';
import { Alert, Button, Card, ChipGroup, Field, PageHeader, TechNote, TechNoteGrid, ToggleChip } from '@/shared/ui';

import { type Answer, useChatAnswer } from '../hooks/useChatAnswer';
import { useChatModels } from '../hooks/useChatModels';
import { type ChatModel, continuesOnly, DEFAULT_SETTINGS, firstOf, oneQuestion, seesImages } from '../model/chat';
import { AnswerMeta, AnswerText, ModelPick, NoModels, ProbNote } from './AnswerText';
import { ChatSettingsCard } from './ChatSettingsCard';
import { QuestionImage } from './ImagePick';
import { Arena } from './LmArena';

/** 7단계의 탭이에요: 나란히 비교 · 블라인드 투표. */
export type CompareTab = 'compare' | 'arena';

const TABS: readonly [CompareTab, string, string][] = [
	['compare', t('나란히 비교', 'Side by side'), '#/lm/chat'],
	['arena', t('블라인드 투표', 'Blind vote'), '#/lm/chat/arena'],
];

/** 예시 질문이에요. 무엇을 보면 좋은지 기술 노트가 같이 바뀌어요. */
const EXAMPLES = [
	{
		label: t('지식 질문', 'Knowledge'),
		text: t('대한민국의 수도는 어디야?', 'What is the capital of South Korea?'),
		insight: t(
			'지식은 사전학습 때 본 글의 양에서 생겨요. 작은 모델은 SFT 를 해도 답하는 형식만 맞고 내용이 틀리기 쉬워요. SFT 로는 지식을 채우지 못해요.',
			'Knowledge comes from how much text the model saw in pretraining. A small model may get the format right after SFT but the content wrong. SFT does not add knowledge.',
		),
	},
	{
		label: t('형식 질문', 'Format'),
		text: t('다음 문장을 존댓말로 바꿔줘: 밥 먹었어?', 'Make this polite: did you eat?'),
		insight: t(
			'지시 따르기와 말투는 SFT 가 가르쳐요. 작은 모델도 SFT 뒤에는 잘 따라요. SFT 를 안 한 모델은 질문을 이어 쓰기만 해요.',
			'Following instructions and tone are what SFT teaches. Even small models follow well after SFT. A model without SFT only continues the question.',
		),
	},
	{
		label: t('이야기', 'Story'),
		text: t('토끼가 나오는 짧은 이야기를 써줘', 'Write a short story about a rabbit'),
		insight: t(
			'작은 모델도 이야기는 쓰지만 문장이 짧고 되풀이돼요. 표현이 다양해지는 건 사전학습 데이터의 양 덕분이에요. 반복 억제를 올리면 되풀이가 줄어요.',
			'Small models write stories too, but sentences are short and repeat. Varied wording comes from more pretraining data. Raising the repetition penalty cuts repeats.',
		),
	},
] as const;

interface SideProps
{
	label: string;
	models: ChatModel[];
	value: string;
	onChange: (id: string) => void;
	answer: Answer;
	showProb: boolean;
}

/** 한쪽 모델과 그 답이에요. */
function Side({ label, models, value, onChange, answer, showProb }: SideProps): ReactElement
{
	const model = models.find((one) => one.id === value);
	return (
		<Card>
			<ModelPick label={label} models={models} value={value} onChange={onChange} />
			{continuesOnly(model) && <p className="lm-chat__note">{t('대화 틀 없이 이어 쓰기만 해요', 'Continues text only (no chat template)')}</p>}
			<div className="lm-chat__compare-answer" aria-live="polite">
				{answer.pieces.length === 0 && !answer.summary && (
					<p className="muted">{answer.running ? t('모델을 불러오는 중…', 'Loading the model…') : t('[보내면 답이 여기 나와요]', '[the answer shows here]')}</p>
				)}
				<AnswerText pieces={answer.pieces} showProb={showProb} running={answer.running} />
				{showProb && answer.summary && <ProbNote pieces={answer.pieces} />}
				{answer.summary && <AnswerMeta summary={answer.summary} cpu={answer.cpu} />}
				{answer.error && <Alert>{answer.error}</Alert>}
			</div>
		</Card>
	);
}

/** 두 모델을 고르고 같은 질문을 차례로 보내요 (GPU 하나라 한쪽씩). */
function Compare({ models }: { models: ChatModel[] }): ReactElement
{
	// 처음에는 다듬기 전(베이스 원본) ↔ 다듬은 뒤(SFT) 를 나란히 둬요
	const [left, setLeft] = useState(() => firstOf(models, 'base'));
	const [right, setRight] = useState(() => firstOf(models, 'sft'));
	const [example, setExample] = useState(0);
	const [question, setQuestion] = useState<string>(EXAMPLES[0].text);
	const [showProb, setShowProb] = useState(false);
	const [settings, setSettings] = useState(DEFAULT_SETTINGS);
	const [picked, setPicked] = useState<string | null>(null);
	// 두 모델이 다 이미지를 볼 때만 붙여요 (같은 질문이어야 비교가 돼요)
	const vision = seesImages(models, [left, right]);
	const image = vision ? picked : null;
	const one = useChatAnswer();
	const two = useChatAnswer();
	const running = one.answer.running || two.answer.running;
	const stopped = useRef(false);
	const send = async (): Promise<void> =>
	{
		const messages = oneQuestion(question, image);
		stopped.current = false;
		two.clear();
		await one.ask(left, messages, settings);
		if (!stopped.current)
		{
			await two.ask(right, messages, settings);
		}
	};
	const stop = (): void =>
	{
		stopped.current = true;
		one.stop();
		two.stop();
	};
	const pick = (index: number): void =>
	{
		setExample(index);
		setQuestion(EXAMPLES[index]?.text ?? '');
	};
	return (
		<>
			<ChipGroup label={t('예시 질문', 'Example questions')}>
				{EXAMPLES.map((item, index) => (
					<ToggleChip
						key={item.label}
						pressed={example === index}
						onClick={() => pick(index)}
					>
						{item.label}
					</ToggleChip>
				))}
			</ChipGroup>
			<div className="lm-chat__ask">
				<Field label={t('두 모델에게 같은 질문 보내기', 'Send the same question to both models')}>
					<textarea
						rows={2}
						value={question}
						onChange={(event) => setQuestion(event.target.value)}
					/>
				</Field>
				{vision && <QuestionImage image={image} onPick={setPicked} />}
				<div className="lm-chat__actions">
					<ToggleChip pressed={showProb} onClick={() => setShowProb(!showProb)}>{t('확률 보기', 'Show probabilities')}</ToggleChip>
					{running
						? <Button onClick={stop}>{t('멈추기', 'Stop')}</Button>
						: <Button variant="primary" disabled={!question.trim()} onClick={() => void send()}>{t('보내기', 'Send')}</Button>}
				</div>
			</div>
			<div className="lm-chat__pair">
				<Side label={t('왼쪽 모델', 'Left model')} models={models} value={left} onChange={setLeft} answer={one.answer} showProb={showProb} />
				<Side label={t('오른쪽 모델', 'Right model')} models={models} value={right} onChange={setRight} answer={two.answer} showProb={showProb} />
			</div>
			<div className="lm-chat__grid">
				<TechNote title={t('여기서 보이는 것', 'What to look for')}>
					<p>{EXAMPLES[example]?.insight}</p>
				</TechNote>
				<ChatSettingsCard settings={settings} onChange={setSettings} system={false} />
			</div>
		</>
	);
}

/** 7단계 채팅 · 비교예요: 두 모델에 같은 질문을 보내 무엇이 달라졌는지 보거나, 이름을 가리고 골라요. */
export function LmComparePage({ tab }: { tab: CompareTab }): ReactElement
{
	const { models, error } = useChatModels();
	const Body = tab === 'arena' ? Arena : Compare;
	return (
		<div className="lm-chat">
			<PageHeader step={7} title={t('채팅 · 비교', 'Chat · compare')}>
				{t(
					'학습한 모델에게 직접 물어봐요. 두 모델에 같은 질문을 보내면 무엇이 달라졌는지 바로 보여요.',
					'Ask your trained models directly. Send the same question to two models to see what changed.',
				)}
			</PageHeader>
			<ChipGroup label={t('보기', 'View')}>
				{TABS.map(([id, label, href]) => (
					<ToggleChip
						key={id}
						pressed={tab === id}
						onClick={() => { window.location.hash = href; }}
					>
						{label}
					</ToggleChip>
				))}
			</ChipGroup>
			{tab === 'arena' && (
				<p className="muted">
					{t(
						'모델 이름을 가리고 답만 보고 골라요. 이름을 알면 생기는 선입견 없이 비교하고, 고른 것은 DPO 학습 데이터가 돼요.',
						'Pick by the answers alone, with model names hidden. No name bias, and your picks become DPO training data.',
					)}
				</p>
			)}
			{error && <Alert>{error}</Alert>}
			{models?.length === 0 && <Card><NoModels /></Card>}
			{models && models.length > 0 && <Body models={models} />}
			<TechNoteGrid>
				<TechNote title={t('왜 이름을 가려요?', 'Why hide the names?')}>
					<p>
						{t(
							'"내가 만든 모델" 인 걸 알면 더 좋게 보이기 쉬워요. 이름을 가리고 고르면 답 품질만 비교돼요. 고른 답과 안 고른 답은 DPO 선호 쌍이 되어, 다음 학습에서 모델이 고른 답 쪽으로 가게 해요.',
							'Knowing which is "my model" makes it look better. Hiding names compares answer quality alone. Picked and other answers become DPO preference pairs that steer the next training toward the picks.',
						)}
					</p>
				</TechNote>
				<TechNote title={t('왜 한쪽씩 답해요?', 'Why one side at a time?')}>
					<p>
						{t(
							'GPU 가 하나라서 왼쪽 모델이 답을 다 쓰고 GPU 메모리를 비운 뒤 오른쪽 모델을 불러요. 학습이 GPU 를 쓰고 있으면 둘 다 CPU 로 답해서 학습을 방해하지 않아요.',
							'There is one GPU, so the left model finishes and frees GPU memory before the right one loads. If training is using the GPU, both answer on CPU so training is not disturbed.',
						)}
					</p>
				</TechNote>
			</TechNoteGrid>
		</div>
	);
}
