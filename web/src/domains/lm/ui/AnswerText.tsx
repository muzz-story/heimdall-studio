import type { ReactElement } from 'react';

import { t } from '@/shared/i18n';

import { type ChatModel, type ChatPiece, type ChatSummary, leastSure, modelLabel, percent, UNSURE } from '../model/chat';

/** 후보를 "글"(확률) 로 이어요. 한 글자의 일부 바이트뿐인 후보(혼자는 글자가 안 되는)는 빼요. */
function others(piece: ChatPiece): string
{
	return piece.top
		.filter(([token]) => token !== piece.token && token.trim() && !token.includes('\ufffd'))
		.slice(0, 2)
		.map(([token, p]) => `"${token}"(${percent(p)})`)
		.join(' · ');
}

interface AnswerTextProps
{
	pieces: ChatPiece[];
	/** 확률 보기: 덜 확신한 조각을 칠하고, 올리면 후보를 보여요. */
	showProb: boolean;
	running?: boolean;
}

/** 모델이 쓴 답이에요. 확률 보기를 켜면 덜 확신한 토큰이 칠해져요. */
export function AnswerText({ pieces, showProb, running = false }: AnswerTextProps): ReactElement
{
	return (
		<p className="lm-chat__text">
			{pieces.map((piece, index) => (showProb && piece.p < UNSURE
				? (
					<mark key={index} className="lm-chat__unsure" title={`${percent(piece.p)} · ${others(piece)}`}>
						{piece.token}
						<span className="sr-only">{` (${percent(piece.p)})`}</span>
					</mark>
				)
				: <span key={index}>{piece.token}</span>))}
			{running && <span className="lm-chat__cursor" aria-hidden="true" />}
		</p>
	);
}

/** 확률 보기를 켰을 때, 가장 덜 확신한 토큰을 한 문장으로 풀어요. */
export function ProbNote({ pieces }: { pieces: ChatPiece[] }): ReactElement
{
	const low = leastSure(pieces);
	if (!low)
	{
		return <p className="lm-chat__note">{t('모든 토큰을 50% 넘게 확신하고 골랐어요.', 'Every token was picked with more than 50% confidence.')}</p>;
	}
	const alt = others(low);
	const picked = t(
		`색칠된 곳은 모델이 덜 확신한 토큰이에요. "${low.token.trim()}" 은 ${percent(low.p)} 로 골랐어요.`,
		`Highlighted tokens are the ones the model was less sure of. "${low.token.trim()}" was picked at ${percent(low.p)}.`,
	);
	return (
		<p className="lm-chat__note">
			{picked}
			{alt && t(` 다른 후보는 ${alt} 였어요.`, ` Other candidates were ${alt}.`)}
		</p>
	);
}

/** 답의 토큰 수 · 속도 · 장치예요. */
export function AnswerMeta({ summary, cpu }: { summary: ChatSummary; cpu: boolean }): ReactElement
{
	const device = summary.device === 'cpu' ? 'CPU' : 'GPU';
	return (
		<p className="lm-chat__meta mono">
			{t(
				`${summary.tokens} 토큰 · ${summary.tok_s} tok/s · ${summary.seconds}초 · ${device} (불러오기 ${summary.load_s}초)`,
				`${summary.tokens} tokens · ${summary.tok_s} tok/s · ${summary.seconds}s · ${device} (load ${summary.load_s}s)`,
			)}
			{cpu && ` · ${t('학습이 GPU 를 써서 CPU 로 답했어요', 'Answered on CPU because training uses the GPU')}`}
		</p>
	);
}

interface ModelPickProps
{
	label: string;
	models: ChatModel[];
	value: string;
	onChange: (id: string) => void;
}

/** 답할 모델 고르기예요. */
export function ModelPick({ label, models, value, onChange }: ModelPickProps): ReactElement
{
	return (
		<label className="lm-chat__pick">
			<span className="lm-chat__pick-label">{label}</span>
			<select value={value} onChange={(event) => onChange(event.target.value)}>
				{models.map((model) => (
					<option key={model.id} value={model.id}>{modelLabel(model)}</option>
				))}
			</select>
		</label>
	);
}

/** 고를 모델이 없을 때 안내예요. */
export function NoModels(): ReactElement
{
	return (
		<p className="muted">
			{t(
				'답할 모델이 아직 없어요. 6단계 학습에서 학습을 하나 끝내면 여기에 보여요 (SFT 실험을 만들면 베이스 원본도 같이 보여요).',
				'No model to chat with yet. Finish a training in step 6 and it shows up here (making an SFT experiment also adds its original base).',
			)}
			{' '}
			<a href="#/lm/train">{t('6단계 학습으로', 'Go to step 6')}</a>
		</p>
	);
}
