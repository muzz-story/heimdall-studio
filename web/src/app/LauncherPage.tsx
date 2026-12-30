import './LauncherPage.css';

import type { ReactElement } from 'react';

import { t } from '@/shared/i18n';
import { Badge, Card, PageHeader, type Tone } from '@/shared/ui';

import { LM_STEPS, type Step, STEPS, type Studio, studioHash } from './routes';

interface StudioCard
{
	studio: Studio;
	name: string;
	what: string;
	badge: [string, Tone];
	steps: readonly Step[];
}

const CARDS: readonly StudioCard[] = [
	{
		studio: 'stt',
		name: 'STT Studio',
		what: t(
			'음성 인식 모델을 데이터 수집부터 배포까지 만들어요.',
			'Build a speech recognition model from data collection to deployment.',
		),
		badge: [t('쓸 수 있어요', 'Ready'), 'success'],
		steps: STEPS,
	},
	{
		studio: 'lm',
		name: 'LM Studio',
		what: t(
			'언어 모델을 파인튜닝하거나 처음부터 학습해서 차이를 직접 봐요.',
			'Fine-tune a language model or train one from scratch, and see the difference yourself.',
		),
		badge: [t('만드는 중', 'In progress'), 'neutral'],
		steps: LM_STEPS,
	},
];

/** 두 스튜디오가 같이 쓰는 화면이에요 (이름 · 주소). */
const COMMON: [string, string][] = [
	[t('환경 점검', 'Environment check'), '#/env'],
	[t('설정 · 계정', 'Settings · accounts'), '#/settings'],
	[t('시스템 기록', 'System log'), '#/logs'],
];

/** 스튜디오 카드 하나예요: 하는 일 · 단계 · 열기 (그 스튜디오에서 마지막으로 본 화면으로). */
function StudioChoice({ card }: { card: StudioCard }): ReactElement
{
	return (
		<Card title={card.name} aside={<Badge tone={card.badge[1]}>{card.badge[0]}</Badge>} className="launcher__card">
			<p className="muted">{card.what}</p>
			<p className="launcher__label">
				{t(`파이프라인 ${card.steps.length}단계`, `${card.steps.length}-step pipeline`)}
			</p>
			<ul className="launcher__steps">
				{card.steps.map((step) => <li key={step.number}>{step.label}</li>)}
			</ul>
			<a className="button button--primary launcher__open" href={studioHash(card.studio)}>
				{t(`${card.name} 열기`, `Open ${card.name}`)}
			</a>
		</Card>
	);
}

/** 스튜디오 선택 화면이에요 (#/). 로그인하면 여기로 와요. */
export function LauncherPage(): ReactElement
{
	return (
		<div className="launcher">
			<PageHeader step="Heimdall" title={t('어떤 스튜디오를 열까요?', 'Which studio do you want to open?')}>
				{t(
					'두 스튜디오는 계정 · GPU · 작업 큐 · 설정을 같이 써요. 들어간 뒤에도 상단바에서 바로 바꿀 수 있어요.',
					'Both studios share accounts, the GPU, the job queue and settings. Switch any time from the top bar.',
				)}
			</PageHeader>
			<div className="launcher__studios">
				{CARDS.map((card) => <StudioChoice key={card.studio} card={card} />)}
			</div>
			<Card title={t('같이 쓰는 화면', 'Shared screens')}>
				<ul className="launcher__common">
					{COMMON.map(([name, href]) => <li key={href}><a href={href}>{name}</a></li>)}
				</ul>
			</Card>
		</div>
	);
}
