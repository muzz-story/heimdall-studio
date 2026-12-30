import type { ReactElement, ReactNode } from 'react';

import { t } from '@/shared/i18n';

import { LM_STEPS, type Route, type Step, stepHash, STEPS, type Studio } from '../routes';

/** 바로가기 하나예요 (이름 · 아이콘 · 주소 · 주소 둘째 칸). 화면이 아직 없으면 주소를 비워요 ("준비 중"). */
type Shortcut = [string, ReactNode, Route?, string?];

const SETTINGS: Shortcut = [t('설정', 'Settings'), (
	<g key="s">
		<circle cx="12" cy="12" r="3" />
		<path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1" />
	</g>
), 'settings'];
const LOGS: Shortcut = [
	t('시스템 기록', 'System log'), <path key="l" d="M6 3h9l4 4v14H6zM9 9h7M9 13h7M9 17h4M4 7v14h2" />, 'logs',
];
const QUEUE: Shortcut = [t('작업 큐', 'Job queue'), <path key="j" d="M4 6h16M4 12h16M4 18h10" />, 'queue'];
const FLASK = <path key="e" d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3M7.5 15h9" />;

interface Menu
{
	label: string;
	/** 단계 위에 놓는 바로가기 (LM 의 빠른 시작 · 채팅해 보기). */
	top: readonly Shortcut[];
	steps: readonly Step[];
	/** 단계 아래 바로가기. */
	extras: readonly Shortcut[];
}

/** 스튜디오마다 단계 메뉴예요. LM 화면은 M1 부터 생겨서 지금은 모두 준비 중이에요 (설정 · 시스템 기록은 공통). */
const MENUS: Record<Studio, Menu> = {
	stt: {
		label: t('파이프라인 10단계', '10-step pipeline'),
		top: [],
		steps: STEPS,
		extras: [
			[t('데이터 출처 장부', 'Data sources'), <path key="d" d="M5 4h11l3 3v13H5zM8 10h8M8 14h8M8 18h5" />, 'import'],
			[t('실험 기록', 'Experiments'), FLASK, 'experiments'],
			SETTINGS,
			QUEUE,
			LOGS,
		],
	},
	lm: {
		label: t('LM 파이프라인 8단계', '8-step LM pipeline'),
		top: [
			[t('빠른 시작', 'Quick start'), <path key="q" d="M13 3 4 14h7l-1 7 9-11h-7z" />, 'lm', 'quick'],
			[t('채팅해 보기', 'Playground'), <path key="c" d="M4 5h16v11H9l-5 4z" />, 'lm', 'play'],
		],
		steps: LM_STEPS,
		extras: [
			[t('기법 라이브러리', 'Technique library'), <path key="b" d="M5 4h6v16H5zM13 4h6v16h-6zM7 8h2M15 8h2" />, 'lm', 'library'],
			[t('모델 비교', 'Model compare'), <path key="v" d="M4 20V10M10 20V4M16 20v-7M22 20H2" />, 'lm', 'bench'],
			[t('학습 기록', 'Runs'), FLASK, 'lm', 'runs'],
			[t('모델 저장소', 'Model store'), <path key="m" d="M4 7l8-4 8 4v10l-8 4-8-4zM4 7l8 4 8-4M12 11v10" />, 'lm', 'models'],
			SETTINGS,
			QUEUE,
		],
	},
};

function Later(): ReactElement
{
	return <span className="step-menu__later">{t('준비 중', 'Coming soon')}</span>;
}

interface ExtraProps
{
	label: string;
	icon: ReactNode;
	target: Route | undefined;
	targetArg?: string;
	route: Route;
	arg?: string;
}

/** 바로가기 하나예요. 화면이 없으면 "준비 중" 이에요. */
function Extra({ label, icon, target, targetArg, route, arg }: ExtraProps): ReactElement
{
	const svg = (
		<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
			{icon}
		</svg>
	);
	if (!target)
	{
		return <span className="step-menu__item step-menu__item--off">{svg}{label}<Later /></span>;
	}
	const on = route === target && (targetArg === undefined || targetArg === arg);
	return (
		<a
			href={stepHash(target, targetArg)}
			className={`step-menu__item${on ? ' step-menu__item--on' : ''}`}
			aria-current={on ? 'page' : undefined}
		>
			{svg}{label}
		</a>
	);
}

interface ShortcutsProps
{
	items: readonly Shortcut[];
	route: Route;
	arg?: string;
	className: string;
}

/** 바로가기 목록이에요. */
function Shortcuts({ items, route, arg, className }: ShortcutsProps): ReactElement
{
	return (
		<ul className={className}>
			{items.map(([label, icon, target, targetArg]) => (
				<li key={label}>
					<Extra
						label={label}
						icon={icon}
						target={target}
						targetArg={targetArg}
						route={route}
						arg={arg}
					/>
				</li>
			))}
		</ul>
	);
}

/** 지금 화면이 그 단계인지예요. 단계에 arg 가 없으면 주소의 나머지(작업 id 등)는 안 봐요. */
function isOn(step: Step, route: Route, arg: string | undefined): boolean
{
	// LM 클라우드로 보내기(#/lm/cloud)는 6단계 학습의 일부예요
	const owner = route === 'lm' && arg === 'cloud' ? 'train' : arg;
	return route === step.route && (step.arg === undefined || step.arg === owner);
}

interface StepMenuProps
{
	studio: Studio;
	route: Route;
	/** 주소의 두 번째 칸 (#/lm/train 의 train). */
	arg?: string;
}

/** 스튜디오의 단계 메뉴예요. 화면이 있는 단계만 눌러져요. */
export function StepMenu({ studio, route, arg }: StepMenuProps): ReactElement
{
	const menu = MENUS[studio];
	return (
		<nav className="step-menu" aria-label={t('파이프라인 단계', 'Pipeline steps')}>
			{menu.top.length > 0 && <Shortcuts items={menu.top} route={route} arg={arg} className="step-menu__list" />}
			<p className="step-menu__label">{menu.label}</p>
			<ol className="step-menu__list">
				{menu.steps.map((step) => (
					<li key={step.number}>
						{step.route
							? (
								<a
									href={stepHash(step.route, step.arg)}
									className={`step-menu__item${isOn(step, route, arg) ? ' step-menu__item--on' : ''}`}
									aria-current={isOn(step, route, arg) ? 'page' : undefined}
								>
									<span className="step-menu__number">{step.number}</span>{step.label}
								</a>
							)
							: (
								<span className="step-menu__item step-menu__item--off">
									<span className="step-menu__number">{step.number}</span>{step.label}<Later />
								</span>
							)}
					</li>
				))}
			</ol>
			<Shortcuts items={menu.extras} route={route} arg={arg} className="step-menu__list step-menu__extras" />
		</nav>
	);
}
