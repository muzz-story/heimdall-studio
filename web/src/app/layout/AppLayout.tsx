import './AppLayout.css';

import type { CSSProperties, ReactElement, ReactNode } from 'react';

import { type Env, GpuChip } from '@/domains/environment';
import { type Lang, lang, setLang, t } from '@/shared/i18n';

import { type Route, type Studio, studioHash } from '../routes';
import { AppFooter } from './AppFooter';
import { StepMenu } from './StepMenu';
import { MAX_WIDTH, MIN_WIDTH, usePanelWidth } from './usePanelWidth';

/** 화면 언어 토글의 칸이에요 (코드 · 보이는 글자 · 풀어 쓴 이름). */
const LANGS: [Lang, string, string][] = [['ko', 'KO', '한국어'], ['en', 'EN', 'English']];

/** 상단바의 화면 언어 토글이에요. 지금 언어 칸이 눌린 모양이고, 다른 칸을 누르면 바뀌어요. */
function LangToggle(): ReactElement
{
	return (
		<div className="top-bar__segment" role="group" aria-label={t('화면 언어', 'Display language')}>
			{LANGS.map(([code, short, name]) => (
				<button
					key={code}
					type="button"
					className="top-bar__toggle"
					lang={code}
					title={name}
					aria-label={name}
					aria-pressed={lang === code}
					onClick={() => lang !== code && setLang(code)}
				>
					{short}
				</button>
			))}
		</div>
	);
}

/** 스튜디오 전환 칸이에요 (주소 · 이름). */
const STUDIOS: [Studio, string][] = [['stt', 'STT Studio'], ['lm', 'LM Studio']];

/** 상단바 브랜드 옆 줄이에요: 스튜디오 선택 화면이면 안내, 아니면 지금 스튜디오가 다루는 것. */
const SUBTITLES: Record<Studio | 'home', string> = {
	home: t('스튜디오를 고르세요', 'Pick a studio'),
	stt: t('Heimdall · 음성 인식', 'Heimdall · Speech to text'),
	lm: t('Heimdall · 언어 모델', 'Heimdall · Language models'),
};

/** 상단바의 스튜디오 전환이에요. 각 스튜디오에서 마지막으로 본 화면으로 가요. */
function StudioSwitch({ studio }: { studio: Studio | null }): ReactElement
{
	return (
		<nav className="top-bar__segment" aria-label={t('스튜디오 전환', 'Switch studio')}>
			{STUDIOS.map(([code, name]) => (
				<a
					key={code}
					className="top-bar__toggle"
					href={studioHash(code)}
					aria-current={studio === code ? 'page' : undefined}
				>
					{name}
				</a>
			))}
		</nav>
	);
}

interface AppLayoutProps
{
	env: Env | null;
	route: Route;
	/** 주소의 두 번째 칸 (#/lm/train 의 train). 단계 메뉴가 지금 단계를 찾아요. */
	arg?: string;
	/** 지금 스튜디오. 스튜디오 선택 화면이면 null 이고, 단계 메뉴를 숨겨요. */
	studio: Studio | null;
	/** 오른쪽 도우미 패널. null 이면 접어요. */
	assistant: ReactNode | null;
	onToggleAssistant: () => void;
	/** 지금 화면의 사용 설명 패널. null 이면 접어요. */
	help: ReactNode | null;
	onToggleHelp: () => void;
	/** 로그인한 사용자 이름. 계정이 없는 모드면 null. */
	user: string | null;
	/** 로그인했으면 로그아웃, 아니면 null. */
	onLogout: (() => void) | null;
	/** 계정이 아직 없어 이 PC 에서만 열리는 모드예요. 설정으로 가는 표시를 둬요. */
	loginOff: boolean;
	children: ReactNode;
}

/** 상단바 · 단계 메뉴 · 작업 영역(맨 아래 출처 줄) · 도우미 패널 틀이에요 (디자인 가이드 4장). */
export function AppLayout(props: AppLayoutProps): ReactElement
{
	const { env, route, arg, studio, assistant, onToggleAssistant, help, onToggleHelp } = props;
	const { user, onLogout, loginOff, children } = props;
	const panel = usePanelWidth();
	const panelStyle = { '--assistant-width': `${String(panel.width)}px` } as CSSProperties;
	return (
		<>
			<header className="top-bar">
				<a className="top-bar__brand" href="#/" title={t('스튜디오 선택', 'Pick a studio')}>
					<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
						<circle cx="12" cy="12" r="9" />
						<circle cx="12" cy="12" r="3.5" />
					</svg>
					Heimdall
				</a>
				<StudioSwitch studio={studio} />
				<span className="top-bar__project">{SUBTITLES[studio ?? 'home']}</span>
				<span className="top-bar__space" />
				<GpuChip env={env} />
				<button
					type="button"
					className="top-bar__toggle"
					aria-pressed={help !== null}
					onClick={onToggleHelp}
				>
					{t('사용 설명', 'Help')}
				</button>
				<button
					type="button"
					className="top-bar__toggle"
					aria-pressed={assistant !== null}
					onClick={onToggleAssistant}
				>
					{t('도우미', 'Assistant')}
				</button>
				<LangToggle />
				{loginOff && (
					<a
						className="top-bar__off"
						href="#/settings"
						title={t('설정에서 첫 관리자를 만들면 로그인이 켜져요', 'Create the first admin in Settings to turn on sign-in')}
					>
						{t('로그인 꺼짐 · 이 PC 에서만', 'Sign-in off · this PC only')}
					</a>
				)}
				{user && <span className="top-bar__user mono">{user}</span>}
				{onLogout && (
					<button type="button" className="top-bar__toggle" onClick={onLogout}>{t('로그아웃', 'Sign out')}</button>
				)}
			</header>
			<div className="app-layout">
				{studio && <StepMenu studio={studio} route={route} arg={arg} />}
				<main className="app-layout__work">
					{children}
					<AppFooter env={env} />
				</main>
				{help}
				{assistant !== null && (
					<aside className="app-layout__assistant" style={panelStyle}>
						<div
							className="app-layout__resize"
							role="separator"
							aria-orientation="vertical"
							aria-label={t(
								'도우미 너비 (끌거나 ← → 키, 두 번 누르면 처음 너비)',
								'Assistant width (drag or ← → keys, double-click to reset)',
							)}
							aria-valuemin={MIN_WIDTH}
							aria-valuemax={MAX_WIDTH}
							aria-valuenow={panel.width}
							tabIndex={0}
							title={t('끌어서 너비 바꾸기 · 두 번 누르면 처음 너비', 'Drag to resize · double-click to reset')}
							{...panel.handle}
						/>
						{assistant}
					</aside>
				)}
			</div>
		</>
	);
}
