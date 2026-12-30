import './ToggleChip.css';

import type { ReactElement, ReactNode } from 'react';

export interface ToggleChipProps
{
	pressed: boolean;
	onClick: () => void;
	children: ReactNode;
}

/** 눌림 상태가 있는 알약 모양 버튼이에요 (필터 · 재생 속도 · 반복). */
export function ToggleChip({ pressed, onClick, children }: ToggleChipProps): ReactElement
{
	return (
		<button
			type="button"
			className={`toggle-chip${pressed ? ' toggle-chip--on' : ''}`}
			aria-pressed={pressed}
			onClick={onClick}
		>
			{children}
		</button>
	);
}

export interface ChipGroupProps
{
	/** 묶음 이름. 화면 읽기 프로그램이 읽어요. */
	label: string;
	children: ReactNode;
	/** 이름을 칩 위에 입력칸 라벨처럼 보여요. 값을 고르는 칸(학습률 · 형식)이면 켜요. */
	showLabel?: boolean;
}

/** 같은 뜻의 칩 · 체크박스를 한 줄로 묶어요. */
export function ChipGroup({ label, children, showLabel = false }: ChipGroupProps): ReactElement
{
	const group = <div className="chip-group" role="group" aria-label={label}>{children}</div>;
	if (!showLabel)
	{
		return group;
	}
	return (
		<div className="chip-field">
			<span className="chip-field__label" aria-hidden="true">{label}</span>
			{group}
		</div>
	);
}
