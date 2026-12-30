import type { ReactElement } from 'react';

import { Field } from '@/shared/ui';

interface NumberProps
{
	label: string;
	value: number;
	min: number;
	max: number;
	step: number;
	hint?: string;
	onChange: (value: number) => void;
}

/** 숫자 설정 하나예요. 범위 밖 값은 범위 끝으로 맞춰요. */
export function NumberField(
	{ label, value, min, max, step, hint, onChange }: NumberProps,
): ReactElement
{
	return (
		<Field label={label} hint={hint}>
			<input
				type="number"
				className="mono"
				min={min}
				max={max}
				step={step}
				value={value}
				onChange={(event) =>
					onChange(Math.min(max, Math.max(min, Number(event.target.value) || min)))}
			/>
		</Field>
	);
}
