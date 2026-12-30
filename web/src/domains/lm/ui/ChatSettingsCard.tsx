import type { ReactElement } from 'react';

import { t } from '@/shared/i18n';
import { Button, Card, ChipGroup, Field, ToggleChip } from '@/shared/ui';

import type { SavedAnswers } from '../api/chatApi';
import type { ChatSettings } from '../model/chat';
import { NumberField } from './NumberField';

interface SettingsProps
{
	settings: ChatSettings;
	onChange: (settings: ChatSettings) => void;
	/** 시스템 프롬프트 칸을 보일지 (비교 화면은 숨겨요). */
	system?: boolean;
}

/** 답 쓰기 설정이에요: 시스템 프롬프트 · 뽑기 값 · 실행 위치. */
export function ChatSettingsCard({ settings, onChange, system = true }: SettingsProps): ReactElement
{
	const set = (values: Partial<ChatSettings>): void => onChange({ ...settings, ...values });
	return (
		<Card title={t('설정', 'Settings')}>
			<div className="lm-chat__form">
				{system && (
					<Field label={t('시스템 프롬프트', 'System prompt')} hint={t('대화 틀이 있는 모델만 읽어요', 'Only models with a chat template read it')}>
						<textarea
							rows={3}
							value={settings.system}
							onChange={(event) => set({ system: event.target.value })}
						/>
					</Field>
				)}
				<NumberField
					label="temperature"
					value={settings.temperature}
					min={0}
					max={2}
					step={0.1}
					hint={t('0 이면 늘 1등 토큰, 클수록 다양해요', '0 always takes the top token; higher is more varied')}
					onChange={(temperature) => set({ temperature })}
				/>
				<NumberField
					label="top_p"
					value={settings.top_p}
					min={0.05}
					max={1}
					step={0.05}
					hint={t('확률 합이 이만큼인 후보에서만 뽑아요', 'Samples only from candidates summing to this')}
					onChange={(top_p) => set({ top_p })}
				/>
				<NumberField
					label={t('최대 토큰', 'Max tokens')}
					value={settings.max_tokens}
					min={1}
					max={2048}
					step={32}
					hint={t('답이 이 길이에서 끊겨요', 'The answer stops at this length')}
					onChange={(max_tokens) => set({ max_tokens })}
				/>
				<NumberField
					label={t('반복 억제', 'Repetition penalty')}
					value={settings.repetition_penalty}
					min={1}
					max={2}
					step={0.05}
					hint={t('1 = 안 함. 같은 말 되풀이를 줄여요', '1 = off. Reduces repeating the same words')}
					onChange={(repetition_penalty) => set({ repetition_penalty })}
				/>
				<ChipGroup label={t('실행 위치', 'Run on')} showLabel>
					<ToggleChip pressed={settings.device === 'auto'} onClick={() => set({ device: 'auto' })}>{t('GPU (비었을 때)', 'GPU (when free)')}</ToggleChip>
					<ToggleChip pressed={settings.device === 'cpu'} onClick={() => set({ device: 'cpu' })}>CPU</ToggleChip>
				</ChipGroup>
				<p className="field__hint">{t('학습이 GPU 를 쓰고 있으면 CPU 로 바꿔서 써요.', 'If training is using the GPU, it switches to CPU.')}</p>
			</div>
		</Card>
	);
}

interface SavedProps
{
	saved: SavedAnswers | null;
	exported: string | null;
	busy: boolean;
	onExport: () => void;
}

/** 저장한 답 · 학습 데이터로 내보내기예요. */
export function SavedCard({ saved, exported, busy, onExport }: SavedProps): ReactElement
{
	const { good, edited } = saved ?? { good: 0, edited: 0 };
	return (
		<Card title={t('저장한 답', 'Saved answers')}>
			<p>
				{t(`좋은 답 ${good} · 고친 답 ${edited}`, `Good ${good} · Edited ${edited}`)}
				<span className="muted">{t(' (아직 안 내보낸 것)', ' (not exported yet)')}</span>
			</p>
			<Button size="sm" disabled={busy || good + edited === 0} onClick={onExport}>
				{t('다음 학습 데이터로 내보내기', 'Export as training data')}
			</Button>
			{exported && (
				<p className="lm-chat__note">
					{t('내보냈어요: ', 'Exported: ')}
					<span className="mono">{exported}</span>
					{t('. 6단계 새 SFT 학습의 데이터로 고를 수 있어요. ', '. Pick it as data for a new SFT run in step 6. ')}
					<a href="#/lm/train">{t('6단계 학습으로', 'Go to step 6')}</a>
				</p>
			)}
		</Card>
	);
}
