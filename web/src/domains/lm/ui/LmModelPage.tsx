import './LmSteps.css';

import type { ReactElement } from 'react';

import { t } from '@/shared/i18n';
import { Card, Checkbox, ChipGroup, DataTable, Field, PageHeader, TechNote, TechNoteGrid, ToggleChip } from '@/shared/ui';

import { useRecipe } from '../hooks/useRecipe';
import {
	type Arch,
	ARCH_PRESETS,
	CATALOG,
	DEFAULT_MOE,
	estimateVram,
	gptParams,
	gqaHeads,
	type Moe,
	type Recipe,
} from '../model/recipe';
import { NumberField } from './NumberField';
import { FitBadge, MethodCards, RecipeSummary, StepNav, useVram } from './RecipeParts';
import { StageCard } from './StageCard';

interface PartProps
{
	recipe: Recipe;
	change: (values: Partial<Recipe>) => void;
	vram: number | undefined;
}

/** 베이스 모델 표예요. 행을 누르면 골라요. 목록에 없는 모델은 이름을 직접 적어요. */
function BaseTable({ recipe, change, vram }: PartProps): ReactElement
{
	return (
		<Card title={t('베이스 모델', 'Base model')}>
			<DataTable label={t('베이스 모델', 'Base models')}>
				<thead>
					<tr>
						<th scope="col">{t('선택', 'Pick')}</th>
						<th scope="col">{t('모델', 'Model')}</th>
						<th scope="col">{t('크기', 'Size')}</th>
						<th scope="col">{t('라이선스', 'License')}</th>
						<th scope="col">{t('상업 사용', 'Commercial')}</th>
						<th scope="col">{t('이 PC', 'This PC')}</th>
					</tr>
				</thead>
				<tbody>
					{CATALOG.map((model) => (
						<tr key={model.id}>
							<td>
								<input
									type="radio"
									name="lm-base"
									aria-label={model.id}
									checked={recipe.base === model.id}
									onChange={() => change({ base: model.id, adapter: '' })}
								/>
							</td>
							<td className="mono">
								{model.id}
								{model.gated && <span className="muted"> · {t('승인 필요', 'gated')}</span>}
								{model.vision && <span className="muted"> · {t('이미지 (VLM)', 'images (VLM)')}</span>}
							</td>
							<td className="mono">{model.params}B</td>
							<td>{model.license}</td>
							<td>{model.commercial === 'yes' ? t('가능', 'Yes') : t('조건부', 'Conditional')}</td>
							<td>
								<FitBadge
									vram={vram}
									need={estimateVram({ ...recipe, base: model.id })}
								/>
							</td>
						</tr>
					))}
				</tbody>
			</DataTable>
			<Field
				label={t('다른 모델 (Hugging Face 이름이나 데이터 폴더 안 폴더)', 'Another model (Hugging Face name or a folder in the data folder)')}
				hint={t('승인 모델(Gemma · Llama)은 설정에서 Hugging Face 토큰을 넣어야 받아요', 'Gated models (Gemma, Llama) need a Hugging Face token in Settings')}
			>
				<input className="mono" value={recipe.base} onChange={(event) => change({ base: event.target.value.trim(), adapter: '' })} />
			</Field>
		</Card>
	);
}

const TECHS: readonly [keyof Arch, string, string][] = [
	['rope', 'RoPE', t('회전 위치 인코딩', 'rotary positions')],
	['swiglu', 'SwiGLU', t('게이트 활성화', 'gated activation')],
	['qk_norm', 'QK-Norm', t('Q · K 정규화', 'Q · K normalization')],
	['rms_norm', 'RMSNorm', t('평균을 빼지 않는 정규화', 'normalization without mean')],
	['gated_attention', 'Gated Attention', t('어텐션 출력 게이트', 'attention output gate')],
	['deltanet', 'Gated DeltaNet', t('4층 중 3층을 선형 어텐션으로', 'linear attention in 3 of 4 layers')],
];

const BALANCES: readonly [Moe['balance'], string][] = [
	['bias', t('bias (보조 loss 없음)', 'bias (no aux loss)')],
	['aux', t('보조 loss', 'aux loss')],
	['none', t('끔', 'off')],
];

/** MoE 스위치예요: 켜면 전문가 수 · 토큰마다 쓰는 수 · 공유 전문가 · 부하 분산 방식을 정해요. */
function MoeSwitch({ moe, set }: { moe: Moe | null; set: (moe: Moe | null) => void }): ReactElement
{
	const change = (values: Partial<Moe>): void => set({ ...(moe ?? DEFAULT_MOE), ...values });
	return (
		<div className="lm-chat__form">
			<Checkbox
				checked={moe !== null}
				onChange={(event) => set(event.target.checked ? DEFAULT_MOE : null)}
				label={<><b>MoE</b> <span className="muted">{t('전문가 여럿 중 몇 개만 쓰는 피드포워드', 'feed-forward that uses a few of many experts')}</span></>}
			/>
			{moe && (
				<>
					<div className="lm-steps__row">
						<NumberField label={t('전문가', 'Experts')} value={moe.experts} min={2} max={64} step={1} onChange={(experts) => change({ experts, top_k: Math.min(moe.top_k, experts) })} />
						<NumberField label="top-k" value={moe.top_k} min={1} max={Math.min(8, moe.experts)} step={1} onChange={(top_k) => change({ top_k })} />
						<NumberField label={t('공유 전문가', 'Shared experts')} value={moe.shared} min={0} max={4} step={1} onChange={(shared) => change({ shared })} />
					</div>
					<ChipGroup label={t('부하 분산', 'Load balancing')} showLabel>
						{BALANCES.map(([balance, label]) => (
							<ToggleChip
								key={balance}
								pressed={moe.balance === balance}
								onClick={() => change({ balance })}
							>
								{label}
							</ToggleChip>
						))}
					</ChipGroup>
				</>
			)}
		</div>
	);
}

/** 처음부터 학습할 작은 GPT 구조예요. */
function ArchCard({ recipe, change, vram }: PartProps): ReactElement
{
	const arch = recipe.arch;
	const set = (values: Partial<Arch>): void => change({ arch: { ...arch, ...values } });
	const gqa = (on: boolean): number | null => (on ? gqaHeads(arch.heads) : null);
	const params = gptParams(arch);
	const active = gptParams(arch, 32000, true);
	const applyPreset = (preset: Recipe['preset']): void =>
		change({ preset, arch: { ...arch, ...ARCH_PRESETS[preset] } });
	return (
		<Card
			title={t('모델 구조 · 기법 스위치', 'Model structure · technique switches')}
			aside={<a href="#/lm/library">{t('기법 라이브러리 →', 'Technique library →')}</a>}
		>
			<div className="lm-chat__form">
				<ChipGroup label={t('프리셋', 'Preset')} showLabel>
					{(['gpt2', 'modern'] as const).map((preset) => (
						<ToggleChip
							key={preset}
							pressed={recipe.preset === preset}
							onClick={() => applyPreset(preset)}
						>
							{preset === 'gpt2' ? t('GPT-2 방식 (2019)', 'GPT-2 style (2019)') : t('Modern (요즘 방식)', 'Modern')}
						</ToggleChip>
					))}
				</ChipGroup>
				<div className="lm-steps__row">
					<NumberField label={t('레이어', 'Layers')} value={arch.layers} min={1} max={48} step={1} onChange={(layers) => set({ layers })} />
					<NumberField label="d_model" value={arch.d_model} min={64} max={2048} step={64} onChange={(d_model) => set({ d_model })} />
					<NumberField label={t('헤드', 'Heads')} value={arch.heads} min={1} max={32} step={1} onChange={(heads) => set({ heads })} />
					<NumberField label={t('컨텍스트', 'Context')} value={arch.context} min={64} max={4096} step={64} onChange={(context) => set({ context })} />
				</div>
				<div className="lm-steps__row">
					{TECHS.map(([key, name, line]) => (
						<Checkbox
							key={key}
							checked={Boolean(arch[key])}
							onChange={(event) => set({ [key]: event.target.checked })}
							label={<><b>{name}</b> <span className="muted">{line}</span></>}
						/>
					))}
					<Checkbox
						checked={arch.kv_heads !== null}
						disabled={arch.mla !== null}
						onChange={(event) => set({ kv_heads: gqa(event.target.checked) })}
						label={<><b>GQA</b> <span className="muted">{t('K · V 헤드 나눠 쓰기', 'shared K · V heads')}</span></>}
					/>
					<Checkbox
						checked={arch.mla !== null}
						onChange={(event) =>
							set({ mla: event.target.checked ? { latent: null } : null })}
						label={<><b>MLA</b> <span className="muted">{t('K · V 를 잠재 벡터로 압축', 'K · V compressed to a latent')}</span></>}
					/>
					{arch.gated_attention && (
						<Checkbox
							checked={arch.gated_attention === 'element'}
							onChange={(event) => set({ gated_attention: event.target.checked ? 'element' : true })}
							label={<><b>{t('원소마다 게이트', 'Element-wise gate')}</b> <span className="muted">{t('헤드마다 값 하나 대신', 'instead of one per head')}</span></>}
						/>
					)}
				</div>
				<MoeSwitch moe={arch.moe} set={(moe) => set({ moe })} />
				<p className="lm-chat__note">
					{t(
						`추정 파라미터 약 ${(params / 1e6).toFixed(1)}M${active === params ? '' : ` (토큰마다 ${(active / 1e6).toFixed(1)}M)`} · 예상 VRAM 약 ${estimateVram(recipe).toFixed(1)}GB (어휘 32,000 기준) · d_model 은 헤드 × 2 의 배수여야 해요`,
						`About ${(params / 1e6).toFixed(1)}M parameters${active === params ? '' : ` (${(active / 1e6).toFixed(1)}M per token)`} · about ${estimateVram(recipe).toFixed(1)}GB VRAM (32,000 vocab) · d_model must be a multiple of heads × 2`,
					)}
					{' '}<FitBadge need={estimateVram(recipe)} vram={vram} />
				</p>
			</div>
		</Card>
	);
}

/** 3단계 모델이에요: 학습 방식을 고르고, 베이스 모델이나 모델 구조를 정해요. */
export function LmModelPage(): ReactElement
{
	const { recipe, change, replace } = useRecipe();
	const vram = useVram();
	const parts = { recipe, change, vram };
	return (
		<div className="lm-steps">
			<PageHeader step={3} title={t('모델', 'Model')}>
				{t(
					'학습 방식을 먼저 고르고, 거기에 맞는 베이스 모델이나 모델 구조를 정해요. 모르면 추천을 그대로 두면 돼요.',
					'Pick a training method first, then the base model or model structure for it. If unsure, keep the recommendation.',
				)}
			</PageHeader>
			<RecipeSummary recipe={recipe} />
			<Card title={t('학습 방식', 'Training method')}>
				<MethodCards recipe={recipe} onChange={replace} />
			</Card>
			{recipe.method === 'scratch' ? <ArchCard {...parts} /> : <BaseTable {...parts} />}
			{recipe.method !== 'scratch' && <StageCard recipe={recipe} change={change} replace={replace} />}
			<TechNoteGrid>
				<TechNote title={t('상업 사용 "조건부" 는 뭐예요?', 'What does "conditional" commercial use mean?')}>
					<p>
						{t(
							'모델마다 라이선스가 달라요. Apache-2.0 은 상업적으로 자유롭게 쓸 수 있고, Gemma · Llama 는 자체 약관을 따라야 해요. 학습한 모델을 내보낼 때도 이 라이선스가 그대로 따라가요.',
							'Each model has its own license. Apache-2.0 is free for commercial use; Gemma and Llama follow their own terms. The license follows your trained model when you export it.',
						)}
					</p>
				</TechNote>
				<TechNote title={t('처음부터 학습은 파인튜닝과 뭐가 달라요?', 'How is from-scratch different from fine-tuning?')}>
					<p>
						{t(
							'파인튜닝은 남이 이미 사전학습해 둔 모델을 조금 고치는 거예요. 처음부터 학습(흔히 "from scratch", 프롬 스크래치)은 무작위 값으로 채운 빈 모델에서 시작해 토크나이저와 사전학습(pretraining)까지 직접 해요. 개인 GPU 로는 작은 모델만 되지만, 모델이 말을 배워 가는 과정을 처음부터 볼 수 있어요.',
							'Fine-tuning slightly adjusts a model someone already pretrained. Training from scratch starts from an empty, randomly initialized model, and you do the tokenizer and pretraining yourself. A personal GPU only fits small models, but you see the model learn language from the start.',
						)}
					</p>
				</TechNote>
			</TechNoteGrid>
			<StepNav next={['#/lm/dataset', t('4 데이터셋', '4 Dataset')]} />
		</div>
	);
}
