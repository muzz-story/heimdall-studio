import './LmSteps.css';

import type { ReactElement } from 'react';

import { useEnv } from '@/domains/environment';
import { t } from '@/shared/i18n';
import { formatBytes } from '@/shared/lib/format';
import { Alert, Badge, Card, DataTable, PageHeader, TechNote, TechNoteGrid, type Tone } from '@/shared/ui';

import { fetchLmEnv } from '../api/lmApi';
import { useFetched } from '../hooks/useFetched';
import { BASIS, fitTable, type LmEnv, SIZES } from '../model/env';
import { FIT_LABEL, type Fit } from '../model/recipe';
import { StepNav } from './RecipeParts';

const FIT_TONE: Readonly<Record<Fit, Tone>> = { ok: 'success', tight: 'warning', no: 'neutral' };

type Env = NonNullable<ReturnType<typeof useEnv>['env']>;

/** 통과 · 선택 · 확인 필요 배지예요. optional 이면 없어도 선택이에요. */
function Mark({ ok, optional = false }: { ok: boolean; optional?: boolean }): ReactElement
{
	if (ok)
	{
		return <Badge tone="success">{t('통과', 'OK')}</Badge>;
	}
	return optional
		? <Badge tone="neutral">{t('선택', 'Optional')}</Badge>
		: <Badge tone="warning">{t('확인 필요', 'Check')}</Badge>;
}

interface Item
{
	label: string;
	ok: boolean;
	optional?: boolean;
	value: string;
	note: string;
}

function gpuItem(env: Env): Item
{
	const gpu = env.gpus[0];
	if (!gpu)
	{
		return { label: 'GPU', ok: false, value: t('찾지 못했어요', 'Not found'), note: t('nvidia-smi 를 확인해요', 'Check nvidia-smi') };
	}
	const driver = gpu.driver ?? '-';
	return {
		label: 'GPU',
		ok: true,
		value: gpu.name,
		note: t(`VRAM ${gpu.vram_gb}GB · 빈 ${gpu.free_gb}GB · 드라이버 ${driver}`, `VRAM ${gpu.vram_gb}GB · ${gpu.free_gb}GB free · driver ${driver}`),
	};
}

function cudaItem(lm: LmEnv): Item
{
	const torch = lm.packages.torch;
	const quant = lm.packages.bitsandbytes;
	return {
		label: 'CUDA · PyTorch',
		ok: Boolean(torch && lm.cuda),
		value: `${lm.cuda ?? 'CPU'} · ${torch?.split('+')[0] ?? '-'}`,
		note: quant
			? t(`bitsandbytes ${quant} · 4bit(QLoRA) 가능`, `bitsandbytes ${quant} · 4-bit (QLoRA) ready`)
			: t('bitsandbytes 가 없어 QLoRA 를 못 해요', 'No bitsandbytes, so no QLoRA'),
	};
}

/** 위 네 칸: GPU · CUDA · PyTorch · WSL2 · 저장 공간이에요. */
function summary(env: Env, lm: LmEnv): Item[]
{
	return [
		gpuItem(env),
		cudaItem(lm),
		{
			label: 'WSL2',
			ok: env.wsl,
			optional: true,
			value: env.wsl ? t('WSL2 에서 돌아요', 'Running in WSL2') : 'Linux',
			note: t(`Python ${env.python} · 선형 어텐션(Triton) 같은 실험에 맞아요`, `Python ${env.python} · suits experiments like linear attention (Triton)`),
		},
		{
			label: t('저장 공간', 'Storage'),
			ok: lm.cache.free_gb >= 20,
			value: t(`${lm.cache.free_gb}GB 남음`, `${lm.cache.free_gb}GB free`),
			note: t(
				`모델 캐시 ${lm.cache.path} · 받은 모델 ${lm.cache.models}개 (${formatBytes(lm.cache.bytes)})`,
				`Model cache ${lm.cache.path} · ${lm.cache.models} models (${formatBytes(lm.cache.bytes)})`,
			),
		},
	];
}

function Summary({ items }: { items: Item[] }): ReactElement
{
	return (
		<div className="lm-env__summary">
			{items.map((item) => (
				<Card
					key={item.label}
					title={item.label}
					aside={<Mark ok={item.ok} optional={item.optional} />}
				>
					<p className="lm-env__value">{item.value}</p>
					<p className="muted">{item.note}</p>
				</Card>
			))}
		</div>
	);
}

export function FitCell({ fit }: { fit: Fit | null | undefined }): ReactElement
{
	return fit ? <Badge tone={FIT_TONE[fit]}>{FIT_LABEL[fit]}</Badge> : <span>—</span>;
}

/** 학습 방식 × 모델 크기마다 이 GPU 에서 되는지예요 (6단계 예상 VRAM 과 같은 계산). */
function FitTable({ vram }: { vram: number | undefined }): ReactElement
{
	return (
		<Card title={t('이 PC 에 맞는 학습 방법', 'Training methods for this PC')}>
			<p className="muted">
				{t(
					`VRAM ${vram ?? '?'}GB 기준, 기본 레시피(컨텍스트 ${BASIS.context.toLocaleString()} · 배치 ${BASIS.batch_size})일 때예요. 모자라면 클라우드로 보내요.`,
					`For ${vram ?? '?'}GB VRAM with the default recipe (context ${BASIS.context.toLocaleString()} · batch ${BASIS.batch_size}). If it does not fit, send it to the cloud.`,
				)}
			</p>
			<DataTable label={t('학습 방법 판정', 'Training method verdicts')}>
				<thead>
					<tr>
						<th>{t('학습 방식', 'Method')}</th>
						{SIZES.map((size) => <th key={size}>~{size}B</th>)}
					</tr>
				</thead>
				<tbody>
					{fitTable(vram).map((row) => (
						<tr key={row.method}>
							<td><b>{row.name}</b></td>
							{row.params
								? (
									<td colSpan={SIZES.length}>
										<span className="mono">~{Math.round(row.params / 1e6)}M </span>
										<FitCell fit={row.fits[0]} />
									</td>
								)
								: row.fits.map((fit, index) => (
									<td key={SIZES[index]}><FitCell fit={fit} /></td>
								))}
						</tr>
					))}
				</tbody>
			</DataTable>
		</Card>
	);
}

/** 준비 체크리스트예요. 없는 것은 어디서 채우는지 같이 적어요. */
function checks(lm: LmEnv): Item[]
{
	const packages = Object.entries(lm.packages);
	const missing = packages.filter(([, version]) => !version).map(([name]) => name);
	const { queue } = lm;
	return [
		{
			label: t('LM 패키지', 'LM packages'),
			ok: missing.length === 0,
			value: '',
			note: missing.length
				? t(`없어요: ${missing.join(' · ')} (WSL 에서 make setup)`, `Missing: ${missing.join(' · ')} (make setup in WSL)`)
				: packages.map(([name, version]) => `${name} ${version}`).join(' · '),
		},
		{
			label: t('공용 작업 큐', 'Shared job queue'),
			ok: queue.ok,
			value: '',
			note: queue.ok
				? t(`STT 와 같은 큐 · 지금 실행 ${queue.running} · 대기 ${queue.queued}`, `Same queue as STT · ${queue.running} running · ${queue.queued} waiting`)
				: t('DB 에 닿지 않아요 (HEIMDALL_DB)', 'Cannot reach the database (HEIMDALL_DB)'),
		},
		{
			label: t('도우미 연결', 'Assistant'),
			ok: lm.assistant,
			optional: true,
			value: '',
			note: t('설정에서 고른 API 로 논문 카드 초안 · 도우미가 돌아요 (학습 데이터는 안 만들어요)', 'Paper card drafts and the assistant use the API picked in Settings (never training data)'),
		},
		{
			label: t('Hugging Face 토큰', 'Hugging Face token'),
			ok: lm.hf_token,
			optional: true,
			value: '',
			note: t('Llama · Gemma 같은 승인 모델을 받을 때만 필요해요 (설정)', 'Only for gated models like Llama · Gemma (Settings)'),
		},
		{
			label: 'llama.cpp',
			ok: lm.llama_cpp,
			optional: true,
			value: '',
			note: t('GGUF 내보내기 · CPU 로 API 띄우기에 써요 (8단계에 빌드 명령)', 'For GGUF export and CPU serving (build command in step 8)'),
		},
		{
			label: 'vLLM',
			ok: lm.vllm,
			optional: true,
			value: '',
			note: t('GPU 로 API 띄우기 · GRPO 답 빨리 쓰기에 써요 (8단계에 설치 명령)', 'For GPU serving and faster GRPO answers (install command in step 8)'),
		},
	];
}

function Checklist({ lm }: { lm: LmEnv }): ReactElement
{
	return (
		<Card title={t('준비 체크리스트', 'Readiness checklist')}>
			<ol className="lm-env__checks">
				{checks(lm).map((item) => (
					<li key={item.label}>
						<Mark ok={item.ok} optional={item.optional} />
						<span><b>{item.label}</b> <span className="muted">· {item.note}</span></span>
					</li>
				))}
			</ol>
		</Card>
	);
}

/** LM Studio 1단계 환경 점검: 이 PC 로 어떤 학습까지 할 수 있는지예요. GPU · 저장 공간은 STT 와 같이 써요. */
export function LmEnvPage(): ReactElement
{
	const { env } = useEnv();
	const lm = useFetched(fetchLmEnv);
	return (
		<div className="lm-steps">
			<PageHeader step={1} title={t('환경 점검', 'Environment')}>
				{t(
					'이 PC 로 어떤 학습까지 할 수 있는지 먼저 확인해요. GPU · 저장 공간은 STT Studio 와 같이 쓰는 항목이에요.',
					'First check how far this PC can train. GPU and storage are shared with STT Studio.',
				)}
			</PageHeader>
			{lm.error && <Alert>{lm.error}</Alert>}
			{env && lm.data
				? (
					<>
						<Summary items={summary(env, lm.data)} />
						<FitTable vram={env.gpus[0]?.vram_gb} />
						<Checklist lm={lm.data} />
					</>
				)
				: !lm.error && <p className="muted">{t('환경을 읽는 중…', 'Reading the environment…')}</p>}
			<TechNoteGrid>
				<TechNote title={t('같은 GPU 를 STT 와 같이 써도 돼요?', 'Can STT and LM share the GPU?')}>
					{t(
						'두 스튜디오의 학습은 같은 작업 큐에 줄을 서서 한 번에 하나씩 돌아요. STT 학습이 도는 동안 LM 학습을 시작하면 대기로 들어가고, 앞의 작업이 끝나면 이어서 시작해요.',
						'Both studios queue in the same job queue and run one at a time. Start LM training while STT trains and it waits, then starts when the earlier job ends.',
					)}
				</TechNote>
				<TechNote title={t('7B 는 정말 안 돼요?', 'Is 7B really out?')}>
					{t(
						'4bit 로 줄여도 7B 는 학습 중 메모리가 8GB 를 넘어요. 7B 가 필요하면 6단계에서 클라우드 학습 패키지로 보내요.',
						'Even in 4-bit, 7B needs more than 8GB while training. For 7B, send a cloud package from step 6.',
					)}
				</TechNote>
			</TechNoteGrid>
			<StepNav prev={['#/', t('스튜디오 선택', 'Studios')]} next={['#/lm/recipe', t('2 데이터 레시피', '2 Data recipe')]} />
		</div>
	);
}
