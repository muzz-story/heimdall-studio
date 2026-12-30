import './LmSteps.css';

import { type ReactElement, useState } from 'react';

import { errorText } from '@/shared/api/http';
import { t } from '@/shared/i18n';
import { formatBytes } from '@/shared/lib/format';
import { Alert, Button, Card, DataTable, PageHeader, TechNote } from '@/shared/ui';

import { type CachedBase, deleteBase, fetchStore, type MyModel } from '../api/storeApi';
import { useFetched } from '../hooks/useFetched';
import { adapterName, catalogOf, stageLabel } from '../model/recipe';

const size = (bytes: number | null): string => (bytes === null ? '—' : formatBytes(bytes));

/** 모델 하나의 계보예요: 데이터 레시피 → 학습 데이터 → 베이스 → 이어 쓴 어댑터 → 실험 · 방식 → 시드. */
function Lineage({ model }: { model: MyModel }): ReactElement
{
	const method = (model.method ?? (model.kind === 'sft' ? 'sft' : t('처음부터', 'scratch'))).toUpperCase();
	const steps = [
		model.recipe && t(`레시피 "${model.recipe}"`, `Recipe "${model.recipe}"`),
		model.train ?? model.dataset,
		model.base ?? t('직접 학습한 토크나이저', 'own tokenizer'),
		model.adapter && adapterName(model.adapter),
		`#${model.experiment} ${method}${model.objective && model.objective !== 'sft' ? ` ${stageLabel(model.objective)}` : ''}`,
		t(`시드 ${model.seed}`, `seed ${model.seed}`),
	].filter((step): step is string => Boolean(step));
	return (
		<ol className="lm-recipe__lineage" aria-label={t('계보', 'Lineage')}>
			{steps.flatMap((step, index) => [
				...(index > 0 ? [<li key={`to-${step}`} className="lm-recipe__arrow" aria-hidden="true">→</li>] : []),
				<li key={step} className="mono">{step}</li>,
			])}
		</ol>
	);
}

/** 내가 만든 모델 표예요 (끝난 run 의 final). 줄마다 어디서 왔는지(베이스 · 데이터)가 보여요. */
function MineTable({ models }: { models: MyModel[] }): ReactElement
{
	return (
		<DataTable label={t('내가 만든 모델', 'My models')}>
			<thead>
				<tr>
					<th scope="col">{t('모델', 'Model')}</th>
					<th scope="col">{t('어디서 왔나요', 'Lineage')}</th>
					<th scope="col">{t('크기', 'Size')}</th>
					<th scope="col">{t('라이선스', 'License')}</th>
					<th scope="col">{t('쓰기', 'Use')}</th>
				</tr>
			</thead>
			<tbody>
				{models.map((model) => (
					<tr key={model.final}>
						<td>
							<a href={`#/lm/train/${model.experiment}`}>#{model.experiment}</a> · {model.kind === 'sft' ? `${(model.method ?? 'sft').toUpperCase()} ${t('어댑터', 'adapter')}` : t('처음부터 GPT', 'Scratch GPT')}
							{model.note && <span className="muted"> · {model.note}</span>}
							<br /><span className="mono muted">{model.final}</span>
						</td>
						<td><Lineage model={model} /></td>
						<td className="mono">{size(model.bytes)}</td>
						<td>{model.base ? catalogOf(model.base)?.license ?? t('베이스 모델을 따라요', 'Follows the base') : t('내 모델', 'Yours')}</td>
						<td><a href="#/lm/play">{t('채팅해 보기', 'Chat')}</a></td>
					</tr>
				))}
			</tbody>
		</DataTable>
	);
}

/** 받아 둔 베이스 모델 표예요 (Hugging Face 캐시). 안 쓰는 모델은 지워 디스크를 비워요. */
function BaseTable(
	{ bases, onDeleted }: { bases: CachedBase[]; onDeleted: () => void },
): ReactElement
{
	const [error, setError] = useState('');
	const remove = async (base: CachedBase): Promise<void> =>
	{
		const ask = t(
			`${base.name} (${formatBytes(base.bytes)}) 를 캐시에서 지울까요? 다시 쓰면 Hugging Face 에서 다시 받아요.`,
			`Delete ${base.name} (${formatBytes(base.bytes)}) from the cache? It downloads again when used.`,
		);
		if (!window.confirm(ask))
		{
			return;
		}
		try
		{
			await deleteBase(base.name);
			onDeleted();
		}
		catch (reason)
		{
			setError(errorText(reason));
		}
	};
	return (
		<>
			{error && <Alert>{error}</Alert>}
			<DataTable label={t('받아 둔 베이스 모델', 'Downloaded base models')}>
				<thead>
					<tr>
						<th scope="col">{t('모델', 'Model')}</th>
						<th scope="col">{t('디스크', 'Disk')}</th>
						<th scope="col">{t('마지막 사용', 'Last used')}</th>
						<th scope="col">{t('쓰는 실험', 'Used by')}</th>
						<th scope="col">{t('지우기', 'Delete')}</th>
					</tr>
				</thead>
				<tbody>
					{bases.map((base) => (
						<tr key={base.name}>
							<td className="mono">{base.name}</td>
							<td className="mono">{formatBytes(base.bytes)}</td>
							<td className="mono">{new Date(base.last_used * 1000).toLocaleDateString()}</td>
							<td className="mono">{base.used_by}</td>
							<td><Button size="sm" variant="danger" onClick={() => void remove(base)}>{t('지우기', 'Delete')}</Button></td>
						</tr>
					))}
				</tbody>
			</DataTable>
		</>
	);
}

/** 모델 저장소예요: 내가 만든 모델 · 받아 둔 베이스 모델 · 어디서 왔는지. */
export function LmModelsPage(): ReactElement
{
	const store = useFetched(fetchStore);
	const total = store.data?.bases.reduce((sum, base) => sum + base.bytes, 0) ?? 0;
	return (
		<div className="lm-steps">
			<PageHeader step={t('저장소', 'Store')} title={t('모델 저장소', 'Model store')}>
				{t('학습해서 만든 모델과, 학습 · 채팅에 쓰려고 받아 둔 공개 모델을 모아 봐요.', 'Models you trained, and the public models downloaded for training and chat.')}
			</PageHeader>
			{store.error && <Alert>{store.error}</Alert>}
			<Card title={t('내가 만든 모델', 'My models')}>
				{store.data?.mine.length
					? <MineTable models={store.data.mine} />
					: <p className="muted">{t('아직 끝난 학습이 없어요.', 'No finished runs yet.')}</p>}
			</Card>
			<Card title={t('받아 둔 베이스 모델', 'Downloaded base models')} aside={<span className="mono muted">{formatBytes(total)}</span>}>
				{store.data?.bases.length
					? <BaseTable bases={store.data.bases} onDeleted={store.reload} />
					: <p className="muted">{t('Hugging Face 캐시에 받아 둔 모델이 없어요.', 'Nothing in the Hugging Face cache.')}</p>}
			</Card>
			<TechNote title={t('어댑터는 왜 이렇게 작아요?', 'Why are adapters so small?')}>
				<p>
					{t(
						'LoRA 는 베이스 모델은 그대로 두고 옆에 다는 작은 행렬만 저장해요. 그래서 쓸 때는 베이스 모델이 꼭 있어야 하고, 베이스를 지우면 다시 받아요. 8단계 내보내기에서 하나로 합칠 수 있어요.',
						'LoRA keeps the base model untouched and saves only small side matrices, so the base is needed to use it (it downloads again if deleted). Step 8 export can merge them into one.',
					)}
				</p>
			</TechNote>
		</div>
	);
}
