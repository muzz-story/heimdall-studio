import './LmHomePage.css';

import type { ReactElement } from 'react';

import { t } from '@/shared/i18n';
import { Alert, Card, PageHeader } from '@/shared/ui';

/** 다음에 만들 것이에요 (마일스톤 · 내용). */
const NEXT: [string, string][] = [
	['+', t(
		'정해 주셔야 하는 것: 바깥 공개 · 허깅페이스 올리기 · 클라우드 연결 (이미지 여러 장 · 전문가 역할 이름 · 선호 쌍 레시피 · 말뭉치 레시피 · 어휘 크기 비교 · MLA · Gated DeltaNet · 원소별 Gated Attention · 논문 카드 추가 · PDF · DOCX 레시피 · 토크나이저 보기 · packing 마스크 · GRPO 문제 받기 · VLM 학습 · 병합 · GGUF · 이미지 대화 · 블라인드 투표 · DPO · SimPO · ORPO · GRPO · 체크포인트 · 처음부터 학습한 GPT 내보내기 · CPU · GPU API(어댑터 포함) · 클라우드 패키지 · 공개 모델 비교는 열렸어요)',
		'Your call: public exposure, Hugging Face upload, cloud provider (multiple images, expert role names, preference pair recipe, corpus recipe, vocab-size comparison, MLA, Gated DeltaNet, element-wise Gated Attention, paper cards, PDF and DOCX recipes, tokenizer view, packing mask, GRPO problems from Hugging Face, VLM training, merged and GGUF export, image chats, blind votes, DPO, SimPO, ORPO, GRPO, checkpoint and from-scratch GPT export, CPU and GPU APIs (adapters too) the cloud package and open model comparison are open)',
	)],
];

/** LM Studio 첫 화면이에요. 단계 화면이 생기기 전까지 무엇을 만드는 중인지 보여줘요. */
export function LmHomePage(): ReactElement
{
	return (
		<div className="lm-home">
			<PageHeader step="LM Studio" title={t('언어 모델 스튜디오', 'Language model studio')}>
				{t(
					'언어 모델을 파인튜닝하거나 처음부터 학습해서 차이를 직접 봐요.',
					'Fine-tune a language model or train one from scratch, and see the difference yourself.',
				)}
			</PageHeader>
			<Alert tone="info">
				<a href="#/lm/quick">{t('빠른 시작 →', 'Quick start →')}</a>{' '}
				{t(
					'처음이면 빠른 시작에서 바로 학습해 봐요. 지금은 2 ~ 8단계 · 빠른 시작 · 채팅해 보기 · 기법 라이브러리 · 학습 기록 · 모델 저장소 · 작업 큐가 열려 있어요.',
					'New here? Try Quick start. Steps 2 to 8, Quick start, Playground, Technique library, Run history, Model store and the job queue are open.',
				)}
			</Alert>
			<div className="lm-home__grid">
				<Card title={t('다음에 만들 것', 'Coming next')}>
					<ol className="lm-home__list">
						{NEXT.map(([step, what]) => (
							<li key={step}><b className="mono">{step}</b> {what}</li>
						))}
					</ol>
				</Card>
				<Card title={t('STT Studio 와 같이 써요', 'Shared with STT Studio')}>
					<p className="muted">
						{t(
							'계정 · GPU · 작업 큐 · 설정을 같이 써요. GPU 가 하나라 STT 와 LM 학습은 같은 줄에 서서 한 번에 하나씩 돌아요.',
							'Accounts, GPU, job queue and settings are shared. With one GPU, STT and LM training wait in the same queue and run one at a time.',
						)}
					</p>
				</Card>
			</div>
		</div>
	);
}
