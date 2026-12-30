import { type ReactElement, useState } from 'react';

import { t } from '@/shared/i18n';
import { Alert, Button } from '@/shared/ui';

import { MAX_IMAGE_BYTES } from '../model/chat';

interface ImagePickProps
{
	label: string;
	/** 고른 이미지 (data URL) 를 받아요. */
	onPick: (image: string) => void;
	onError: (message: string) => void;
}

/** 이미지 학습(VLM) 모델에 물어볼 이미지 고르기예요. 고른 이미지는 다음 질문에 붙어요. */
export function ImagePick({ label, onPick, onError }: ImagePickProps): ReactElement
{
	const pick = (files: FileList | null): void =>
	{
		const file = files?.[0];
		if (!file)
		{
			return;
		}
		if (file.size > MAX_IMAGE_BYTES)
		{
			onError(t('이미지는 10MB 까지예요', 'Images can be up to 10 MB'));
			return;
		}
		const reader = new FileReader();
		reader.onload = () => onPick(String(reader.result));
		reader.readAsDataURL(file);
	};
	return (
		<label className="lm-chat__note">
			<span>{label} </span>
			<input type="file" accept="image/*" onChange={(event) => pick(event.target.files)} />
		</label>
	);
}

interface QuestionImageProps
{
	/** 고른 이미지 (data URL). */
	image: string | null;
	onPick: (image: string | null) => void;
}

/** 여러 모델에 같이 보낼 질문의 이미지예요: 고르기 · 작게 보기 · 빼기. */
export function QuestionImage({ image, onPick }: QuestionImageProps): ReactElement
{
	const [error, setError] = useState('');
	const pick = (next: string): void =>
	{
		setError('');
		onPick(next);
	};
	return (
		<div className="lm-chat__question-image">
			<ImagePick
				label={t('질문에 이미지 붙이기 (모든 모델에 같이 보내요)', 'Attach an image to the question (sent to every model)')}
				onPick={pick}
				onError={setError}
			/>
			{image && (
				<div className="lm-chat__actions">
					<img className="lm-chat__image" src={image} alt={t('붙인 이미지', 'Attached image')} />
					<Button size="sm" onClick={() => onPick(null)}>{t('이미지 빼기', 'Remove image')}</Button>
				</div>
			)}
			{error && <Alert>{error}</Alert>}
		</div>
	);
}
