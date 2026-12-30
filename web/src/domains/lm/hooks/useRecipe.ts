import { useCallback, useEffect, useState } from 'react';

import { DEFAULT_RECIPE, type Recipe } from '../model/recipe';

const KEY = 'heimdall_lm_recipe';

/** 브라우저에 기억해 둔 초안이에요. 칸이 늘어난 옛 초안은 기본값으로 채워요. */
function stored(): Recipe
{
	try
	{
		const saved = JSON.parse(localStorage.getItem(KEY) ?? 'null') as Partial<Recipe> | null;
		return { ...DEFAULT_RECIPE, ...saved };
	}
	catch
	{
		return DEFAULT_RECIPE;
	}
}

/** 초안을 브라우저에 바로 써요 (화면을 옮기기 직전에 쓸 때). */
export function saveRecipe(recipe: Recipe): void
{
	localStorage.setItem(KEY, JSON.stringify(recipe));
}

/** 3 · 4 · 5단계와 빠른 시작이 같이 고치는 학습 초안이에요. 브라우저에 기억해서 화면을 옮겨도 남아요. */
export function useRecipe(): {
	recipe: Recipe;
	change: (values: Partial<Recipe>) => void;
	replace: (recipe: Recipe) => void;
}
{
	const [recipe, setRecipe] = useState(stored);
	useEffect(() => saveRecipe(recipe), [recipe]);
	const change = useCallback(
		(values: Partial<Recipe>) => setRecipe((now) => ({ ...now, ...values })),
		[],
	);
	return { recipe, change, replace: setRecipe };
}
