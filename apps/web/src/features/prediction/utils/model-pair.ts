import type { AvailableModel } from "../types";

/**
 * Display up to four distinct models with the selected experiment always included.
 * Prefer the same Gold generation, then fill with other registered experiments.
 * Registry order is preserved for stable result tabs and comparisons.
 */
export function getResultModelPair(
  models: AvailableModel[],
  selectedModelId: string | null,
): AvailableModel[] {
  const current = models.find((model) => model.id === selectedModelId);
  if (!current) return [];

  const version = current.id.match(/(?:^|_)(v\d+)(?=_|$)/)?.[1];
  const sameVersion = (model: AvailableModel) =>
    !version || new RegExp(`(?:^|_)${version}(?:_|$)`).test(model.id);

  const selected = new Set<string>([current.id]);
  for (const model of models) {
    if (selected.size >= 4) break;
    if (sameVersion(model)) selected.add(model.id);
  }
  for (const model of models) {
    if (selected.size >= 4) break;
    selected.add(model.id);
  }
  return models.filter((model) => selected.has(model.id));
}
