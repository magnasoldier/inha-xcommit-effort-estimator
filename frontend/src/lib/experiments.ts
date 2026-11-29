import type { ExperimentRow, ExperimentSplit } from "../api/types";

export interface ExperimentSummary {
  expId: string;
  model: string;
  dataVersion: string;
  split: ExperimentSplit;
  n: number;
  maeMean: number | null;
  maeStd: number | null;
  tierF1Mean: number | null;
  coverage80Mean: number | null;
  selected: boolean;
}

const SPLIT_ORDER: Record<ExperimentSplit, number> = { val: 0, test: 1, gold: 2 };

function present(values: Array<number | null>): number[] {
  return values.filter((value): value is number => value !== null);
}

export function mean(values: number[]): number | null {
  if (values.length === 0) return null;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

export function populationStd(values: number[]): number | null {
  const center = mean(values);
  if (center === null) return null;
  const variance = values.reduce((sum, value) => sum + (value - center) ** 2, 0) / values.length;
  return Math.sqrt(variance);
}

function groupKey(row: ExperimentRow): string {
  return JSON.stringify([row.exp_id, row.model, row.data_version, row.split]);
}

function summarizeGroup(rows: ExperimentRow[]): ExperimentSummary {
  const first = rows[0];
  const maes = present(rows.map((row) => row.mae_h));
  return {
    expId: first.exp_id,
    model: first.model,
    dataVersion: first.data_version,
    split: first.split,
    n: rows.length,
    maeMean: mean(maes),
    maeStd: populationStd(maes),
    tierF1Mean: mean(present(rows.map((row) => row.tier_f1))),
    coverage80Mean: mean(present(rows.map((row) => row.coverage80))),
    selected: rows.some((row) => row.selected),
  };
}

function compareExpId(a: string, b: string): number {
  const numericA = Number(a);
  const numericB = Number(b);
  if (Number.isFinite(numericA) && Number.isFinite(numericB) && numericA !== numericB) {
    return numericA - numericB;
  }
  return a.localeCompare(b, undefined, { numeric: true });
}

export function compareSummaries(a: ExperimentSummary, b: ExperimentSummary): number {
  return (
    compareExpId(a.expId, b.expId) ||
    SPLIT_ORDER[a.split] - SPLIT_ORDER[b.split] ||
    a.model.localeCompare(b.model) ||
    a.dataVersion.localeCompare(b.dataVersion)
  );
}

export function summarizeExperiments(rows: ExperimentRow[]): ExperimentSummary[] {
  const groups = new Map<string, ExperimentRow[]>();
  for (const row of rows) {
    const key = groupKey(row);
    const group = groups.get(key);
    if (group) group.push(row);
    else groups.set(key, [row]);
  }
  return [...groups.values()].map(summarizeGroup).sort(compareSummaries);
}

export function validationSummaries(summaries: ExperimentSummary[]): ExperimentSummary[] {
  return summaries.filter((summary) => summary.split === "val" && summary.maeMean !== null);
}
