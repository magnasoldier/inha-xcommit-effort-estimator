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
  isDataAblation: boolean;
}

export interface AblationSummary {
  heldOutSource: string;
  n: number;
  maeMean: number | null;
}

const SOURCE_ABLATION_PREFIX = "v2_without_";
const DATA_ABLATION_VERSIONS = new Set(["v1_raw"]);

const SPLIT_ORDER: Record<ExperimentSplit, number> = { val: 0, test: 1 };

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
    isDataAblation: DATA_ABLATION_VERSIONS.has(first.data_version),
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

function isSourceAblation(row: ExperimentRow): boolean {
  return row.data_version.startsWith(SOURCE_ABLATION_PREFIX);
}

function keepTestedRunsOnly(rows: ExperimentRow[]): ExperimentRow[] {
  const testedRunsByExp = new Map<string, Set<string>>();
  for (const row of rows) {
    if (row.split !== "test") continue;
    const runs = testedRunsByExp.get(row.exp_id);
    if (runs) runs.add(row.run_id);
    else testedRunsByExp.set(row.exp_id, new Set([row.run_id]));
  }
  const matchesTestedRun = (row: ExperimentRow): boolean =>
    row.split === "val" && (testedRunsByExp.get(row.exp_id)?.has(row.run_id) ?? false);
  const expsWithMatches = new Set(rows.filter(matchesTestedRun).map((row) => row.exp_id));
  return rows.filter(
    (row) => row.split !== "val" || !expsWithMatches.has(row.exp_id) || matchesTestedRun(row),
  );
}

function groupRows(rows: ExperimentRow[], keyOf: (row: ExperimentRow) => string): ExperimentRow[][] {
  const groups = new Map<string, ExperimentRow[]>();
  for (const row of rows) {
    const key = keyOf(row);
    const group = groups.get(key);
    if (group) group.push(row);
    else groups.set(key, [row]);
  }
  return [...groups.values()];
}

export function summarizeExperiments(rows: ExperimentRow[]): ExperimentSummary[] {
  const modelRows = keepTestedRunsOnly(rows.filter((row) => !isSourceAblation(row)));
  return groupRows(modelRows, groupKey).map(summarizeGroup).sort(compareSummaries);
}

export function summarizeAblations(rows: ExperimentRow[]): AblationSummary[] {
  const ablationRows = rows.filter((row) => isSourceAblation(row) && row.split === "val");
  return groupRows(ablationRows, (row) => row.data_version)
    .map((group) => ({
      heldOutSource: group[0].data_version.slice(SOURCE_ABLATION_PREFIX.length),
      n: new Set(group.map((row) => row.run_id)).size,
      maeMean: mean(present(group.map((row) => row.mae_h))),
    }))
    .sort((a, b) => a.heldOutSource.localeCompare(b.heldOutSource));
}

export function validationSummaries(summaries: ExperimentSummary[]): ExperimentSummary[] {
  return summaries.filter((summary) => summary.split === "val" && summary.maeMean !== null && !summary.isDataAblation);
}

export function isSelectedModel(runId: string | null, rows: ExperimentRow[]): boolean {
  return runId !== null && rows.some((row) => row.selected && row.run_id === runId);
}
