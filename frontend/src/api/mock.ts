import { tierFromHours } from "../lib/tiers";
import type { ExamplePreset, ExperimentRow, IssueType, ModelInfo, PredictRequest, PredictResponse, Priority } from "./types";

export const MOCK_EXAMPLES: ExamplePreset[] = [
  {
    id: "xs",
    label: "XS · typo fix",
    title: "Fix typo in login page error message",
    description: "The error shown for a wrong password says 'Invalid pasword'. Correct the spelling.",
    issue_type: "Bug",
    priority: "Low",
  },
  {
    id: "s",
    label: "S · small bug",
    title: "Date picker shows wrong default month",
    description:
      "When the form opens in December the date picker defaults to January of the same year instead of the current month. Reproduce by opening the booking form after 1 December. Expected: current month is preselected.",
    issue_type: "Bug",
    priority: "Medium",
  },
  {
    id: "m",
    label: "M · bug with stack trace",
    title: "NullPointerException when saving a project with empty owner",
    description:
      "Saving a project without an owner crashes the request and returns HTTP 500.\n\nException in thread \"http-nio-8080-exec-4\" java.lang.NullPointerException: Cannot invoke \"User.getId()\" because \"owner\" is null\n\tat com.acme.project.ProjectService.save(ProjectService.java:88)\n\tat com.acme.project.ProjectController.create(ProjectController.java:41)\n\tat java.base/jdk.internal.reflect.DirectMethodHandleAccessor.invoke(DirectMethodHandleAccessor.java:103)\n\nSteps: open the project form, leave Owner empty, press Save. The service should validate the owner and return a 400 with a readable message.",
    issue_type: "Bug",
    priority: "High",
  },
  {
    id: "l",
    label: "L · new feature",
    title: "Add CSV export for audit log with date and user filters",
    description:
      "Administrators need to export the audit log as CSV for compliance reviews. The export must respect the current date range and user filters, stream large files without loading everything in memory, and include a header row.\n\nProposed API:\n```\nGET /api/audit/export?from=2026-01-01&to=2026-03-31&user=42\n```\n\nDesign notes are in https://wiki.example.com/audit-export. Add permission checks, unit tests and update the admin documentation.",
    issue_type: "Feature",
    priority: "Medium",
  },
  {
    id: "xl",
    label: "XL · large refactor",
    title: "Migrate the billing module from the legacy ORM to the new data layer",
    description:
      "The billing module still uses the legacy ORM with hand-written SQL in more than forty places. Migrate all entities, repositories and transactions to the new data layer, keep the public service interfaces unchanged, and provide a data migration script for existing invoices. The work touches invoices, payments, refunds, tax rules and reporting jobs, requires a staged rollout behind a feature flag, and needs regression tests for every billing scenario before the legacy code can be removed.",
    issue_type: "Improvement",
    priority: "High",
  },
];

const BASE_HOURS: Record<IssueType, number> = { Bug: 4, Feature: 10, Improvement: 6, Task: 3 };
const PRIORITY_MULTIPLIER: Record<Priority, number> = { Critical: 1.3, High: 1.15, Medium: 1.0, Low: 0.85 };

function round1(x: number): number {
  return Math.round(x * 10) / 10;
}

function clamp(x: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, x));
}

function countWords(text: string): number {
  const trimmed = text.trim();
  return trimmed === "" ? 0 : trimmed.split(/\s+/).length;
}

function warningFor(titleWords: number, words: number): string | null {
  if (titleWords + words < 4) return "Very little text: the estimate is unreliable.";
  if (words === 0) return "No description: the estimate uses the title only.";
  return null;
}

export function mockPredict(req: PredictRequest): PredictResponse {
  const description = req.description;
  const words = countWords(description);
  const titleWords = countWords(req.title);
  const raw = BASE_HOURS[req.issue_type] * PRIORITY_MULTIPLIER[req.priority] * (1 + Math.min(words, 400) / 400);
  const hours = clamp(round1(raw), 0.25, 80);
  return {
    predicted_hours: hours,
    range_low: clamp(round1(hours / 1.6), 0.25, 80),
    range_high: clamp(round1(hours * 1.6), 0.25, 80),
    interval_level: 0.8,
    effort_tier: tierFromHours(hours),
    oov_ratio: 0.05,
    confidence_warning: warningFor(titleWords, words),
    extracted_signals: {
      has_code_block: /```|\{code/.test(description),
      has_stack_trace: /Exception|Traceback|\n\s*at\s/.test(description),
      desc_word_count: words,
      num_links: (description.match(/https?:\/\//g) ?? []).length,
    },
    model_version: "mock",
    inference_ms: 0,
  };
}

type RowInit = Partial<ExperimentRow> & Pick<ExperimentRow, "exp_id" | "model" | "split" | "seed">;

function experimentRow(row: RowInit): ExperimentRow {
  return {
    run_id: `${row.exp_id}-${row.model}-${row.seed}`,
    data_version: "v2",
    mae_h: null,
    mdae_h: null,
    spearman: null,
    tier_f1: null,
    coverage80: null,
    selected: false,
    ...row,
  };
}

const NN_SEEDS = [
  { seed: "13", mae_h: 7.603, mdae_h: 4.068, spearman: 0.307, tier_f1: 0.251, coverage80: 0.803 },
  { seed: "42", mae_h: 7.835, mdae_h: 4.507, spearman: 0.326, tier_f1: 0.227, coverage80: 0.802 },
  { seed: "2026", mae_h: 7.663, mdae_h: 4.74, spearman: 0.327, tier_f1: 0.206, coverage80: 0.802 },
];

const SWEEP_MAE = [6.95, 6.9, 7.1, 7.2];

export const MOCK_MODEL_INFO: ModelInfo = {
  model_version: "20261202-113851-nn_v1-s13",
  model: "nn_v1",
  run_id: "20261202-113851-nn_v1-s13",
  data_version: "v2",
  preprocess_version: "1",
  params: 1477633,
  interval_level: 0.8,
  val_metrics: {
    mae_h: 7.603,
    mdae_h: 4.068,
    rmse_h: 12.886,
    mae_log: 0.833,
    spearman: 0.307,
    tier_f1: 0.251,
    tier_acc: 0.265,
    coverage80: 0.803,
    width80: 31.609,
  },
  experiments: [
    experimentRow({ exp_id: "1", model: "median", split: "val", seed: "42", mae_h: 7.2718 }),
    experimentRow({ exp_id: "1", model: "median", split: "test", seed: "42", mae_h: 6.9971 }),
    experimentRow({ exp_id: "2", model: "tfidf_ridge", split: "val", seed: "42", mae_h: 6.8325, tier_f1: 0.1997 }),
    experimentRow({ exp_id: "2", model: "tfidf_ridge", split: "test", seed: "42", mae_h: 6.5293 }),
    experimentRow({ exp_id: "3", model: "tfidf_lgbm", split: "val", seed: "42", mae_h: 6.8692, tier_f1: 0.2053 }),
    experimentRow({ exp_id: "3", model: "tfidf_lgbm", split: "test", seed: "42", mae_h: 6.4832 }),
    ...NN_SEEDS.map((nn) =>
      experimentRow({ exp_id: "4", model: "nn_v1", split: "val", ...nn }),
    ),
    ...SWEEP_MAE.map((mae_h, index) =>
      experimentRow({ exp_id: "8", model: "nn_v2_cnn", split: "val", seed: String(index), run_id: `sweep-${index}`, mae_h }),
    ),
    ...[0, 1].map((index) =>
      experimentRow({ exp_id: "8", model: "nn_v2_cnn", split: "test", seed: String(index), run_id: `sweep-${index}`, mae_h: 6.4 + index / 10 }),
    ),
    experimentRow({ exp_id: "5", model: "nn_v2_cnn", split: "val", seed: "2026", run_id: "20261202-113851-nn_v1-s13", mae_h: 6.96, selected: true }),
    experimentRow({ exp_id: "5", model: "nn_v2_cnn", split: "test", seed: "2026", run_id: "20261202-113851-nn_v1-s13", mae_h: 6.5, selected: true }),
    experimentRow({ exp_id: "9", model: "nn_v2_cnn", split: "val", seed: "42", data_version: "v1_raw", mae_h: 7.1 }),
    experimentRow({ exp_id: "10", model: "nn_v2_cnn", split: "val", seed: "42", data_version: "v2_without_mariadb", mae_h: 8.2 }),
  ],
};
