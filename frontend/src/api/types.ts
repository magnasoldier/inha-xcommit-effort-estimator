export type IssueType = "Bug" | "Feature" | "Improvement" | "Task";
export type Priority = "Critical" | "High" | "Medium" | "Low";
export type EffortTier = "XS" | "S" | "M" | "L" | "XL";

export const ISSUE_TYPES: IssueType[] = ["Bug", "Feature", "Improvement", "Task"];
export const PRIORITIES: Priority[] = ["Critical", "High", "Medium", "Low"];

export interface PredictRequest {
  title: string;
  description: string;
  issue_type: IssueType;
  priority: Priority;
}

export interface ExtractedSignals {
  has_code_block: boolean;
  has_stack_trace: boolean;
  desc_word_count: number;
  num_links: number;
}

export interface PredictResponse {
  predicted_hours: number;
  range_low: number;
  range_high: number;
  interval_level: number;
  effort_tier: EffortTier;
  oov_ratio: number;
  confidence_warning: string | null;
  extracted_signals: ExtractedSignals;
  model_version: string;
  inference_ms: number;
}

export interface ExamplePreset {
  id: string;
  label: string;
  title: string;
  description: string;
  issue_type: IssueType;
  priority: Priority;
}

export interface ExamplesResponse {
  examples: ExamplePreset[];
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_version: string;
}

export interface ValMetrics {
  mae_h: number | null;
  mdae_h: number | null;
  rmse_h: number | null;
  mae_log: number | null;
  spearman: number | null;
  tier_f1: number | null;
  tier_acc: number | null;
  coverage80: number | null;
  width80: number | null;
}

export type ExperimentSplit = "val" | "test" | "gold";

export interface ExperimentRow {
  exp_id: string;
  run_id: string;
  model: string;
  data_version: string;
  split: ExperimentSplit;
  seed: string;
  mae_h: number | null;
  mdae_h: number | null;
  spearman: number | null;
  tier_f1: number | null;
  coverage80: number | null;
  selected: boolean;
}

export interface ModelInfo {
  model_version: string;
  model: string;
  run_id: string | null;
  data_version: string | null;
  preprocess_version: string | null;
  params: number | null;
  interval_level: number;
  val_metrics: ValMetrics;
  experiments: ExperimentRow[];
}
