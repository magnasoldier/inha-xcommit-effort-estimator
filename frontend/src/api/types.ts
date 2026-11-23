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
