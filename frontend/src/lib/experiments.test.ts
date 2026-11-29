import { describe, expect, it } from "vitest";
import { MOCK_MODEL_INFO } from "../api/mock";
import type { ExperimentRow } from "../api/types";
import { mean, populationStd, summarizeExperiments, validationSummaries } from "./experiments";

function row(overrides: Partial<ExperimentRow>): ExperimentRow {
  return {
    exp_id: "1",
    run_id: "r",
    model: "m",
    data_version: "v2",
    split: "val",
    seed: "42",
    mae_h: null,
    mdae_h: null,
    spearman: null,
    tier_f1: null,
    coverage80: null,
    selected: false,
    ...overrides,
  };
}

describe("mean and populationStd", () => {
  it("computes mean and population standard deviation", () => {
    expect(mean([2, 4, 6])).toBe(4);
    expect(populationStd([2, 4, 6])).toBeCloseTo(Math.sqrt(8 / 3), 10);
  });

  it("returns null for empty input and zero std for one value", () => {
    expect(mean([])).toBeNull();
    expect(populationStd([])).toBeNull();
    expect(populationStd([5])).toBe(0);
  });
});

describe("summarizeExperiments", () => {
  it("groups seeds of one experiment and averages them", () => {
    const rows = [
      row({ exp_id: "4", model: "nn_v1", seed: "13", mae_h: 7.0, tier_f1: 0.2, coverage80: 0.8 }),
      row({ exp_id: "4", model: "nn_v1", seed: "42", mae_h: 9.0, tier_f1: 0.4, coverage80: 0.9 }),
    ];
    const [summary] = summarizeExperiments(rows);
    expect(summary.n).toBe(2);
    expect(summary.maeMean).toBe(8);
    expect(summary.maeStd).toBe(1);
    expect(summary.tierF1Mean).toBeCloseTo(0.3, 10);
    expect(summary.coverage80Mean).toBeCloseTo(0.85, 10);
  });

  it("keeps null when every value is null and ignores nulls otherwise", () => {
    const allNull = summarizeExperiments([row({}), row({ seed: "13" })])[0];
    expect(allNull.maeMean).toBeNull();
    expect(allNull.maeStd).toBeNull();
    expect(allNull.tierF1Mean).toBeNull();
    expect(allNull.coverage80Mean).toBeNull();
    const partial = summarizeExperiments([row({ mae_h: 6 }), row({ seed: "13", mae_h: null })])[0];
    expect(partial.n).toBe(2);
    expect(partial.maeMean).toBe(6);
  });

  it("separates groups by model, data version and split and flags selection", () => {
    const rows = [
      row({ model: "a", split: "val", selected: true }),
      row({ model: "a", split: "test" }),
      row({ model: "b", split: "val" }),
      row({ model: "a", split: "val", data_version: "v1" }),
    ];
    const summaries = summarizeExperiments(rows);
    expect(summaries).toHaveLength(4);
    expect(summaries.filter((summary) => summary.selected)).toHaveLength(1);
  });

  it("sorts experiments numerically and val before test", () => {
    const rows = [
      row({ exp_id: "10", model: "x" }),
      row({ exp_id: "2", model: "x", split: "test" }),
      row({ exp_id: "2", model: "x", split: "val" }),
      row({ exp_id: "1", model: "x" }),
    ];
    const order = summarizeExperiments(rows).map((summary) => `${summary.expId}-${summary.split}`);
    expect(order).toEqual(["1-val", "2-val", "2-test", "10-val"]);
  });

  it("summarizes the mock experiments", () => {
    const summaries = summarizeExperiments(MOCK_MODEL_INFO.experiments);
    const nn = summaries.find((summary) => summary.model === "nn_v1");
    expect(nn?.n).toBe(3);
    expect(nn?.maeMean).toBeCloseTo(7.7003, 3);
    expect(validationSummaries(summaries).map((summary) => summary.expId)).toEqual(["1", "2", "3", "4"]);
  });
});
