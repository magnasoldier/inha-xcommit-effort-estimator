import { describe, expect, it } from "vitest";
import { MOCK_EXAMPLES, MOCK_MODEL_INFO, mockPredict } from "./mock";
import type { ExamplePreset, ModelInfo } from "./types";

function preset(id: string): ExamplePreset {
  const found = MOCK_EXAMPLES.find((example) => example.id === id);
  if (!found) throw new Error(`missing preset ${id}`);
  return found;
}

describe("MOCK_EXAMPLES", () => {
  it("has five presets with unique ids", () => {
    expect(MOCK_EXAMPLES).toHaveLength(5);
    expect(new Set(MOCK_EXAMPLES.map((example) => example.id)).size).toBe(5);
  });
});

describe("mockPredict", () => {
  it("estimates a bug with a title only", () => {
    const result = mockPredict({
      title: "Fix login page redirect loop",
      description: "",
      issue_type: "Bug",
      priority: "Medium",
    });
    expect(result.predicted_hours).toBe(4);
    expect(result.effort_tier).toBe("M");
    expect(result.range_low).toBe(2.5);
    expect(result.range_high).toBe(6.4);
    expect(result.confidence_warning).toBe("No description: the estimate uses the title only.");
  });

  it("warns when there is almost no text", () => {
    const result = mockPredict({ title: "ab", description: "", issue_type: "Bug", priority: "Medium" });
    expect(result.confidence_warning).toBe("Very little text: the estimate is unreliable.");
  });

  it("detects a stack trace in the M preset", () => {
    const { title, description, issue_type, priority } = preset("m");
    const result = mockPredict({ title, description, issue_type, priority });
    expect(result.extracted_signals.has_stack_trace).toBe(true);
  });

  it("detects a code block and a link in the L preset", () => {
    const { title, description, issue_type, priority } = preset("l");
    const result = mockPredict({ title, description, issue_type, priority });
    expect(result.extracted_signals.has_code_block).toBe(true);
    expect(result.extracted_signals.num_links).toBeGreaterThanOrEqual(1);
  });

  it("keeps the point estimate inside the range for every preset", () => {
    for (const { title, description, issue_type, priority } of MOCK_EXAMPLES) {
      const result = mockPredict({ title, description, issue_type, priority });
      expect(result.range_low).toBeLessThanOrEqual(result.predicted_hours);
      expect(result.predicted_hours).toBeLessThanOrEqual(result.range_high);
    }
  });
});

describe("MOCK_MODEL_INFO", () => {
  it("matches the model info shape with experiments", () => {
    const info: ModelInfo = MOCK_MODEL_INFO;
    expect(info.experiments.length).toBeGreaterThan(0);
    expect(info.interval_level).toBe(0.8);
    expect(info.experiments.some((row) => row.selected)).toBe(true);
    expect(JSON.stringify(info).toLowerCase()).not.toContain("gold");
    expect(info.val_metrics.mae_h).toBe(7.603);
  });
});
