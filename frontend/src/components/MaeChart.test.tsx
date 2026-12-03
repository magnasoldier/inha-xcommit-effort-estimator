import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ExperimentSummary } from "../lib/experiments";
import MaeChart from "./MaeChart";

function summary(expId: string, maeMean: number, selected: boolean): ExperimentSummary {
  return {
    expId,
    model: "nn_v2_cnn",
    dataVersion: "v2",
    split: "val",
    n: 3,
    maeMean,
    maeStd: 0.01,
    tierF1Mean: null,
    coverage80Mean: null,
    selected,
    isDataAblation: false,
  };
}

function rowsOf(html: string): string[] {
  return html.split("<li ").slice(1);
}

function trackClass(row: string): string {
  return /role="img"[^>]*class="([^"]*)"/.exec(row)?.[1] ?? "";
}

function fillWidth(row: string): number {
  return parseFloat(/style="width:([\d.]+)%"/.exec(row)?.[1] ?? "NaN");
}

function widthClasses(row: string): string[] {
  return (row.match(/class="[^"]*\bw-[^"]*"/g) ?? []).map((value) =>
    value
      .split(/\s+/)
      .filter((name) => name.startsWith("w-") || name.startsWith("sm:w-"))
      .join(" "),
  );
}

describe("MaeChart", () => {
  it("draws selected and normal bars with identical track styling and proportional widths", () => {
    const html = renderToStaticMarkup(
      <MaeChart summaries={[summary("5", 6.96, true), summary("6", 6.95, false), summary("4", 7.7, false)]} />,
    );
    const [selected, normal, widest] = rowsOf(html);
    expect(trackClass(selected)).toBe(trackClass(normal));
    expect(widthClasses(selected)).toEqual(widthClasses(normal));
    expect(selected.match(/shrink-0/g)).toHaveLength(normal.match(/shrink-0/g)?.length ?? -1);
    expect(fillWidth(selected)).toBeCloseTo((6.96 / 7.7) * 100, 5);
    expect(fillWidth(normal)).toBeCloseTo((6.95 / 7.7) * 100, 5);
    expect(fillWidth(widest)).toBeCloseTo(100, 5);
    expect(selected).toContain("selected");
    expect(normal).not.toContain(">selected<");
  });
});
