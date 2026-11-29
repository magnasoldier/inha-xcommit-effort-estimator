import { describe, expect, it } from "vitest";
import { formatHours, formatParams, formatPercent } from "./format";

describe("formatHours", () => {
  it.each([
    [0.5, "30 min"],
    [0.25, "15 min"],
    [5.4, "5.4 h"],
    [9.96, "10.0 h"],
    [12.4, "12 h"],
  ])("formats %s as %s", (hours, text) => {
    expect(formatHours(hours)).toBe(text);
  });
});

describe("formatParams", () => {
  it.each([
    [1477633, "1.48 M"],
    [52000, "52.0 k"],
    [800, "800"],
    [null, "n/a"],
  ])("formats %s as %s", (params, text) => {
    expect(formatParams(params)).toBe(text);
  });
});

describe("formatPercent", () => {
  it("formats a ratio as a percentage", () => {
    expect(formatPercent(0.803)).toBe("80.3%");
    expect(formatPercent(null)).toBe("n/a");
  });
});
