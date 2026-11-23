import { describe, expect, it } from "vitest";
import { formatHours } from "./format";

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
