import { describe, expect, it } from "vitest";
import { tierFromHours } from "./tiers";

describe("tierFromHours", () => {
  it.each([
    [0.25, "XS"],
    [1.99, "XS"],
    [2, "S"],
    [3.99, "S"],
    [4, "M"],
    [8, "L"],
    [23.9, "L"],
    [24, "XL"],
    [80, "XL"],
  ])("maps %s h to %s", (hours, tier) => {
    expect(tierFromHours(hours)).toBe(tier);
  });
});
