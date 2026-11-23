import { describe, expect, it } from "vitest";
import { logPosition } from "./scale";

describe("logPosition", () => {
  it("maps axis ends to 0 and 100", () => {
    expect(logPosition(0.25)).toBe(0);
    expect(logPosition(80)).toBe(100);
  });

  it("clamps values outside the axis", () => {
    expect(logPosition(0.1)).toBe(0);
    expect(logPosition(200)).toBe(100);
    expect(logPosition(0)).toBe(0);
  });

  it("puts the geometric mean in the middle", () => {
    expect(logPosition(Math.sqrt(0.25 * 80))).toBeCloseTo(50, 5);
  });
});
