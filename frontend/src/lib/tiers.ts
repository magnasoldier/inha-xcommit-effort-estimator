import type { EffortTier } from "../api/types";

export const TIER_BOUNDARIES = [2, 4, 8, 24];

export const TIER_INFO: Record<EffortTier, { name: string; range: string }> = {
  XS: { name: "extra small", range: "under 2 h" },
  S: { name: "small", range: "2–4 h" },
  M: { name: "medium", range: "4–8 h" },
  L: { name: "large", range: "8–24 h" },
  XL: { name: "extra large", range: "24 h or more" },
};

export function tierFromHours(h: number): EffortTier {
  if (h < 2) return "XS";
  if (h < 4) return "S";
  if (h < 8) return "M";
  if (h < 24) return "L";
  return "XL";
}
