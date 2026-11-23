import type { EffortTier } from "../api/types";
import { TIER_INFO } from "../lib/tiers";

const TIER_STYLES: Record<EffortTier, string> = {
  XS: "bg-emerald-100 text-emerald-900 border-emerald-500",
  S: "bg-lime-100 text-lime-900 border-lime-600",
  M: "bg-amber-100 text-amber-900 border-amber-500",
  L: "bg-orange-100 text-orange-900 border-orange-600",
  XL: "bg-rose-100 text-rose-900 border-rose-600",
};

export default function TierBadge({ tier }: { tier: EffortTier }) {
  const info = TIER_INFO[tier];
  return (
    <span className={`inline-block rounded border px-3 py-1 text-sm font-semibold ${TIER_STYLES[tier]}`}>
      {`${tier} · ${info.name} (${info.range})`}
    </span>
  );
}
