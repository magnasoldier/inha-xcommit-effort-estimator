import { formatHours } from "../lib/format";
import { logPosition } from "../lib/scale";
import { TIER_BOUNDARIES } from "../lib/tiers";

interface IntervalBarProps {
  low: number;
  high: number;
  point: number;
}

const TICKS: { hours: number; label: string }[] = [
  { hours: 0.25, label: "15m" },
  { hours: 1, label: "1h" },
  { hours: 2, label: "2h" },
  { hours: 4, label: "4h" },
  { hours: 8, label: "8h" },
  { hours: 24, label: "24h" },
  { hours: 80, label: "80h" },
];

export default function IntervalBar({ low, high, point }: IntervalBarProps) {
  const start = logPosition(low);
  const end = logPosition(high);
  const label = `80% range ${formatHours(low)} to ${formatHours(high)}, estimate ${formatHours(point)}`;

  return (
    <div role="img" aria-label={label} className="pb-6 pt-2">
      <div className="relative h-4 rounded bg-slate-200">
        {TIER_BOUNDARIES.map((boundary) => (
          <div
            key={boundary}
            className="absolute top-0 h-full w-px bg-slate-400/60"
            style={{ left: `${logPosition(boundary)}%` }}
          />
        ))}
        <div
          className="absolute top-0 h-full rounded bg-blue-300"
          style={{ left: `${start}%`, width: `${Math.max(end - start, 0.5)}%` }}
        />
        <div
          className="absolute -top-1 h-6 w-1 -translate-x-1/2 rounded bg-blue-900"
          style={{ left: `${logPosition(point)}%` }}
        />
        {TICKS.map((tick) => (
          <span
            key={tick.label}
            className="absolute top-5 -translate-x-1/2 text-[10px] text-slate-500"
            style={{ left: `${logPosition(tick.hours)}%` }}
          >
            {tick.label}
          </span>
        ))}
      </div>
    </div>
  );
}
