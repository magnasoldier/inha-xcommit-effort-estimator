import type { PredictResponse } from "../api/types";
import { formatHours } from "../lib/format";
import IntervalBar from "./IntervalBar";
import SignalChips from "./SignalChips";
import TierBadge from "./TierBadge";

export default function ResultCard({ result }: { result: PredictResponse }) {
  return (
    <section aria-label="Estimate result" className="space-y-4 rounded-lg border border-slate-200 bg-white p-5">
      <div>
        <p className="text-5xl font-bold tracking-tight">{formatHours(result.predicted_hours)}</p>
        <p className="mt-1 text-sm text-slate-600">
          {`${Math.round(result.interval_level * 100)}% range: ${formatHours(result.range_low)} – ${formatHours(result.range_high)}`}
        </p>
      </div>
      <IntervalBar low={result.range_low} high={result.range_high} point={result.predicted_hours} />
      <TierBadge tier={result.effort_tier} />
      {result.confidence_warning !== null && (
        <div role="status" className="rounded border border-yellow-400 bg-yellow-50 px-3 py-2 text-sm text-yellow-900">
          {result.confidence_warning}
        </div>
      )}
      <SignalChips signals={result.extracted_signals} />
      <p className="text-xs text-slate-500">
        {`Model ${result.model_version} · ${result.inference_ms.toFixed(1)} ms`}
      </p>
    </section>
  );
}
