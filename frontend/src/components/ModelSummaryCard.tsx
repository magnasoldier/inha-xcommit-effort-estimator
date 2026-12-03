import type { ModelInfo } from "../api/types";
import { formatHours, formatNumber, formatParams, formatPercent } from "../lib/format";

interface Props {
  info: ModelInfo;
  isSelectedModel: boolean;
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md bg-slate-50 px-3 py-2">
      <dt className="text-xs text-slate-600">{label}</dt>
      <dd className="text-lg font-semibold tabular-nums">{value}</dd>
    </div>
  );
}

function hoursOrNa(value: number | null): string {
  return value === null ? "n/a" : formatHours(value);
}

export default function ModelSummaryCard({ info, isSelectedModel }: Props) {
  const metrics = info.val_metrics;
  return (
    <section aria-labelledby="current-model-heading" className="rounded-lg border border-slate-200 bg-white p-5">
      <h2 id="current-model-heading" className="text-lg font-semibold">
        Current model
        {isSelectedModel && (
          <span className="ml-2 rounded-full bg-blue-100 px-2 py-0.5 align-middle text-xs font-medium text-blue-900">
            Selected model
          </span>
        )}
      </h2>
      <p className="mt-1 text-sm text-slate-600">
        <span className="font-mono font-medium text-slate-900">{info.model}</span> · version{" "}
        <span className="font-mono">{info.model_version}</span>
      </p>
      <dl className="mt-3 grid grid-cols-2 gap-x-6 gap-y-1 text-sm sm:grid-cols-3">
        <div>
          <dt className="inline text-slate-600">Parameters: </dt>
          <dd className="inline font-medium">{formatParams(info.params)}</dd>
        </div>
        <div>
          <dt className="inline text-slate-600">Data version: </dt>
          <dd className="inline font-medium">{info.data_version ?? "n/a"}</dd>
        </div>
        <div>
          <dt className="inline text-slate-600">Interval level: </dt>
          <dd className="inline font-medium">{formatPercent(info.interval_level)}</dd>
        </div>
      </dl>
      <h3 className="mt-4 text-sm font-semibold text-slate-700">Validation metrics</h3>
      <dl className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
        <Stat label="MAE" value={hoursOrNa(metrics.mae_h)} />
        <Stat label="Median abs. error" value={hoursOrNa(metrics.mdae_h)} />
        <Stat label="Spearman" value={formatNumber(metrics.spearman, 3)} />
        <Stat label="Tier F1" value={formatNumber(metrics.tier_f1, 3)} />
        <Stat label="Coverage 80%" value={formatPercent(metrics.coverage80)} />
        <Stat label="Mean 80% width" value={hoursOrNa(metrics.width80)} />
      </dl>
    </section>
  );
}
