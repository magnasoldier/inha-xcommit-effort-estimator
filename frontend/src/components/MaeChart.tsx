import type { ExperimentSummary } from "../lib/experiments";

interface Props {
  summaries: ExperimentSummary[];
}

export default function MaeChart({ summaries }: Props) {
  const maxMae = Math.max(...summaries.map((summary) => summary.maeMean ?? 0), 1);
  return (
    <section aria-labelledby="mae-chart-heading" className="rounded-lg border border-slate-200 bg-white p-5">
      <h2 id="mae-chart-heading" className="text-lg font-semibold">
        Validation MAE by experiment
      </h2>
      <p className="mt-1 text-sm text-slate-600">
        Mean absolute error in hours on the validation split (mean over seeds). Lower is better.
      </p>
      <ul className="mt-4 space-y-2">
        {summaries.map((summary) => {
          const mae = summary.maeMean ?? 0;
          const isSelected = summary.selected;
          const label = `Exp ${summary.expId} ${summary.model}`;
          return (
            <li key={`${summary.expId}-${summary.model}-${summary.dataVersion}`} className="flex items-center gap-3 text-sm">
              <span className="w-32 shrink-0 truncate font-mono text-xs sm:w-44" title={label}>
                {isSelected && <span className="sm:hidden">{"\u2713 "}</span>}
                {label}
              </span>
              <div
                role="img"
                aria-label={`${label}: ${mae.toFixed(2)} hours${isSelected ? ", selected" : ""}`}
                className="h-5 flex-1 rounded bg-slate-100"
              >
                <div
                  className={`h-5 rounded ${isSelected ? "bg-blue-700" : "bg-slate-400"}`}
                  style={{ width: `${(mae / maxMae) * 100}%` }}
                />
              </div>
              <span className="w-16 shrink-0 text-right font-medium tabular-nums">{mae.toFixed(2)} h</span>
              <span className="hidden w-[4.5rem] shrink-0 text-xs sm:block font-medium text-blue-900">
                {isSelected && <span className="rounded-full bg-blue-100 px-2 py-0.5">selected</span>}
              </span>
            </li>
          );
        })}
      </ul>
      <p className="mt-3 text-xs text-slate-600">The selected model is drawn in blue and labelled (a check mark on narrow screens). Data ablations and leave-one-source-out runs are not shown.</p>
    </section>
  );
}
