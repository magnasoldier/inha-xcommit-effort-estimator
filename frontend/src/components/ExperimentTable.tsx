import type { AblationSummary, ExperimentSummary } from "../lib/experiments";
import { formatNumber, formatPercent } from "../lib/format";

interface Props {
  summaries: ExperimentSummary[];
  ablations: AblationSummary[];
}

function maeText(summary: ExperimentSummary): string {
  if (summary.maeMean === null) return "n/a";
  const std = summary.maeStd === null || summary.n < 2 ? "" : ` ± ${summary.maeStd.toFixed(2)}`;
  return `${summary.maeMean.toFixed(2)}${std}`;
}

const HEADERS = ["Exp", "Model", "Data", "Split", "Seeds", "MAE (h) mean ± std", "Tier F1", "Coverage 80%"];

export default function ExperimentTable({ summaries, ablations }: Props) {
  return (
    <section aria-labelledby="experiments-heading" className="rounded-lg border border-slate-200 bg-white p-5">
      <h2 id="experiments-heading" className="text-lg font-semibold">
        Experiments
      </h2>
      <p className="mt-1 text-sm text-slate-600">
        One row per experiment, data version and split; seeds are averaged. The selected model is highlighted.
      </p>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[40rem] text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200 text-xs uppercase text-slate-600">
              {HEADERS.map((header) => (
                <th key={header} scope="col" className="px-2 py-2 font-medium">
                  {header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {summaries.map((summary) => {
              const key = `${summary.expId}-${summary.model}-${summary.dataVersion}-${summary.split}`;
              return (
                <tr
                  key={key}
                  aria-current={summary.selected ? "true" : undefined}
                  className={summary.selected ? "border-l-4 border-blue-700 bg-blue-50 font-semibold" : "border-b border-slate-100"}
                >
                  <td className="px-2 py-2 tabular-nums">{summary.expId}</td>
                  <td className="px-2 py-2 font-mono">
                    {summary.model}
                    {summary.selected && (
                      <span className="ml-2 rounded-full bg-blue-100 px-2 py-0.5 font-sans text-xs text-blue-900">
                        selected
                      </span>
                    )}
                    {summary.isDataAblation && (
                      <span className="ml-2 rounded-full bg-amber-100 px-2 py-0.5 font-sans text-xs text-amber-900">
                        ablation
                      </span>
                    )}
                  </td>
                  <td className="px-2 py-2">{summary.dataVersion}</td>
                  <td className="px-2 py-2">{summary.split}</td>
                  <td className="px-2 py-2 tabular-nums">{summary.n}</td>
                  <td className="px-2 py-2 tabular-nums">{maeText(summary)}</td>
                  <td className="px-2 py-2 tabular-nums">{formatNumber(summary.tierF1Mean, 3)}</td>
                  <td className="px-2 py-2 tabular-nums">{formatPercent(summary.coverage80Mean)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {ablations.length > 0 && (
        <div className="mt-6">
          <h3 className="text-sm font-semibold text-slate-700">Ablations</h3>
          <ul className="mt-2 space-y-1 text-sm">
            {ablations.map((ablation) => (
              <li key={ablation.heldOutSource} className="flex flex-wrap gap-x-4">
                <span className="w-28 font-mono">{ablation.heldOutSource}</span>
                <span className="tabular-nums">{ablation.n} runs</span>
                <span className="tabular-nums">
                  mean full-val MAE {ablation.maeMean === null ? "n/a" : `${ablation.maeMean.toFixed(2)} h`}
                </span>
              </li>
            ))}
          </ul>
          <p className="mt-2 text-xs text-slate-600">
            Leave-one-source-out ablation; full-validation MAE is not comparable to the models above. Per-source results: docs/experiments.md.
          </p>
        </div>
      )}
    </section>
  );
}
