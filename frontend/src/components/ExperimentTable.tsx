import type { ExperimentSummary } from "../lib/experiments";
import { formatNumber, formatPercent } from "../lib/format";

interface Props {
  summaries: ExperimentSummary[];
  currentModel: string;
}

function maeText(summary: ExperimentSummary): string {
  if (summary.maeMean === null) return "n/a";
  const std = summary.maeStd === null || summary.n < 2 ? "" : ` ± ${summary.maeStd.toFixed(2)}`;
  return `${summary.maeMean.toFixed(2)}${std}`;
}

const HEADERS = ["Exp", "Model", "Data", "Split", "Seeds", "MAE (h) mean ± std", "Tier F1", "Coverage 80%"];

export default function ExperimentTable({ summaries, currentModel }: Props) {
  return (
    <section aria-labelledby="experiments-heading" className="rounded-lg border border-slate-200 bg-white p-5">
      <h2 id="experiments-heading" className="text-lg font-semibold">
        Experiments
      </h2>
      <p className="mt-1 text-sm text-slate-600">
        One row per experiment, data version and split; seeds are averaged. The current model is highlighted.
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
              const isCurrent = summary.model === currentModel;
              const key = `${summary.expId}-${summary.model}-${summary.dataVersion}-${summary.split}`;
              return (
                <tr
                  key={key}
                  aria-current={isCurrent ? "true" : undefined}
                  className={isCurrent ? "bg-blue-50 font-medium" : "border-b border-slate-100"}
                >
                  <td className="px-2 py-2 tabular-nums">{summary.expId}</td>
                  <td className="px-2 py-2 font-mono">
                    {summary.model}
                    {summary.selected && (
                      <span className="ml-2 rounded-full bg-blue-100 px-2 py-0.5 font-sans text-xs text-blue-900">
                        selected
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
    </section>
  );
}
