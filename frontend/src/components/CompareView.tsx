import { formatHours } from "../lib/format";
import type { HistoryEntry } from "../lib/history";

interface CompareViewProps {
  a: HistoryEntry;
  b: HistoryEntry;
  onClose: () => void;
}

interface CompareRow {
  label: string;
  valueA: string;
  valueB: string;
}

function yesNo(value: boolean): string {
  return value ? "Yes" : "No";
}

function rangeText(entry: HistoryEntry): string {
  const { range_low, range_high, interval_level } = entry.response;
  return `${Math.round(interval_level * 100)}%: ${formatHours(range_low)} – ${formatHours(range_high)}`;
}

function buildRows(a: HistoryEntry, b: HistoryEntry): CompareRow[] {
  return [
    { label: "Title", valueA: a.request.title, valueB: b.request.title },
    { label: "Issue type", valueA: a.request.issue_type, valueB: b.request.issue_type },
    { label: "Priority", valueA: a.request.priority, valueB: b.request.priority },
    {
      label: "Description words",
      valueA: String(a.response.extracted_signals.desc_word_count),
      valueB: String(b.response.extracted_signals.desc_word_count),
    },
    {
      label: "Estimate",
      valueA: formatHours(a.response.predicted_hours),
      valueB: formatHours(b.response.predicted_hours),
    },
    { label: "80% range", valueA: rangeText(a), valueB: rangeText(b) },
    { label: "Tier", valueA: a.response.effort_tier, valueB: b.response.effort_tier },
    {
      label: "Code block",
      valueA: yesNo(a.response.extracted_signals.has_code_block),
      valueB: yesNo(b.response.extracted_signals.has_code_block),
    },
    {
      label: "Stack trace",
      valueA: yesNo(a.response.extracted_signals.has_stack_trace),
      valueB: yesNo(b.response.extracted_signals.has_stack_trace),
    },
    {
      label: "Links",
      valueA: String(a.response.extracted_signals.num_links),
      valueB: String(b.response.extracted_signals.num_links),
    },
  ];
}

export default function CompareView({ a, b, onClose }: CompareViewProps) {
  const rows = buildRows(a, b);
  return (
    <section aria-label="Comparison" className="space-y-3 rounded-lg border border-slate-200 bg-white p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold">Comparison</h2>
        <button
          type="button"
          onClick={onClose}
          className="rounded border border-slate-300 bg-white px-3 py-1 text-sm font-medium hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
        >
          Close
        </button>
      </div>
      <dl className="divide-y divide-slate-200">
        {rows.map((row) => {
          const differs = row.valueA !== row.valueB;
          const weight = differs ? "font-semibold" : "";
          return (
            <div key={row.label} className="py-2">
              <dt className="mb-1 text-xs uppercase tracking-wide text-slate-500">
                {row.label}
                {differs && <span className="ml-2 font-semibold text-slate-900">≠</span>}
              </dt>
              <dd className="grid grid-cols-1 gap-1 text-sm sm:grid-cols-2 sm:gap-4">
                <span className={`break-words ${weight}`}>{row.valueA}</span>
                <span className={`break-words ${weight}`}>{row.valueB}</span>
              </dd>
            </div>
          );
        })}
      </dl>
    </section>
  );
}
