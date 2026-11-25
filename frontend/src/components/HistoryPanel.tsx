import { formatHours } from "../lib/format";
import type { HistoryEntry } from "../lib/history";

interface HistoryPanelProps {
  entries: HistoryEntry[];
  selected: string[];
  onToggle: (id: string) => void;
  onLoad: (entry: HistoryEntry) => void;
  onCompare: () => void;
  onClear: () => void;
}

const TITLE_MAX_CHARS = 60;

function truncate(text: string): string {
  return text.length > TITLE_MAX_CHARS ? `${text.slice(0, TITLE_MAX_CHARS)}…` : text;
}

function formatTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
}

const buttonClass =
  "rounded border border-slate-300 bg-white px-3 py-1 text-sm font-medium hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 disabled:cursor-not-allowed disabled:text-slate-400";

export default function HistoryPanel({ entries, selected, onToggle, onLoad, onCompare, onClear }: HistoryPanelProps) {
  return (
    <section aria-label="History" className="space-y-3 rounded-lg border border-slate-200 bg-white p-4">
      <h2 className="text-base font-semibold">{`History (${entries.length})`}</h2>
      {entries.length === 0 ? (
        <p className="text-sm text-slate-500">No estimates yet.</p>
      ) : (
        <ul className="space-y-2">
          {entries.map((entry) => (
            <li key={entry.id} className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
              <input
                type="checkbox"
                checked={selected.includes(entry.id)}
                onChange={() => onToggle(entry.id)}
                aria-label={`Select ${entry.request.title} for comparison`}
                className="h-4 w-4 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
              />
              <span className="min-w-0 flex-1 break-words">{truncate(entry.request.title)}</span>
              <span className="font-semibold">{formatHours(entry.response.predicted_hours)}</span>
              <span className="text-slate-600">{entry.response.effort_tier}</span>
              <span className="text-xs text-slate-500">{formatTime(entry.createdAt)}</span>
              <button type="button" onClick={() => onLoad(entry)} className={buttonClass}>
                Load
              </button>
            </li>
          ))}
        </ul>
      )}
      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={onCompare} disabled={selected.length !== 2} className={buttonClass}>
          Compare selected
        </button>
        <button type="button" onClick={onClear} disabled={entries.length === 0} className={buttonClass}>
          Clear history
        </button>
      </div>
    </section>
  );
}
