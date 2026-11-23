import type { ExtractedSignals } from "../api/types";

function yesNo(flag: boolean): string {
  return flag ? "yes" : "no";
}

export default function SignalChips({ signals }: { signals: ExtractedSignals }) {
  const chips = [
    `Code block: ${yesNo(signals.has_code_block)}`,
    `Stack trace: ${yesNo(signals.has_stack_trace)}`,
    `Words: ${signals.desc_word_count}`,
    `Links: ${signals.num_links}`,
  ];
  return (
    <ul className="flex flex-wrap gap-2" aria-label="Detected signals">
      {chips.map((chip) => (
        <li key={chip} className="rounded-full bg-slate-100 px-3 py-1 text-xs text-slate-700">
          {chip}
        </li>
      ))}
    </ul>
  );
}
