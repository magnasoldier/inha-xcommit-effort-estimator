import type { ExamplePreset } from "../api/types";

interface PresetBarProps {
  presets: ExamplePreset[];
  onSelect: (preset: ExamplePreset) => void;
}

export default function PresetBar({ presets, onSelect }: PresetBarProps) {
  return (
    <div className="flex flex-wrap gap-2" role="group" aria-label="Example tasks">
      {presets.map((preset) => (
        <button
          key={preset.id}
          type="button"
          onClick={() => onSelect(preset)}
          className="rounded-full border border-slate-300 bg-white px-3 py-1 text-sm text-slate-700 hover:bg-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
        >
          {preset.label}
        </button>
      ))}
    </div>
  );
}
