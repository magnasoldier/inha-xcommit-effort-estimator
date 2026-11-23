import { useEffect, useState } from "react";
import { ApiError, getExamples, predict } from "../api/client";
import type { ExamplePreset, PredictRequest, PredictResponse } from "../api/types";
import EstimateForm from "../components/EstimateForm";
import PresetBar from "../components/PresetBar";
import ResultCard from "../components/ResultCard";

const EMPTY_FORM: PredictRequest = { title: "", description: "", issue_type: "Bug", priority: "Medium" };

function firstDetailMessage(detail: unknown): string | null {
  if (!Array.isArray(detail) || detail.length === 0) return null;
  const first: unknown = detail[0];
  if (typeof first === "object" && first !== null && "msg" in first) {
    const msg = (first as { msg: unknown }).msg;
    return typeof msg === "string" ? msg : null;
  }
  return null;
}

function describeError(error: unknown): string {
  if (!(error instanceof ApiError)) return "Something went wrong.";
  if (error.status === 422) {
    const detail = firstDetailMessage(error.detail);
    return detail ? `The server rejected the input. ${detail}` : "The server rejected the input.";
  }
  return error.message;
}

export default function EstimatePage() {
  const [form, setForm] = useState<PredictRequest>(EMPTY_FORM);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [presets, setPresets] = useState<ExamplePreset[]>([]);
  const [presetsFailed, setPresetsFailed] = useState(false);

  useEffect(() => {
    getExamples()
      .then(setPresets)
      .catch(() => setPresetsFailed(true));
  }, []);

  function applyPreset(preset: ExamplePreset) {
    setForm({
      title: preset.title,
      description: preset.description,
      issue_type: preset.issue_type,
      priority: preset.priority,
    });
  }

  async function submit(request: PredictRequest) {
    setLoading(true);
    setError(null);
    try {
      setResult(await predict(request));
    } catch (caught) {
      setError(describeError(caught));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="grid grid-cols-1 gap-8 md:grid-cols-2">
      <div className="space-y-4">
        {presetsFailed && <p className="text-sm text-slate-500">Examples unavailable</p>}
        {presets.length > 0 && <PresetBar presets={presets} onSelect={applyPreset} />}
        <EstimateForm value={form} onChange={setForm} onSubmit={submit} loading={loading} />
      </div>
      <div className="space-y-4" aria-live="polite">
        {error !== null && (
          <div role="alert" className="rounded border border-red-400 bg-red-50 px-3 py-2 text-sm text-red-900">
            {error}
          </div>
        )}
        {result !== null ? (
          <ResultCard result={result} />
        ) : (
          <p className="rounded-lg border border-dashed border-slate-300 p-8 text-center text-slate-500">
            Fill in a task and press Estimate.
          </p>
        )}
      </div>
    </div>
  );
}
