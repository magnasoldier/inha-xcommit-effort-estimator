import { useEffect, useState } from "react";
import { ApiError, getExamples, getHealth, isMockMode, predict } from "../api/client";
import type { ExamplePreset, PredictRequest, PredictResponse } from "../api/types";
import CompareView from "../components/CompareView";
import EstimateForm from "../components/EstimateForm";
import HistoryPanel from "../components/HistoryPanel";
import PresetBar from "../components/PresetBar";
import ResultCard from "../components/ResultCard";
import ResultSkeleton from "../components/ResultSkeleton";
import { fieldErrorsFrom422 } from "../lib/errors";
import type { FieldErrors } from "../lib/errors";
import { addEntry, browserStorage, createEntry, loadHistory, saveHistory, toggleSelection } from "../lib/history";
import type { HistoryEntry } from "../lib/history";

const EMPTY_FORM: PredictRequest = { title: "", description: "", issue_type: "Bug", priority: "Medium" };
const NO_FIELD_ERRORS: FieldErrors = { other: [] };

export default function EstimatePage() {
  const [form, setForm] = useState<PredictRequest>(EMPTY_FORM);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>(NO_FIELD_ERRORS);
  const [serverDown, setServerDown] = useState(false);
  const [healthFailed, setHealthFailed] = useState(false);
  const [lastRequest, setLastRequest] = useState<PredictRequest | null>(null);
  const [presets, setPresets] = useState<ExamplePreset[]>([]);
  const [presetsFailed, setPresetsFailed] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>(() => loadHistory(browserStorage()));
  const [selected, setSelected] = useState<string[]>([]);
  const [compareOpen, setCompareOpen] = useState(false);

  useEffect(() => {
    getExamples()
      .then(setPresets)
      .catch(() => setPresetsFailed(true));
    if (!isMockMode) {
      getHealth().catch(() => setHealthFailed(true));
    }
  }, []);

  function applyPreset(preset: ExamplePreset) {
    setForm({
      title: preset.title,
      description: preset.description,
      issue_type: preset.issue_type,
      priority: preset.priority,
    });
  }

  function recordEstimate(request: PredictRequest, response: PredictResponse) {
    const next = addEntry(history, createEntry(request, response));
    setHistory(next);
    saveHistory(browserStorage(), next);
  }

  async function submit(request: PredictRequest) {
    setLoading(true);
    setError(null);
    setFieldErrors(NO_FIELD_ERRORS);
    setServerDown(false);
    setLastRequest(request);
    setCompareOpen(false);
    try {
      const response = await predict(request);
      setResult(response);
      recordEstimate(request, response);
    } catch (caught) {
      handleFailure(caught);
    } finally {
      setLoading(false);
    }
  }

  function handleFailure(caught: unknown) {
    if (caught instanceof ApiError && caught.status === 422) {
      const errors = fieldErrorsFrom422(caught.detail);
      setFieldErrors(errors);
      if (errors.other.length > 0) setError(errors.other.join(" "));
      return;
    }
    if (caught instanceof ApiError && caught.status === 0) {
      setServerDown(true);
      return;
    }
    setError(caught instanceof ApiError ? caught.message : "Something went wrong.");
  }

  function loadEntry(entry: HistoryEntry) {
    setForm(entry.request);
    setResult(entry.response);
    setError(null);
    setFieldErrors(NO_FIELD_ERRORS);
    setServerDown(false);
    setCompareOpen(false);
  }

  function clearHistory() {
    setHistory([]);
    setSelected([]);
    setCompareOpen(false);
    saveHistory(browserStorage(), []);
  }

  const [entryA, entryB] = selected.map((id) => history.find((entry) => entry.id === id));
  const canShowCompare = compareOpen && entryA !== undefined && entryB !== undefined;

  return (
    <div className="space-y-6">
      {healthFailed && (
        <div role="alert" className="rounded border border-red-400 bg-red-50 px-3 py-2 text-sm text-red-900">
          Backend is not reachable. Start it with make demo, then reload.
        </div>
      )}
      <div className="grid grid-cols-1 gap-8 md:grid-cols-2">
        <div className="space-y-4">
          {presetsFailed && <p className="text-sm text-slate-500">Examples unavailable</p>}
          {presets.length > 0 && <PresetBar presets={presets} onSelect={applyPreset} />}
          <EstimateForm
            value={form}
            onChange={setForm}
            onSubmit={submit}
            loading={loading}
            serverErrors={{ title: fieldErrors.title, description: fieldErrors.description }}
          />
          <HistoryPanel
            entries={history}
            selected={selected}
            onToggle={(id) => setSelected((current) => toggleSelection(current, id))}
            onLoad={loadEntry}
            onCompare={() => setCompareOpen(true)}
            onClear={clearHistory}
          />
        </div>
        <div className="min-w-0 space-y-4" aria-live="polite">
          {error !== null && (
            <div role="alert" className="rounded border border-red-400 bg-red-50 px-3 py-2 text-sm text-red-900">
              {error}
            </div>
          )}
          {serverDown && (
            <div
              role="alert"
              className="flex flex-wrap items-center gap-3 rounded border border-red-400 bg-red-50 px-3 py-2 text-sm text-red-900"
            >
              <span>Server unreachable.</span>
              <button
                type="button"
                onClick={() => lastRequest !== null && void submit(lastRequest)}
                className="rounded border border-red-700 bg-white px-3 py-1 font-medium text-red-900 hover:bg-red-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-700"
              >
                Retry
              </button>
            </div>
          )}
          {loading ? (
            <ResultSkeleton />
          ) : canShowCompare ? (
            <CompareView a={entryA} b={entryB} onClose={() => setCompareOpen(false)} />
          ) : result !== null ? (
            <ResultCard result={result} />
          ) : (
            <p className="rounded-lg border border-dashed border-slate-300 p-8 text-center text-slate-500">
              Fill in a task and press Estimate.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
