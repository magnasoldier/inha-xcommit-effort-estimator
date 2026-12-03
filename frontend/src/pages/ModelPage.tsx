import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError, getModelInfo } from "../api/client";
import type { ModelInfo } from "../api/types";
import ExperimentTable from "../components/ExperimentTable";
import HowItWorks from "../components/HowItWorks";
import MaeChart from "../components/MaeChart";
import ModelSummaryCard from "../components/ModelSummaryCard";
import { isSelectedModel, summarizeAblations, summarizeExperiments, validationSummaries } from "../lib/experiments";

function ModelSkeleton() {
  return (
    <div aria-busy="true" aria-label="Loading model information" className="animate-pulse space-y-4">
      <div className="h-32 rounded-lg bg-slate-200" />
      <div className="h-56 rounded-lg bg-slate-200" />
      <div className="h-40 rounded-lg bg-slate-200" />
    </div>
  );
}

function ErrorState({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div role="alert" className="rounded-lg border border-red-300 bg-red-50 p-4 text-red-900">
      <p className="font-medium">Could not load model information.</p>
      <p className="mt-1 text-sm">{message}</p>
      <button
        type="button"
        onClick={onRetry}
        className="mt-3 rounded-md bg-red-800 px-3 py-1.5 text-sm font-medium text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-red-900 focus-visible:ring-offset-2"
      >
        Retry
      </button>
    </div>
  );
}

export default function ModelPage() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setInfo(null);
    setError(null);
    getModelInfo()
      .then((loaded) => {
        if (!cancelled) setInfo(loaded);
      })
      .catch((failure: unknown) => {
        if (cancelled) return;
        setError(failure instanceof ApiError ? failure.message : "Unexpected error.");
      });
    return () => {
      cancelled = true;
    };
  }, [attempt]);

  const retry = useCallback(() => setAttempt((value) => value + 1), []);
  const summaries = useMemo(() => (info ? summarizeExperiments(info.experiments) : []), [info]);
  const ablations = useMemo(() => (info ? summarizeAblations(info.experiments) : []), [info]);
  const validation = useMemo(() => validationSummaries(summaries), [summaries]);

  if (error) return <ErrorState message={error} onRetry={retry} />;
  if (!info) return <ModelSkeleton />;

  return (
    <div className="space-y-6">
      <ModelSummaryCard info={info} isSelectedModel={isSelectedModel(info.run_id, info.experiments)} />
      <ExperimentTable summaries={summaries} ablations={ablations} />
      <MaeChart summaries={validation} />
      <HowItWorks />
    </div>
  );
}
