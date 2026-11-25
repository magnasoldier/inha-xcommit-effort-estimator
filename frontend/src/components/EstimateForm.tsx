import { useState } from "react";
import type { KeyboardEvent, FormEvent } from "react";
import { ISSUE_TYPES, PRIORITIES } from "../api/types";
import type { IssueType, PredictRequest, Priority } from "../api/types";

interface EstimateFormProps {
  value: PredictRequest;
  onChange: (value: PredictRequest) => void;
  onSubmit: (value: PredictRequest) => void;
  loading: boolean;
  serverErrors?: { title?: string; description?: string };
}

const TITLE_MAX = 200;
const TITLE_MIN = 3;
const DESCRIPTION_MAX = 20000;

const fieldClass =
  "w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-600";

export default function EstimateForm({ value, onChange, onSubmit, loading, serverErrors }: EstimateFormProps) {
  const [titleError, setTitleError] = useState<string | null>(null);

  function submit() {
    const titleLength = value.title.trim().length;
    if (titleLength < TITLE_MIN || titleLength > TITLE_MAX) {
      setTitleError("Title must be 3–200 characters.");
      return;
    }
    setTitleError(null);
    onSubmit(value);
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!loading) submit();
  }

  function handleKeyDown(event: KeyboardEvent) {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      if (!loading) submit();
    }
  }

  const shownTitleError = titleError ?? serverErrors?.title ?? null;
  const descriptionError = serverErrors?.description ?? null;

  return (
    <form onSubmit={handleSubmit} onKeyDown={handleKeyDown} className="space-y-4" noValidate>
      <div>
        <div className="mb-1 flex items-baseline justify-between">
          <label htmlFor="title" className="text-sm font-medium">
            Title
          </label>
          <span className="text-xs text-slate-500">{value.title.length}/{TITLE_MAX}</span>
        </div>
        <input
          id="title"
          type="text"
          maxLength={TITLE_MAX}
          value={value.title}
          onChange={(event) => onChange({ ...value, title: event.target.value })}
          aria-invalid={shownTitleError !== null}
          aria-describedby={shownTitleError ? "title-error" : undefined}
          className={fieldClass}
        />
        {shownTitleError && (
          <p id="title-error" role="alert" className="mt-1 text-sm text-red-700">
            {shownTitleError}
          </p>
        )}
      </div>

      <div>
        <div className="mb-1 flex items-baseline justify-between">
          <label htmlFor="description" className="text-sm font-medium">
            Description
          </label>
          <span className="text-xs text-slate-500">{value.description.length}/{DESCRIPTION_MAX}</span>
        </div>
        <textarea
          id="description"
          rows={8}
          maxLength={DESCRIPTION_MAX}
          value={value.description}
          onChange={(event) => onChange({ ...value, description: event.target.value })}
          aria-invalid={descriptionError !== null}
          aria-describedby={descriptionError ? "description-error" : undefined}
          className={fieldClass}
        />
        {descriptionError && (
          <p id="description-error" role="alert" className="mt-1 text-sm text-red-700">
            {descriptionError}
          </p>
        )}
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div>
          <label htmlFor="issue-type" className="mb-1 block text-sm font-medium">
            Issue type
          </label>
          <select
            id="issue-type"
            value={value.issue_type}
            onChange={(event) => onChange({ ...value, issue_type: event.target.value as IssueType })}
            className={fieldClass}
          >
            {ISSUE_TYPES.map((type) => (
              <option key={type} value={type}>
                {type}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label htmlFor="priority" className="mb-1 block text-sm font-medium">
            Priority
          </label>
          <select
            id="priority"
            value={value.priority}
            onChange={(event) => onChange({ ...value, priority: event.target.value as Priority })}
            className={fieldClass}
          >
            {PRIORITIES.map((priority) => (
              <option key={priority} value={priority}>
                {priority}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="flex items-center gap-3">
        <button
          type="submit"
          disabled={loading}
          className="rounded bg-blue-700 px-5 py-2 text-sm font-semibold text-white hover:bg-blue-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:bg-slate-400"
        >
          {loading ? "Estimating…" : "Estimate"}
        </button>
        <span className="text-xs text-slate-500">Ctrl/Cmd + Enter</span>
      </div>
    </form>
  );
}
