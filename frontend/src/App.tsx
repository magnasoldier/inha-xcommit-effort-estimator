import { useState } from "react";
import { isMockMode } from "./api/client";
import EstimatePage from "./pages/EstimatePage";
import ModelPage from "./pages/ModelPage";

type PageId = "estimate" | "model";

const TABS: Array<{ id: PageId; label: string }> = [
  { id: "estimate", label: "Estimate" },
  { id: "model", label: "Model" },
];

function tabClass(active: boolean): string {
  const base =
    "rounded-md px-3 py-1.5 text-sm font-medium focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2";
  return active ? `${base} bg-blue-600 text-white` : `${base} text-slate-700 hover:bg-slate-100`;
}

export default function App() {
  const [page, setPage] = useState<PageId>("estimate");

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white px-4 py-4">
        <div className="mx-auto flex max-w-5xl flex-wrap items-baseline gap-3">
          <h1 className="text-xl font-bold">xCommit</h1>
          <p className="text-sm text-slate-600">Software task effort estimator</p>
          {isMockMode && (
            <span className="rounded-full bg-yellow-100 px-2 py-0.5 text-xs font-medium text-yellow-900">
              Mock mode
            </span>
          )}
          <nav aria-label="Pages" className="flex gap-1 sm:ml-auto">
            {TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                aria-current={page === tab.id ? "page" : undefined}
                onClick={() => setPage(tab.id)}
                className={tabClass(page === tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-5xl px-4 py-6">
        <div hidden={page !== "estimate"}>
          <EstimatePage />
        </div>
        {page === "model" && <ModelPage />}
      </main>
    </div>
  );
}
