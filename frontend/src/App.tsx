import { isMockMode } from "./api/client";
import EstimatePage from "./pages/EstimatePage";

export default function App() {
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
        </div>
      </header>
      <main className="mx-auto max-w-5xl px-4 py-6">
        <EstimatePage />
      </main>
    </div>
  );
}
