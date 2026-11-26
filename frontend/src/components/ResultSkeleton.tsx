export default function ResultSkeleton() {
  return (
    <section
      aria-busy="true"
      aria-label="Estimating"
      className="animate-pulse space-y-4 rounded-lg border border-slate-200 bg-white p-5"
    >
      <div className="space-y-2">
        <div className="h-12 w-40 rounded bg-slate-200" />
        <div className="h-4 w-56 max-w-full rounded bg-slate-200" />
      </div>
      <div className="h-6 w-full rounded bg-slate-200" />
      <div className="h-8 w-48 max-w-full rounded bg-slate-200" />
      <div className="flex flex-wrap gap-2">
        <div className="h-6 w-24 rounded bg-slate-200" />
        <div className="h-6 w-28 rounded bg-slate-200" />
        <div className="h-6 w-20 rounded bg-slate-200" />
      </div>
      <div className="h-3 w-44 max-w-full rounded bg-slate-200" />
    </section>
  );
}
