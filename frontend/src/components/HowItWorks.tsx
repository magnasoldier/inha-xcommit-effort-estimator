const STEPS = [
  "Public Jira issues with logged hours",
  "Cleaning and de-duplication",
  "Own tokenizer and vocabulary",
  "Neural network trained from scratch",
  "Calibrated 80% range",
];

const BUILT_BY_TEAM = [
  "Tokenizer",
  "Vocabulary",
  "Models",
  "Training loop",
  "Calibration",
  "Evaluation",
  "API",
  "UI",
];

const REUSED = ["PyTorch", "scikit-learn and LightGBM (baselines)", "FastAPI", "React", "Tailwind"];

function ItemList({ title, items, tone }: { title: string; items: string[]; tone: string }) {
  return (
    <div className={`rounded-md border p-3 ${tone}`}>
      <h3 className="text-sm font-semibold">{title}</h3>
      <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
        {items.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </div>
  );
}

export default function HowItWorks() {
  return (
    <section aria-labelledby="how-heading" className="rounded-lg border border-slate-200 bg-white p-5">
      <h2 id="how-heading" className="text-lg font-semibold">
        How it works
      </h2>
      <ol className="mt-3 grid gap-2 sm:grid-cols-5">
        {STEPS.map((step, index) => (
          <li key={step} className="rounded-md bg-slate-50 p-3 text-sm">
            <span className="block text-xs font-semibold text-slate-600">Step {index + 1}</span>
            {step}
          </li>
        ))}
      </ol>
      <div className="mt-4 grid gap-3 sm:grid-cols-2">
        <ItemList title="Built by the team" items={BUILT_BY_TEAM} tone="border-blue-200 bg-blue-50" />
        <ItemList title="Reused libraries" items={REUSED} tone="border-slate-200 bg-slate-50" />
      </div>
    </section>
  );
}
