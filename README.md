# xCommit — Software Task Effort Estimator

Paste a software task (title + description) and get an hours estimate with a confidence range and an effort tier (XS–XL).

Team project, Artificial Intelligence course (SOC4040), Inha University in Tashkent, Fall 2026 — Team 32.

## How it works

```text
public Jira issues ──► data pipeline ──► PyTorch model ──► FastAPI ──► React UI
 (real logged hours)   (clean, dedup,    (trained from      (loads saved   (estimate,
                        split)            scratch)           model, CPU)    range, tier)
```

- **Data.** Collected by the team from public Jira trackers (MariaDB, Atlassian, Apache). The label is the work time
  that engineers actually logged on each issue; automated bot entries are removed.
- **Model.** Own tokenizer and vocabulary, multi-input neural network (title, description, metadata) built and trained
  from scratch in PyTorch. The network predicts hours; the range is a split-conformal 80% interval calibrated on validation errors.
- **App.** FastAPI loads the saved model once and serves both the API and the web UI. Runs locally on CPU, no internet needed.

## Quick start

Requirements: Python 3.11 or 3.12, Node.js 22, `make`. Training baselines on macOS needs `brew install libomp`.

The repository is private: sign in first with `gh auth login` (answer yes to authenticating Git with GitHub credentials).
Alternatively clone with `gh repo clone magnasoldier/inha-xcommit-effort-estimator`.

```bash
git clone https://github.com/magnasoldier/inha-xcommit-effort-estimator.git
cd inha-xcommit-effort-estimator
make setup             # Python env + frontend build
make download-model    # released model into artifacts/release
make demo              # open http://localhost:8000
```

The download fetches release `model-v1.0`; if port 8000 is taken, run `make demo PORT=8001`.
The download needs a GitHub token (`GH_TOKEN=... make download-model`) or a `gh auth login` session ([details](docs/deployment.md)).
A model trained with `make train` can be served with `make demo ARTIFACT_DIR=artifacts/runs/<run folder>`.

## Results

Held-out test set; MAE in hours, lower is better.

| Approach | MAE (h) | Tier F1 |
|---|---|---|
| Median baseline | 7.00 | 0.064 |
| TF-IDF + Ridge | 6.53 | 0.202 |
| TF-IDF + LightGBM | 6.48 | 0.218 |
| Own neural network (NN v1, mean ± std over 3 seeds) | 7.31 ± 0.10 | 0.238 ± 0.021 |
| Own neural network (NN v2 CNN, selected; mean ± std over 3 seeds) | 6.66 ± 0.01 | 0.211 ± 0.003 |

The CNN was selected on validation MAE by a rule fixed in advance; the baselines are references. Full comparison and analysis: [docs/experiments.md](docs/experiments.md).

## Repository

| Path | What |
|---|---|
| `data_pipeline/` | collection, labelling, cleaning, deduplication, train/val/test split |
| `xcommit_core/` | text preprocessing shared by training and the app |
| `ml/` | baselines, models, training, evaluation |
| `backend/` | FastAPI inference service |
| `frontend/` | React + Vite + Tailwind UI |
| `tests/` | unit tests |
| `docs/` | data report, experiments, reused components |

Rebuild the data with `python -m data_pipeline.build --version v2`. Reproducing data collection and training: [docs/data_report.md](docs/data_report.md), [docs/experiments.md](docs/experiments.md).
Third-party libraries and data sources: [docs/REUSE_DISCLOSURE.md](docs/REUSE_DISCLOSURE.md).

## Team

| Member | Area |
|---|---|
| Kim Ruslan | data collection and preparation |
| Kinzyabulatov Marat | tokenizer, neural network, training |
| Miraxmetov Timur | baselines, evaluation, experiments |
| Mejenkov Nikita | backend, packaging, deployment |
| Maxamadxo'jayev Akbarxo'ja | web interface |
| Yunusov Saidamir | testing, CI, documentation |
