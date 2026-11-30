# xCommit — Software Task Effort Estimator

Paste a software task (title + description) and get an estimate of how many hours it will take, with a confidence
range and an effort tier (XS–XL).

Team project, Artificial Intelligence course (SOC4040), Inha University in Tashkent, Fall 2026 — Team 32.

## How it works

```text
public Jira issues ──► data pipeline ──► PyTorch model ──► FastAPI ──► React UI
 (real logged hours)   (clean, dedup,    (trained from      (loads saved   (estimate,
                        split)            scratch)           model, CPU)    range, tier)
```

- **Data.** Collected by the team from public Jira trackers (MariaDB, Atlassian, Apache). The label is the work time
  that engineers actually logged on each issue; automated bot entries are removed. A small set of our own team tasks
  with recorded hours is planned as an extra evaluation set.
- **Model.** Own tokenizer and vocabulary, multi-input neural network (title, description, metadata) built and trained
  from scratch in PyTorch. The network predicts hours; the range is a split-conformal 80% interval calibrated on validation errors.
- **App.** FastAPI loads the saved model once and serves both the API and the web UI. Runs locally on CPU, no internet needed.

## Quick start

Requirements: Python 3.11 or 3.12, Node.js 22, `make`. On macOS, LightGBM needs OpenMP: `brew install libomp`.

```bash
git clone https://github.com/magnasoldier/xcommit-effort-estimator.git
cd xcommit-effort-estimator
make setup                                       # Python env + frontend build
make demo ARTIFACT_DIR=artifacts/runs/<run folder>   # open http://localhost:8000
```

A trained run folder comes from `make train` (or `python -m ml.train --config configs/nn_v1.yaml`).
`make download-model` is for once the model release is published.

## Rebuild the data

```bash
python -m data_pipeline.build --version v2
```

## Results

Held-out test set; MAE in hours, lower is better. No model has been selected yet.

| Approach | MAE (h) | Tier F1 |
|---|---|---|
| Median baseline | 7.00 | 0.064 |
| TF-IDF + Ridge | 6.53 | 0.202 |
| TF-IDF + LightGBM | 6.48 | 0.218 |
| Own neural network (NN v1, mean ± std over 3 seeds) | 7.31 ± 0.10 | 0.238 ± 0.021 |

Full comparison and analysis: [docs/experiments.md](docs/experiments.md).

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

Reproducing data collection and training: see [docs/data_report.md](docs/data_report.md) and
[docs/experiments.md](docs/experiments.md). Third-party libraries and data sources: [docs/REUSE_DISCLOSURE.md](docs/REUSE_DISCLOSURE.md).

## Team

| Member | Area |
|---|---|
| Kim Ruslan | data collection and preparation |
| Kinzyabulatov Marat | tokenizer, neural network, training |
| Miraxmetov Timur | baselines, evaluation, experiments |
| Mejenkov Nikita | backend, packaging, deployment |
| Maxamadxo'jayev Akbarxo'ja | web interface |
| Yunusov Saidamir | testing, data audit, documentation |
