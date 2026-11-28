# xCommit — Software Task Effort Estimator

Paste a software task (title + description) and get an estimate of how many hours it will take, with a confidence
range and an effort tier (XS–XL).

Team project for the Artificial Intelligence course (SOC4040), Inha University in Tashkent, Fall 2026 — Team 32.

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
  from scratch in PyTorch. Predicts `log(1 + hours)`; the range comes from calibrated validation errors.
- **App.** FastAPI loads the saved model once and serves both the API and the web UI. Runs locally on CPU, no internet needed.

## Quick start

Requirements: Python 3.11 or 3.12, Node.js 22, `make`. On macOS, LightGBM needs OpenMP: `brew install libomp`.

```bash
git clone https://github.com/magnasoldier/xcommit-effort-estimator.git
cd xcommit-effort-estimator
make setup            # Python env + frontend build
make download-model   # fetches the released model and checks its checksum
make demo             # open http://localhost:8000
```

## Rebuild the data

```bash
python -m data_pipeline.build --version v2
python -m data_pipeline.build --version v1_raw
```

The test set is locked by `data/splits/test_ids.txt`; a rebuild must reproduce exactly those ids.

## Results

Compared on the same held-out test set (MAE in hours, lower is better).

| Approach | MAE (h) | Tier F1 |
|---|---|---|
| Median baseline | — | — |
| TF-IDF + Ridge | — | — |
| Own neural network (final) | — | — |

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
