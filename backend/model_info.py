import csv
from pathlib import Path

from backend.schemas import ExperimentRow, ModelInfoResponse, ValMetrics

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXPERIMENTS_PATH = REPO_ROOT / "experiments" / "experiment_log.csv"
METRIC_COLUMNS = ("mae_h", "mdae_h", "spearman", "tier_f1", "coverage80")


def optional_float(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    return float(value)


def load_experiments(path: Path) -> list[ExperimentRow]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            ExperimentRow(
                exp_id=row["exp_id"],
                run_id=row["run_id"],
                model=row["model"],
                data_version=row["data_version"],
                split=row["split"],
                seed=row["seed"],
                selected=row["selected"].strip() == "True",
                **{name: optional_float(row.get(name)) for name in METRIC_COLUMNS},
            )
            for row in csv.DictReader(handle)
        ]


def build_model_info(predictor: object, experiments: list[ExperimentRow]) -> ModelInfoResponse:
    config = getattr(predictor, "model_config", None)
    if config is None:
        return ModelInfoResponse(
            model_version=predictor.model_version,
            model="stub",
            run_id=None,
            data_version=None,
            preprocess_version=None,
            params=None,
            interval_level=0.8,
            val_metrics=ValMetrics(),
            experiments=experiments,
        )
    return ModelInfoResponse(
        model_version=predictor.model_version,
        model=config["model"],
        run_id=config.get("run_id"),
        data_version=config.get("data_version"),
        preprocess_version=config.get("preprocess_version"),
        params=config.get("params"),
        interval_level=config["conformal"]["level"],
        val_metrics=ValMetrics(**config.get("val_metrics", {})),
        experiments=experiments,
    )
