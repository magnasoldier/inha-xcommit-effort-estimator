import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_SEED = 2026
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
TIE_ORDER = ("test", "val", "train")
PROCESSED_COLUMNS = [
    "issue_id",
    "source",
    "project",
    "title",
    "description",
    "issue_type",
    "priority",
    "hours",
    "tier",
    "created",
    "cluster_id",
    "n_worklogs",
    "n_loggers",
]


def group_table(df: pd.DataFrame) -> pd.DataFrame:
    ordered = df.sort_values("issue_id")
    sizes = ordered.groupby("cluster_id").size().rename("size")
    anchors = ordered.groupby("cluster_id").first()[["source", "tier"]]
    return anchors.join(sizes).reset_index().sort_values("cluster_id").reset_index(drop=True)


def assign_stratum(groups: pd.DataFrame, stratum_index: int) -> dict[str, str]:
    cluster_ids = list(groups["cluster_id"])
    sizes = dict(zip(groups["cluster_id"], groups["size"], strict=True))
    np.random.default_rng(SPLIT_SEED + stratum_index).shuffle(cluster_ids)
    total = sum(sizes.values())
    targets = {name: fraction * total for name, fraction in SPLIT_FRACTIONS.items()}
    assigned = dict.fromkeys(SPLIT_FRACTIONS, 0)
    result = {}
    for cluster_id in cluster_ids:
        chosen = max(TIE_ORDER, key=lambda name: targets[name] - assigned[name])
        result[cluster_id] = chosen
        assigned[chosen] += sizes[cluster_id]
    return result


def assign_splits(df: pd.DataFrame) -> pd.Series:
    groups = group_table(df)
    cluster_split: dict[str, str] = {}
    strata = sorted(groups.groupby(["source", "tier"], sort=True).groups.items())
    for stratum_index, (_, positions) in enumerate(strata):
        cluster_split.update(assign_stratum(groups.loc[positions], stratum_index))
    return df["cluster_id"].map(cluster_split)


def write_test_ids(ids, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{issue_id}\n" for issue_id in sorted(ids)), encoding="utf-8")


def read_ids(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
