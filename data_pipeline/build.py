import argparse
import sys
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from datasketch import MinHashLSH

from data_pipeline.clean import FILTERS, read_all_labeled, run_cleaning, to_row
from data_pipeline.dedup import NEAR_DUP_THRESHOLD, NUM_PERM, dedup, exact_key, minhash_of
from data_pipeline.split import (
    PROCESSED_COLUMNS,
    assign_splits,
    read_ids,
    sha256_file,
    write_test_ids,
)
from xcommit_core.tiers import TIERS, tiers_from_hours

SPLIT_NAMES = ("train", "val", "test")
V1_RAW_FILTERS = ("has_human_time", "issue_type_kept", "hours_0.25_to_80")
TEST_IDS_FILE = "test_ids.txt"
LOCK_MESSAGE = "test ids changed — the test set is locked"
EXIT_LOCKED = 2


class BuildError(Exception):
    pass


def add_tier(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["tier"] = tiers_from_hours(frame["hours"].to_numpy())
    return frame


def build_v2_frame(records: Iterable[dict]) -> tuple[pd.DataFrame, dict]:
    cleaned, _, _ = run_cleaning(records)
    deduplicated, stats = dedup(cleaned)
    tiered = add_tier(deduplicated)
    tiered["split"] = assign_splits(tiered)
    return tiered, stats


def enforce_test_lock(test_ids: Iterable[str], path: Path, init: bool) -> None:
    computed = sorted(test_ids)
    if not path.exists():
        if not init:
            raise BuildError(f"{path} does not exist; pass --init-test-ids to create it")
        write_test_ids(computed, path)
        return
    if read_ids(path) != computed:
        raise BuildError(LOCK_MESSAGE)


def split_frames(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        name: frame[frame["split"] == name][PROCESSED_COLUMNS].sort_values("issue_id").reset_index(drop=True)
        for name in SPLIT_NAMES
    }


def write_version(frames: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)


def summary_text(frames: dict[str, pd.DataFrame]) -> str:
    combined = pd.concat([frame.assign(split=name) for name, frame in frames.items()])
    by_source = pd.crosstab(combined["source"], combined["split"])[list(SPLIT_NAMES)]
    tier_counts = pd.crosstab(combined["split"], combined["tier"]).reindex(
        index=list(SPLIT_NAMES), columns=list(TIERS), fill_value=0
    )
    tier_shares = (100 * tier_counts.div(tier_counts.sum(axis=1), axis=0)).round(1)
    totals = {name: len(frame) for name, frame in frames.items()}
    return (
        f"rows per split: {totals}\n\nrows per split x source\n{by_source}\n\n"
        f"tier share per split (%)\n{tier_shares}"
    )


def build_v2(data_dir: Path, splits_dir: Path, init: bool) -> str:
    records = list(read_all_labeled(data_dir))
    frame, stats = build_v2_frame(records)
    test_ids = frame.loc[frame["split"] == "test", "issue_id"]
    test_ids_path = splits_dir / TEST_IDS_FILE
    enforce_test_lock(test_ids, test_ids_path, init)
    frames = split_frames(frame)
    out_dir = data_dir / "processed" / "v2"
    write_version(frames, out_dir)
    write_test_ids(frames["val"]["issue_id"], out_dir / "val_ids.txt")
    return "\n".join(
        [
            f"dedup stats: {stats}",
            summary_text(frames),
            f"test_ids sha256: {sha256_file(test_ids_path)}",
        ]
    )


def minimal_cleaning(records: Iterable[dict]) -> pd.DataFrame:
    rows = sorted((to_row(record) for record in records), key=lambda row: row["issue_id"])
    for name, predicate in FILTERS:
        if name in V1_RAW_FILTERS:
            rows = [row for row in rows if predicate(row)]
    return add_tier(pd.DataFrame(rows))


def leakage_reasons(candidates: pd.DataFrame, held_out: pd.DataFrame) -> pd.Series:
    held_ids = set(held_out["issue_id"])
    held_keys = {
        exact_key(title, description)
        for title, description in zip(held_out["title"], held_out["description"], strict=True)
    }
    held_signatures = {
        issue_id: minhash_of(title, description)
        for issue_id, title, description in zip(
            held_out["issue_id"], held_out["title"], held_out["description"], strict=True
        )
    }
    index = MinHashLSH(threshold=NEAR_DUP_THRESHOLD, num_perm=NUM_PERM)
    for issue_id in sorted(held_signatures):
        index.insert(issue_id, held_signatures[issue_id])
    reasons = []
    for issue_id, title, description in zip(
        candidates["issue_id"], candidates["title"], candidates["description"], strict=True
    ):
        if issue_id in held_ids:
            reasons.append("issue_id")
        elif exact_key(title, description) in held_keys:
            reasons.append("exact_key")
        else:
            signature = minhash_of(title, description)
            near = any(
                signature.jaccard(held_signatures[candidate]) >= NEAR_DUP_THRESHOLD
                for candidate in index.query(signature)
            )
            reasons.append("near_duplicate" if near else "")
    return pd.Series(reasons, index=candidates.index)


def build_v1_raw(data_dir: Path) -> str:
    v2_dir = data_dir / "processed" / "v2"
    val_path, test_path = v2_dir / "val.parquet", v2_dir / "test.parquet"
    if not val_path.exists() or not test_path.exists():
        raise BuildError("v2 must be built before v1_raw")
    val, test = pd.read_parquet(val_path), pd.read_parquet(test_path)
    held_out = pd.concat([val, test], ignore_index=True)
    minimal = minimal_cleaning(read_all_labeled(data_dir))
    reasons = leakage_reasons(minimal, held_out)
    train = minimal[reasons == ""].copy()
    train["cluster_id"] = train["issue_id"]
    frames = {
        "train": train[PROCESSED_COLUMNS].sort_values("issue_id").reset_index(drop=True),
        "val": val[PROCESSED_COLUMNS],
        "test": test[PROCESSED_COLUMNS],
    }
    write_version(frames, data_dir / "processed" / "v1_raw")
    removed = reasons[reasons != ""].value_counts().to_dict()
    return "\n".join(
        [
            f"minimal rows: {len(minimal)}; removed from train as leakage: {removed}",
            summary_text(frames),
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="data_pipeline.build")
    parser.add_argument("--version", required=True, choices=["v2", "v1_raw"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--init-test-ids", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.version == "v2":
            report = build_v2(args.data_dir, args.splits_dir, args.init_test_ids)
        else:
            report = build_v1_raw(args.data_dir)
    except BuildError as error:
        print(str(error), file=sys.stderr)
        return EXIT_LOCKED
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
