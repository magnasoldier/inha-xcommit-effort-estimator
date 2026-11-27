import gzip
import json
import string

import numpy as np
import pandas as pd
import pytest

from data_pipeline.build import main
from data_pipeline.dedup import exact_key
from data_pipeline.split import SPLIT_FRACTIONS, assign_splits, read_ids, sha256_file, write_test_ids

TIERS = ["XS", "S", "M", "L", "XL"]
SOURCES = ["mariadb", "atlassian", "apache"]


def synthetic_frame(rows=2000, seed=7):
    rng = np.random.default_rng(seed)
    source = rng.choice(SOURCES, size=rows, p=[0.6, 0.25, 0.15])
    tier = rng.choice(TIERS, size=rows, p=[0.3, 0.25, 0.2, 0.15, 0.1])
    issue_ids = [f"s:{index:05d}" for index in range(rows)]
    cluster_ids = list(issue_ids)
    for index in range(0, rows - 1, 10):
        cluster_ids[index + 1] = issue_ids[index]
        source[index + 1] = source[index]
        tier[index + 1] = tier[index]
    return pd.DataFrame({"issue_id": issue_ids, "source": source, "tier": tier, "cluster_id": cluster_ids})


def test_fractions_within_three_points():
    df = synthetic_frame()
    shares = assign_splits(df).value_counts(normalize=True)
    for name, fraction in SPLIT_FRACTIONS.items():
        assert abs(shares[name] - fraction) <= 0.03


def test_no_cluster_in_two_splits():
    df = synthetic_frame()
    df["split"] = assign_splits(df)
    assert (df.groupby("cluster_id")["split"].nunique() == 1).all()


def test_every_large_stratum_in_all_splits():
    df = synthetic_frame()
    df["split"] = assign_splits(df)
    groups = df.groupby("cluster_id").agg(source=("source", "first"), tier=("tier", "first"))
    group_counts = groups.groupby(["source", "tier"]).size()
    for (source, tier), count in group_counts.items():
        if count >= 20:
            present = df[(df["source"] == source) & (df["tier"] == tier)]["split"].unique()
            assert set(present) == set(SPLIT_FRACTIONS)


def test_deterministic():
    df = synthetic_frame()
    assert list(assign_splits(df)) == list(assign_splits(df.copy()))


def test_row_order_does_not_change_assignment():
    df = synthetic_frame()
    shuffled = df.sample(frac=1.0, random_state=1)
    original = dict(zip(df["issue_id"], assign_splits(df), strict=True))
    permuted = dict(zip(shuffled["issue_id"], assign_splits(shuffled), strict=True))
    assert original == permuted


def test_test_ids_file_is_sorted_with_trailing_newline(tmp_path):
    path = tmp_path / "splits" / "test_ids.txt"
    write_test_ids(["b:2", "a:1"], path)
    assert path.read_text() == "a:1\nb:2\n"
    assert read_ids(path) == ["a:1", "b:2"]
    assert len(sha256_file(path)) == 64


RAW_SOURCES = ["mariadb", "atlassian"]
PER_SOURCE = 150
STOPWORDS = ["the", "is", "to", "when", "and", "of"]


def random_text(rng, words=30):
    letters = list(string.ascii_lowercase)
    tokens = []
    for _ in range(words):
        if rng.random() < 0.3:
            tokens.append(str(rng.choice(STOPWORDS)))
        else:
            tokens.append("".join(rng.choice(letters, size=7)))
    return " ".join(tokens)


def make_record(issue_id, title, description, hours):
    source = issue_id.split(":")[0]
    return {
        "source": source,
        "issue_id": issue_id,
        "key": issue_id.split(":")[1],
        "project": "P",
        "title": title,
        "description": description,
        "issue_type": "Bug",
        "priority": "Major",
        "status": "Closed",
        "resolution": "Fixed",
        "created": "2020-01-01T00:00:00.000+0000",
        "resolved": "2020-01-02T00:00:00.000+0000",
        "labels": [],
        "components": [],
        "n_issuelinks": 0,
        "n_subtasks": 0,
        "worklogs": [
            {
                "author_hash": "aaaaaaaaaaaa",
                "author_bot_name": None,
                "seconds": int(hours * 3600),
                "started": "2020-01-01T00:00:00.000+0000",
                "comment": "",
            }
        ],
        "worklog_total": 1,
    }


def write_raw(data_dir, records_by_source):
    for source, records in records_by_source.items():
        path = data_dir / "raw" / source / "labeled.jsonl.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")


def synthetic_raw(data_dir):
    rng = np.random.default_rng(3)
    records_by_source = {}
    for source in RAW_SOURCES:
        records = []
        for index in range(PER_SOURCE):
            hours = float(rng.choice([0.5, 1.5, 3, 6, 12, 30]))
            title = random_text(rng, 4)
            description = random_text(rng)
            records.append(make_record(f"{source}:A-{index:04d}", title, description, hours))
            records.append(make_record(f"{source}:Z-{index:04d}", title.upper(), description, hours))
        records.append(make_record(f"{source}:Z-short", "short", "tiny", 2.0))
        records_by_source[source] = records
    write_raw(data_dir, records_by_source)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    splits_dir = tmp_path_factory.mktemp("splits")
    synthetic_raw(data_dir)
    argv = ["--data-dir", str(data_dir), "--splits-dir", str(splits_dir)]
    assert main(["--version", "v2", *argv, "--init-test-ids"]) == 0
    assert main(["--version", "v1_raw", *argv]) == 0
    return data_dir, splits_dir


def read_split(data_dir, version, name):
    return pd.read_parquet(data_dir / "processed" / version / f"{name}.parquet")


def test_v2_has_contract_columns_and_exact_duplicates_removed(built):
    data_dir, _ = built
    train = read_split(data_dir, "v2", "train")
    assert list(train.columns) == [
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
    all_ids = pd.concat(read_split(data_dir, "v2", name) for name in ("train", "val", "test"))
    assert not all_ids["issue_id"].str.contains("Z-").any()
    assert len(all_ids) == PER_SOURCE * len(RAW_SOURCES)


def test_test_ids_file_matches_v2_test(built):
    data_dir, splits_dir = built
    listed = (splits_dir / "test_ids.txt").read_text().split()
    assert listed == sorted(read_split(data_dir, "v2", "test")["issue_id"])


def test_build_refuses_to_change_existing_test_ids(built, capsys):
    data_dir, splits_dir = built
    path = splits_dir / "test_ids.txt"
    original = path.read_text()
    path.write_text("mariadb:A-0000\n")
    argv = ["--version", "v2", "--data-dir", str(data_dir), "--splits-dir", str(splits_dir)]
    assert main(argv) == 2
    assert "test set is locked" in capsys.readouterr().err
    assert path.read_text() == "mariadb:A-0000\n"
    path.write_text(original)
    assert main(argv) == 0
    assert path.read_text() == original


def test_build_refuses_to_create_test_ids_without_flag(tmp_path, capsys):
    synthetic_raw(tmp_path)
    splits_dir = tmp_path / "splits"
    argv = ["--version", "v2", "--data-dir", str(tmp_path), "--splits-dir", str(splits_dir)]
    assert main(argv) == 2
    assert not (splits_dir / "test_ids.txt").exists()


def test_v1_raw_val_and_test_equal_v2(built):
    data_dir, _ = built
    for name in ("val", "test"):
        pd.testing.assert_frame_equal(read_split(data_dir, "v1_raw", name), read_split(data_dir, "v2", name))


def test_v1_raw_train_has_no_leakage(built):
    data_dir, _ = built
    train = read_split(data_dir, "v1_raw", "train")
    held_out = pd.concat([read_split(data_dir, "v2", name) for name in ("val", "test")])
    assert not set(train["issue_id"]) & set(held_out["issue_id"])
    held_keys = {exact_key(t, d) for t, d in zip(held_out["title"], held_out["description"], strict=True)}
    train_keys = {exact_key(t, d) for t, d in zip(train["title"], train["description"], strict=True)}
    assert not held_keys & train_keys
    assert (train["cluster_id"] == train["issue_id"]).all()
    assert train["issue_id"].str.contains("Z-short").any()
