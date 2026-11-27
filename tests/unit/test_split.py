import numpy as np
import pandas as pd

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
