import hashlib

import pandas as pd
from datasketch import MinHash, MinHashLSH

from xcommit_core.text import normalize_text
from xcommit_core.tokenizer import preprocess

NEAR_DUP_THRESHOLD = 0.8
NUM_PERM = 128
SHINGLE_SIZE = 3
MINHASH_SEED = 1


def exact_key(title: str, description: str) -> str:
    text = " ".join(normalize_text(title + "\n" + description).lower().split())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values("issue_id").reset_index(drop=True)
    keys = [exact_key(t, d) for t, d in zip(ordered["title"], ordered["description"], strict=True)]
    first_id: dict[str, str] = {}
    duplicate_of: list[str | None] = []
    for key, issue_id in zip(keys, ordered["issue_id"], strict=True):
        if key in first_id:
            duplicate_of.append(first_id[key])
        else:
            first_id[key] = issue_id
            duplicate_of.append(None)
    is_duplicate = pd.Series([value is not None for value in duplicate_of], index=ordered.index)
    kept = ordered[~is_duplicate].reset_index(drop=True)
    dropped = ordered[is_duplicate].copy()
    dropped["duplicate_of"] = [value for value in duplicate_of if value is not None]
    return kept, dropped.reset_index(drop=True)


def shingles(tokens: list[str]) -> set[str]:
    if not tokens:
        return {""}
    if len(tokens) < SHINGLE_SIZE:
        return set(tokens)
    return {" ".join(tokens[start : start + SHINGLE_SIZE]) for start in range(len(tokens) - SHINGLE_SIZE + 1)}


def minhash_of(title: str, description: str) -> MinHash:
    signature = MinHash(num_perm=NUM_PERM, seed=MINHASH_SEED)
    for shingle in shingles(preprocess(title + "\n" + description)):
        signature.update(shingle.encode("utf-8"))
    return signature


def find_root(parent: dict[str, str], item: str) -> str:
    while parent[item] != item:
        parent[item] = parent[parent[item]]
        item = parent[item]
    return item


def union(parent: dict[str, str], first: str, second: str) -> None:
    root_first, root_second = find_root(parent, first), find_root(parent, second)
    if root_first == root_second:
        return
    low, high = sorted((root_first, root_second))
    parent[high] = low


def near_duplicate_clusters(df: pd.DataFrame) -> pd.Series:
    ids = list(df["issue_id"])
    signatures = {
        issue_id: minhash_of(title, description)
        for issue_id, title, description in zip(ids, df["title"], df["description"], strict=True)
    }
    index = MinHashLSH(threshold=NEAR_DUP_THRESHOLD, num_perm=NUM_PERM)
    for issue_id in sorted(signatures):
        index.insert(issue_id, signatures[issue_id])
    parent = {issue_id: issue_id for issue_id in ids}
    for issue_id in sorted(signatures):
        for candidate in index.query(signatures[issue_id]):
            if candidate == issue_id:
                continue
            if signatures[issue_id].jaccard(signatures[candidate]) >= NEAR_DUP_THRESHOLD:
                union(parent, issue_id, candidate)
    return pd.Series([find_root(parent, issue_id) for issue_id in ids], index=df.index)


def dedup(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    kept, dropped = drop_exact_duplicates(df)
    kept = kept.copy()
    kept["cluster_id"] = near_duplicate_clusters(kept)
    sizes = kept["cluster_id"].value_counts()
    multi = sizes[sizes >= 2]
    stats = {
        "rows_in": len(df),
        "exact_dropped": len(dropped),
        "rows_out": len(kept),
        "clusters_total": int(len(sizes)),
        "clusters_multi": int(len(multi)),
        "rows_in_multi": int(multi.sum()),
        "largest_cluster": int(sizes.max()) if len(sizes) else 0,
        "rows_out_by_source": {
            str(source): int(count) for source, count in kept["source"].value_counts().sort_index().items()
        },
    }
    return kept, stats
