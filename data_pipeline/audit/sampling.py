from __future__ import annotations

from collections import defaultdict

import numpy as np

from ml.metrics import TIERS, tier_from_hours

MIN_HOURS = 0.25
MAX_HOURS = 80.0
SAMPLE_SEED = 2026


def _human_worklogs(record: dict) -> list[dict]:
    return [w for w in record.get("worklogs", []) if w.get("author_bot_name") is None]


def human_hours(record: dict) -> float:
    return sum(w["seconds"] for w in _human_worklogs(record)) / 3600.0


def n_loggers(record: dict) -> int:
    return len({w["author_hash"] for w in _human_worklogs(record) if w.get("author_hash") is not None})


def _tier_of(hours: float) -> str:
    return str(tier_from_hours(np.array([hours]))[0])


def _entry(record: dict, hours: float, tier: str) -> dict:
    return {
        "issue_id": record["issue_id"],
        "source": record["source"],
        "tier": tier,
        "human_hours": round(hours, 2),
        "n_worklogs": len(record.get("worklogs", [])),
        "n_loggers": n_loggers(record),
    }


def _pick(rng: np.random.Generator, candidates: list[tuple], count: int) -> list[tuple]:
    if count <= 0 or not candidates:
        return []
    count = min(count, len(candidates))
    indices = rng.choice(len(candidates), size=count, replace=False)
    return [candidates[i] for i in sorted(indices.tolist())]


def _sample_source(by_tier: dict[str, list[tuple]], per_source: int, rng: np.random.Generator) -> list[tuple]:
    total = sum(len(rows) for rows in by_tier.values())
    if total <= per_source:
        return [row for rows in by_tier.values() for row in rows]
    tiers = [tier for tier in TIERS if by_tier.get(tier)]
    quota, remainder = divmod(per_source, len(tiers))
    chosen: list[tuple] = []
    chosen_ids: set[str] = set()
    for position, tier in enumerate(tiers):
        take = quota + (1 if position < remainder else 0)
        for row in _pick(rng, by_tier[tier], take):
            chosen.append(row)
            chosen_ids.add(row[0]["issue_id"])
    shortfall = per_source - len(chosen)
    if shortfall > 0:
        leftovers = [row for tier in tiers for row in by_tier[tier] if row[0]["issue_id"] not in chosen_ids]
        chosen.extend(_pick(rng, leftovers, shortfall))
    return chosen


def draw_sample(records: list[dict], per_source: int = 100, seed: int = SAMPLE_SEED) -> list[dict]:
    grouped: dict[str, dict[str, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    for record in sorted(records, key=lambda r: r["issue_id"]):
        hours = human_hours(record)
        if MIN_HOURS <= hours <= MAX_HOURS:
            tier = _tier_of(hours)
            grouped[record["source"]][tier].append((record, hours, tier))
    rng = np.random.default_rng(seed)
    entries: list[dict] = []
    for source in sorted(grouped):
        for record, hours, tier in _sample_source(grouped[source], per_source, rng):
            entries.append(_entry(record, hours, tier))
    return sorted(entries, key=lambda e: (e["source"], e["issue_id"]))
