from __future__ import annotations

import math

from data_pipeline.audit.store import REASONS, VERDICTS


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _summarize_group(name: str, rows: list[dict]) -> dict:
    n = len(rows)
    verdict_counts = {verdict: sum(1 for r in rows if r["verdict"] == verdict) for verdict in VERDICTS}
    noisy = verdict_counts["suspicious"] + verdict_counts["wrong"]
    low, high = wilson_interval(noisy, n)
    reason_counts = {
        reason: sum(1 for r in rows if r["verdict"] != "ok" and r["reason"] == reason) for reason in REASONS
    }
    return {
        "source": name,
        "n": n,
        **verdict_counts,
        "noise_rate": round(noisy / n, 3) if n else 0.0,
        "ci_low": round(low, 3),
        "ci_high": round(high, 3),
        **{f"reason_{reason}": count for reason, count in reason_counts.items()},
    }


def summarize(rows: list[dict]) -> list[dict]:
    by_source: dict[str, list[dict]] = {}
    for row in rows:
        by_source.setdefault(row["source"], []).append(row)
    summary = [_summarize_group(source, by_source[source]) for source in sorted(by_source)]
    summary.append(_summarize_group("all", list(rows)))
    return summary


def to_markdown(summary: list[dict]) -> str:
    if not summary:
        return ""
    headers = list(summary[0])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in summary:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)
