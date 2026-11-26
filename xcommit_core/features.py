from collections.abc import Sequence

import numpy as np

from xcommit_core.scaler import Scaler
from xcommit_core.text import CODE_BLOCK, PATH, STACK_TRACE, URL, normalize_text

ISSUE_TYPES = ("Bug", "Feature", "Improvement", "Task")
PRIORITIES = ("Critical", "High", "Medium", "Low")
SOURCES = ("mariadb", "atlassian", "apache", "unknown")
CONTINUOUS_FEATURES = (
    "title_word_count",
    "desc_word_count",
    "num_links",
    "num_code_blocks",
    "num_stack_traces",
    "num_paths",
)
BINARY_FEATURES = ("has_code_block", "has_stack_trace")
METADATA_DIM = (
    len(CONTINUOUS_FEATURES) + len(BINARY_FEATURES) + len(ISSUE_TYPES) + len(PRIORITIES) + len(SOURCES)
)
FEATURE_LAYOUT: tuple[str, ...] = (
    *CONTINUOUS_FEATURES,
    *BINARY_FEATURES,
    *(f"issue_type={value}" for value in ISSUE_TYPES),
    *(f"priority={value}" for value in PRIORITIES),
    *(f"source={value}" for value in SOURCES),
)


def raw_features(title: str, description: str) -> dict[str, float]:
    normalized_title = normalize_text(title)
    normalized_description = normalize_text(description)
    num_code_blocks = normalized_description.count(CODE_BLOCK)
    num_stack_traces = normalized_description.count(STACK_TRACE)
    return {
        "title_word_count": float(len(normalized_title.split())),
        "desc_word_count": float(len(normalized_description.split())),
        "num_links": float(normalized_description.count(URL)),
        "num_code_blocks": float(num_code_blocks),
        "num_stack_traces": float(num_stack_traces),
        "num_paths": float(normalized_description.count(PATH)),
        "has_code_block": 1.0 if num_code_blocks > 0 else 0.0,
        "has_stack_trace": 1.0 if num_stack_traces > 0 else 0.0,
    }


def continuous_matrix(rows: Sequence[dict[str, float]]) -> np.ndarray:
    values = [[row[name] for name in CONTINUOUS_FEATURES] for row in rows]
    return np.log1p(np.asarray(values, dtype=np.float64).reshape(len(rows), len(CONTINUOUS_FEATURES)))


def fit_scaler(rows: Sequence[dict[str, float]]) -> Scaler:
    return Scaler.fit(continuous_matrix(rows), list(CONTINUOUS_FEATURES))


def one_hot(value: str, categories: Sequence[str]) -> list[float]:
    if value not in categories:
        raise ValueError(f"unknown category {value!r}")
    return [1.0 if value == category else 0.0 for category in categories]


def metadata_vector(
    title: str,
    description: str,
    issue_type: str,
    priority: str,
    source: str | None,
    scaler: Scaler,
) -> np.ndarray:
    row = raw_features(title, description)
    continuous = scaler.transform(continuous_matrix([row])[0])
    binaries = [row[name] for name in BINARY_FEATURES]
    resolved_source = source if source in SOURCES else "unknown"
    tail = binaries + one_hot(issue_type, ISSUE_TYPES) + one_hot(priority, PRIORITIES)
    tail += one_hot(resolved_source, SOURCES)
    return np.concatenate([continuous, np.asarray(tail, dtype=np.float32)]).astype(np.float32)


def metadata_matrix(
    titles: Sequence[str],
    descriptions: Sequence[str],
    issue_types: Sequence[str],
    priorities: Sequence[str],
    sources: Sequence[str | None],
    scaler: Scaler,
) -> np.ndarray:
    vectors = [
        metadata_vector(title, description, issue_type, priority, source, scaler)
        for title, description, issue_type, priority, source in zip(
            titles, descriptions, issue_types, priorities, sources, strict=True
        )
    ]
    if not vectors:
        return np.zeros((0, METADATA_DIM), dtype=np.float32)
    return np.stack(vectors)
