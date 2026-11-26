import numpy as np
import pytest

from xcommit_core.features import (
    CONTINUOUS_FEATURES,
    FEATURE_LAYOUT,
    METADATA_DIM,
    fit_scaler,
    metadata_matrix,
    metadata_vector,
    raw_features,
)
from xcommit_core.scaler import Scaler


def hand_scaler() -> Scaler:
    size = len(CONTINUOUS_FEATURES)
    return Scaler(
        names=list(CONTINUOUS_FEATURES),
        mean=[0.5 * (i + 1) for i in range(size)],
        std=[1.0 + i for i in range(size)],
    )


def test_raw_features_counts():
    row = raw_features("Fix NPE", "See https://a.org and {code}x{code} at /usr/local/bin/app")
    assert row["title_word_count"] == 2
    assert row["num_links"] == 1
    assert row["num_code_blocks"] == 1
    assert row["num_paths"] == 1
    assert row["has_code_block"] == 1.0
    assert row["has_stack_trace"] == 0.0


def test_raw_features_stack_trace():
    frames = "\tat a.B.c(B.java:1)\n\tat a.B.d(B.java:2)"
    trace = "{noformat}\njava.lang.NullPointerException\n" + frames + "\n{noformat}"
    row = raw_features("Crash", trace)
    assert row["num_stack_traces"] == 1
    assert row["has_stack_trace"] == 1.0


def test_raw_features_empty_description():
    row = raw_features("Title", "")
    for name in ("desc_word_count", "num_links", "num_code_blocks", "num_stack_traces", "num_paths"):
        assert row[name] == 0
    assert row["has_code_block"] == 0.0


def test_metadata_vector_shape_and_one_hot():
    vector = metadata_vector("Fix", "text", "Task", "Low", "apache", hand_scaler())
    assert vector.shape == (METADATA_DIM,)
    assert vector.dtype == np.float32
    assert METADATA_DIM == 20
    tail = dict(zip(FEATURE_LAYOUT[8:], vector[8:].tolist(), strict=True))
    assert tail["issue_type=Task"] == 1.0
    assert tail["priority=Low"] == 1.0
    assert tail["source=apache"] == 1.0
    assert sum(tail.values()) == 3.0


@pytest.mark.parametrize("source", [None, "github"])
def test_unknown_source_slot(source):
    vector = metadata_vector("Fix", "text", "Bug", "High", source, hand_scaler())
    assert vector[FEATURE_LAYOUT.index("source=unknown")] == 1.0


def test_unknown_priority_raises():
    with pytest.raises(ValueError):
        metadata_vector("Fix", "text", "Bug", "P1", "apache", hand_scaler())


def test_unknown_issue_type_raises():
    with pytest.raises(ValueError):
        metadata_vector("Fix", "text", "Epic", "High", "apache", hand_scaler())


def test_continuous_part_matches_formula():
    scaler = hand_scaler()
    title, description = "Fix NPE", "See https://a.org and {code}x{code} at /usr/local/bin/app"
    row = raw_features(title, description)
    expected = [
        (np.log1p(row[name]) - scaler.mean[i]) / scaler.std[i] for i, name in enumerate(CONTINUOUS_FEATURES)
    ]
    vector = metadata_vector(title, description, "Bug", "High", "mariadb", scaler)
    np.testing.assert_allclose(vector[:6], expected, rtol=1e-5)


def test_metadata_matrix_shape():
    matrix = metadata_matrix(
        ["a", "b", "c"],
        ["x", "y", "z"],
        ["Bug", "Task", "Feature"],
        ["High", "Low", "Medium"],
        ["mariadb", None, "apache"],
        hand_scaler(),
    )
    assert matrix.shape == (3, 20)
    assert matrix.dtype == np.float32


def test_fit_scaler_uses_continuous_names():
    rows = [raw_features("a b", "c"), raw_features("a", "c d e")]
    assert fit_scaler(rows).names == list(CONTINUOUS_FEATURES)


def test_feature_layout():
    assert len(FEATURE_LAYOUT) == 20
    assert len(set(FEATURE_LAYOUT)) == 20
    assert FEATURE_LAYOUT[0] == "title_word_count"
