import numpy as np
import pytest

from xcommit_core.scaler import Scaler


def fitted() -> Scaler:
    return Scaler.fit(np.array([[1.0, 10.0], [3.0, 10.0]]), ["a", "b"])


def test_fit_mean_std_with_constant_column():
    scaler = fitted()
    assert scaler.mean == [2.0, 10.0]
    assert scaler.std == [1.0, 1.0]


def test_transform_two_dimensional_float32():
    out = fitted().transform(np.array([[3.0, 10.0]]))
    assert out.dtype == np.float32
    assert out.tolist() == [[1.0, 0.0]]


def test_transform_one_dimensional():
    out = fitted().transform(np.array([3.0, 10.0]))
    assert out.shape == (2,)
    assert out.tolist() == [1.0, 0.0]


def test_transform_wrong_width():
    with pytest.raises(ValueError):
        fitted().transform(np.zeros((1, 3)))


def test_fit_validation():
    with pytest.raises(ValueError):
        Scaler.fit(np.zeros((0, 2)), ["a", "b"])
    with pytest.raises(ValueError):
        Scaler.fit(np.zeros(3), ["a"])
    with pytest.raises(ValueError):
        Scaler.fit(np.zeros((2, 2)), ["a"])


def test_dict_round_trip():
    scaler = fitted()
    assert Scaler.from_dict(scaler.to_dict()) == scaler


def test_save_load_round_trip(tmp_path):
    scaler = fitted()
    path = tmp_path / "scaler.json"
    scaler.save(path)
    assert Scaler.load(path) == scaler


def test_from_dict_rejects_zero_std():
    with pytest.raises(ValueError):
        Scaler.from_dict({"names": ["a"], "mean": [0.0], "std": [0.0]})


def test_from_dict_rejects_length_mismatch():
    with pytest.raises(ValueError):
        Scaler.from_dict({"names": ["a", "b"], "mean": [0.0], "std": [1.0]})
