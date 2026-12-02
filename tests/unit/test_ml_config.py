from pathlib import Path

import pytest
import torch

from ml.config import TrainConfig, load_config
from ml.seed import pick_device, set_seed

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "nn_v1.yaml"


def test_load_nn_v1_config():
    config = load_config(CONFIG_PATH)
    assert config.name == "nn_v1"
    assert config.embed_dim == 128
    assert config.loss == "mse_hours"


def test_unknown_key_rejected():
    with pytest.raises(ValueError, match="bogus_key"):
        TrainConfig.from_dict({"name": "x", "bogus_key": 1})


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"name": "x", "model": "transformer"})


def test_unknown_loss_rejected():
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"name": "x", "loss": "l1"})


def test_round_trip():
    config = TrainConfig(name="x", embed_dim=64, seed=7)
    assert TrainConfig.from_dict(config.to_dict()) == config


def test_pick_device_cpu():
    assert pick_device("cpu") == torch.device("cpu")


def test_pick_device_auto_returns_device():
    assert isinstance(pick_device("auto"), torch.device)


def test_pick_device_unknown():
    with pytest.raises(ValueError):
        pick_device("bogus")


def test_set_seed_reproducible():
    set_seed(3)
    first = torch.rand(4)
    set_seed(3)
    assert torch.equal(first, torch.rand(4))


def test_nn_v2_cnn_config_loads_kernels_as_tuples():
    config = load_config(CONFIG_PATH.parent / "nn_v2_cnn.yaml")
    assert config.model == "nn_v2_cnn"
    assert config.title_kernels == (2, 3, 4)
    assert config.desc_kernels == (3, 5, 7)
    assert config.exp_id == "5"
    assert config.loss == "huber_log"


def test_nn_v1_config_keeps_log_fields():
    config = load_config(CONFIG_PATH)
    assert config.exp_id == "4"
    assert "mean-pooled" in config.what_changed


def test_nn_v2_bilstm_config_loads():
    config = load_config(CONFIG_PATH.parent / "nn_v2_bilstm.yaml")
    assert config.model == "nn_v2_bilstm"
    assert (config.lstm_hidden, config.attention_dim) == (128, 128)


def test_v2_dropout_omitted_from_dict_when_unset():
    config = load_config(CONFIG_PATH.with_name("nn_v2_cnn.yaml"))
    assert config.v2_dropout is None
    assert "v2_dropout" not in config.to_dict()


def test_v2_dropout_recorded_when_set():
    assert TrainConfig(name="x", v2_dropout=0.4).to_dict()["v2_dropout"] == 0.4


@pytest.mark.parametrize("value", [-0.1, 1.0, 1.5])
def test_v2_dropout_out_of_range_rejected(value):
    with pytest.raises(ValueError, match="v2_dropout"):
        TrainConfig(name="x", v2_dropout=value)


def test_exp5_config_hash_unchanged():
    from ml.evaluate import config_hash

    config = load_config(CONFIG_PATH.with_name("nn_v2_cnn.yaml")).to_dict()
    exp5_log_fields = {
        key: value for key, value in config.items() if key not in ("lstm_hidden", "attention_dim")
    }
    assert config_hash({**exp5_log_fields, "seed": 13}) == "e3fb3ad7abd0"
