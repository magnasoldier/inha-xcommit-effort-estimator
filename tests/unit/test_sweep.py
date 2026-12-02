from pathlib import Path

from ml.config import TrainConfig
from ml.sweep import (
    CHOICES,
    LR_RANGE,
    RESULT_COLUMNS,
    SWEEP_EXP_ID,
    WEIGHT_DECAY_RANGE,
    append_row,
    build_config,
    params_to_row,
    pending_indices,
    read_rows,
    row_to_params,
    sample_space,
    summarise,
    top_configs,
)

BASE = TrainConfig(name="nn_v2_cnn", model="nn_v2_cnn", loss="huber_log")


def test_sampler_is_deterministic() -> None:
    assert sample_space(30, 2026) == sample_space(30, 2026)
    assert sample_space(30, 2026) != sample_space(30, 7)


def test_sampler_stays_within_space() -> None:
    space = sample_space(200, 2026)
    assert len(space) == 200
    for params in space:
        assert LR_RANGE[0] <= params["lr"] <= LR_RANGE[1]
        assert WEIGHT_DECAY_RANGE[0] <= params["weight_decay"] <= WEIGHT_DECAY_RANGE[1]
        for name, options in CHOICES.items():
            assert params[name] in options


def test_configs_are_valid_and_carry_v2_dropout() -> None:
    for k, params in enumerate(sample_space(30, 2026), start=1):
        config = build_config(BASE, params, k, 13, f"sweep {k}/30: {summarise(params)}")
        assert isinstance(config, TrainConfig)
        assert config.v2_dropout == params["v2_dropout"]
        assert config.exp_id == SWEEP_EXP_ID
        assert config.seed == 13
        assert config.max_epochs == BASE.max_epochs
        assert config.title_kernels == params["title_kernels"]
        assert "v2_dropout" in config.to_dict()


def test_params_round_trip_through_csv_row() -> None:
    for params in sample_space(30, 2026):
        assert row_to_params({key: str(value) for key, value in params_to_row(params).items()}) == params


def test_resume_skips_existing_k(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    for k in (1, 2, 4):
        row = {column: "0" for column in RESULT_COLUMNS}
        row["k"] = str(k)
        append_row(path, RESULT_COLUMNS, row)
    assert pending_indices(5, read_rows(path)) == [3, 5]
    assert pending_indices(5, []) == [1, 2, 3, 4, 5]


def test_top_k_orders_by_val_mae_then_k() -> None:
    rows = [
        {"k": "1", "val_mae_h": "7.0"},
        {"k": "2", "val_mae_h": "6.9"},
        {"k": "3", "val_mae_h": "6.9"},
        {"k": "4", "val_mae_h": "6.95"},
        {"k": "5", "val_mae_h": "7.5"},
    ]
    assert [row["k"] for row in top_configs(rows, 3)] == ["2", "3", "4"]
