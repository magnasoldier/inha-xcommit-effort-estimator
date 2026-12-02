from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

MODELS = {"nn_v1", "nn_v2_cnn", "nn_v2_bilstm"}
LOSSES = {"mse_hours", "huber_log"}
KERNEL_FIELDS = ("title_kernels", "desc_kernels")


@dataclass(frozen=True)
class TrainConfig:
    name: str
    model: str = "nn_v1"
    data_version: str = "v2"
    embed_dim: int = 128
    hidden_dim: int = 256
    dropout: float = 0.2
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 40
    patience: int = 5
    grad_clip: float = 1.0
    min_freq: int = 3
    max_vocab: int = 30000
    filters: int = 128
    title_kernels: tuple[int, ...] = (2, 3, 4)
    desc_kernels: tuple[int, ...] = (3, 5, 7)
    lstm_hidden: int = 128
    attention_dim: int = 128
    meta_hidden: int = 64
    loss: str = "mse_hours"
    seed: int = 42
    exp_id: str = "4"
    what_changed: str = "own vocab, mean-pooled embeddings, MSE on hours"
    embedding_init: str | None = None
    v2_dropout: float | None = None

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"unknown model {self.model!r}; expected one of {sorted(MODELS)}")
        if self.loss not in LOSSES:
            raise ValueError(f"unknown loss {self.loss!r}; expected one of {sorted(LOSSES)}")
        if self.v2_dropout is not None and not 0 <= self.v2_dropout < 1:
            raise ValueError(f"v2_dropout must satisfy 0 <= v2_dropout < 1, got {self.v2_dropout}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        converted = {key: tuple(value) if key in KERNEL_FIELDS else value for key, value in data.items()}
        return cls(**converted)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data["embedding_init"] is None:
            del data["embedding_init"]
        if data["v2_dropout"] is None:
            del data["v2_dropout"]
        return data


def load_config(path: Path) -> TrainConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return TrainConfig.from_dict(data)
