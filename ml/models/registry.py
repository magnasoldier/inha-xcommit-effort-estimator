from typing import Any

from torch import nn

from ml.models.nn_v1 import NNv1
from ml.models.nn_v2 import NNv2BiLSTM, NNv2CNN

MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "nn_v1": NNv1,
    "nn_v2_cnn": NNv2CNN,
    "nn_v2_bilstm": NNv2BiLSTM,
}
KERNEL_ARGUMENTS = ("title_kernels", "desc_kernels")


def build_model(name: str, arch: dict[str, Any]) -> nn.Module:
    if name not in MODEL_CLASSES:
        raise ValueError(f"unknown model {name!r}; expected one of {sorted(MODEL_CLASSES)}")
    arguments = {key: tuple(value) if key in KERNEL_ARGUMENTS else value for key, value in arch.items()}
    return MODEL_CLASSES[name](**arguments)
