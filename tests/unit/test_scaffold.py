import importlib

import pytest

import xcommit_core

PACKAGES = [
    "xcommit_core",
    "data_pipeline",
    "data_pipeline.audit",
    "ml",
    "ml.models",
    "ml.baselines",
    "backend",
]


@pytest.mark.parametrize("name", PACKAGES)
def test_packages_import(name: str) -> None:
    assert importlib.import_module(name) is not None


def test_core_version() -> None:
    assert xcommit_core.__version__ == "0.1.0"
