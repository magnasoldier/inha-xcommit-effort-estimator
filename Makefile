PYTHON ?= $(shell command -v python3.11 2>/dev/null || command -v python3.12 2>/dev/null)
VENV := .venv
PY := $(VENV)/bin/python
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu
CONFIG ?= configs/nn_v2_cnn.yaml
MODEL_TAG ?= model-v1.0
ARTIFACT_DIR ?= artifacts/release
PORT ?= 8000

.PHONY: help setup lint format test train eval download-model demo openapi dev-api

.DEFAULT_GOAL := help

help:
	@echo "make setup           create .venv and install all extras (CPU torch), build frontend if present"
	@echo "make lint            ruff check and format check"
	@echo "make format          ruff format and autofix"
	@echo "make test            run the test suite"
	@echo "make train           train a model: CONFIG=configs/nn_v2_cnn.yaml"
	@echo "make eval            evaluate a run: ARGS=..."
	@echo "make download-model  download released model artifacts: MODEL_TAG=model-v1.0"
	@echo "make demo            start the demo (UI + model) on PORT (default 8000): ARTIFACT_DIR=<run folder>"
	@echo "make openapi         regenerate docs/openapi.json"
	@echo "make dev-api         start the API with reload and dev CORS on PORT (default 8000)"

$(VENV)/bin/python:
	@if [ -z "$(PYTHON)" ]; then echo "Python 3.11 or 3.12 is required"; exit 1; fi
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip

setup: $(VENV)/bin/python
	$(PY) -m pip install -e ".[data,ml,serve,dev]" --extra-index-url $(TORCH_INDEX)
	if [ -f frontend/package.json ]; then npm --prefix frontend ci && npm --prefix frontend run build; fi

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

test:
	$(PY) -m pytest

train:
	$(PY) -m ml.train --config $(CONFIG)

eval:
	$(PY) -m ml.evaluate $(ARGS)

download-model:
	$(PY) scripts/download_artifacts.py --tag $(MODEL_TAG)

demo:
	@if [ ! -x $(PY) ] || [ ! -d frontend/node_modules ]; then \
		echo "Run \`make setup\` first (Python env and frontend packages are missing)."; exit 1; fi
	@if [ ! -f "$(ARTIFACT_DIR)/model_config.json" ]; then \
		echo "No model in $(ARTIFACT_DIR): pass ARTIFACT_DIR=<run folder> or run \`make download-model\`."; exit 1; fi
	@$(PY) scripts/check_port.py $(PORT)
	@if [ ! -f frontend/dist/index.html ]; then npm --prefix frontend run build; fi
	XCOMMIT_ARTIFACT_DIR=$(ARTIFACT_DIR) $(PY) -m uvicorn --factory backend.app:create_demo_app_or_exit --host 127.0.0.1 --port $(PORT)

openapi:
	$(PY) scripts/export_openapi.py

dev-api:
	@$(PY) scripts/check_port.py $(PORT)
	XCOMMIT_DEV_CORS=1 $(PY) -m uvicorn backend.app:app --reload --host 127.0.0.1 --port $(PORT)
