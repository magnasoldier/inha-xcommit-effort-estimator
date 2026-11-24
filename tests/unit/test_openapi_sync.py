import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "export_openapi.py"
FROZEN = REPO_ROOT / "docs" / "openapi.json"


def load_render_openapi():
    spec = importlib.util.spec_from_file_location("export_openapi", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.render_openapi


def test_frozen_contract_matches_app() -> None:
    assert load_render_openapi()() == FROZEN.read_text(encoding="utf-8")


def test_contract_shape() -> None:
    spec = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert {"/api/health", "/api/examples", "/api/predict"} <= set(spec["paths"])
    issue_type = spec["components"]["schemas"]["PredictRequest"]["properties"]["issue_type"]
    assert issue_type["enum"] == ["Bug", "Feature", "Improvement", "Task"]
