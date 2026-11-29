import html
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

IssueType = Literal["Bug", "Feature", "Improvement", "Task"]
Priority = Literal["Critical", "High", "Medium", "Low"]
EffortTier = Literal["XS", "S", "M", "L", "XL"]

_SCRIPT_OR_STYLE = re.compile(r"<(script|style)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_TAG = re.compile(r"<[^>]+>")


def strip_html(text: str) -> str:
    without_blocks = _SCRIPT_OR_STYLE.sub(" ", text)
    without_tags = _TAG.sub(" ", without_blocks)
    return html.unescape(without_tags).strip()


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=3, max_length=200)
    description: str = Field(default="", max_length=20000)
    issue_type: IssueType
    priority: Priority = "Medium"

    @field_validator("title", "description", mode="before")
    @classmethod
    def _strip_markup(cls, value: object) -> object:
        if isinstance(value, str):
            return strip_html(value)
        return value


class ExtractedSignals(BaseModel):
    has_code_block: bool
    has_stack_trace: bool
    desc_word_count: int
    num_links: int


class PredictResponse(BaseModel):
    predicted_hours: float
    range_low: float
    range_high: float
    interval_level: float
    effort_tier: EffortTier
    oov_ratio: float
    confidence_warning: str | None
    extracted_signals: ExtractedSignals
    model_version: str
    inference_ms: float


class ExamplePreset(BaseModel):
    id: str
    label: str
    title: str
    description: str
    issue_type: IssueType
    priority: Priority


class ExamplesResponse(BaseModel):
    examples: list[ExamplePreset]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model_version: str


class ValMetrics(BaseModel):
    mae_h: float | None = None
    mdae_h: float | None = None
    rmse_h: float | None = None
    mae_log: float | None = None
    spearman: float | None = None
    tier_f1: float | None = None
    tier_acc: float | None = None
    coverage80: float | None = None
    width80: float | None = None


class ExperimentRow(BaseModel):
    exp_id: str
    run_id: str
    model: str
    data_version: str
    split: str
    seed: str
    mae_h: float | None
    mdae_h: float | None
    spearman: float | None
    tier_f1: float | None
    coverage80: float | None
    selected: bool


class ModelInfoResponse(BaseModel):
    model_version: str
    model: str
    run_id: str | None
    data_version: str | None
    preprocess_version: str | None
    params: int | None
    interval_level: float
    val_metrics: ValMetrics
    experiments: list[ExperimentRow]
