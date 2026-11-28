"""Inbound adapter: HTTP request and response shapes (Pydantic)."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from final_project_mlops.domain.models import Prediction, PredictionJob, TaskStatus

EXAMPLE_FEATURES: dict[str, Any] = {
    "no_emp": 4.0,
    "new_business": 1.0,
    "create_job": 0.0,
    "retained_job": 0.0,
    "is_franchise": 0.0,
    "urban_rural": 1.0,
    "rev_line_cr": 0.0,
    "low_doc": 1.0,
    "gross_approved": 60000.0,
    "sba_share": 0.8,
    "same_state_bank": 0.0,
    "naics_sector": 45.0,
}


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {"features": dict(EXAMPLE_FEATURES)}},
    )

    features: dict[str, float | None] = Field(
        description="Feature name -> value. null means unknown. Names must match the model.",
    )


class ActualRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {"actual": "charged_off"}})

    actual: str | float = Field(
        description="Ground truth. Classification: a class name, e.g. 'paid_in_full' or "
        "'charged_off'. Regression: the true value.",
    )


class PredictionResponse(BaseModel):
    """Same field names as the domain Prediction (and the course's to_dict)."""

    id: str
    model_name: str
    model_version: str
    model_type: str | None
    score: float = Field(description="Classification: P(charged off). Regression: predicted value.")
    threshold: float | None = Field(description="Threshold used for this prediction.")
    label: str | float | None = Field(
        description="The result, as in the course API: label_str for classification, "
        "label_numeric for regression.",
    )
    label_str: str | None = Field(description="Classification: 'paid_in_full' or 'charged_off'.")
    label_numeric: float | None = Field(description="Regression only.")
    actual_str: str | None
    actual_numeric: float | None
    shap_values: dict[str, float] | None = Field(
        description="Feature -> SHAP contribution to the prediction. For sba-default the "
        "unit is log-odds of 'charged_off': positive raises the risk, negative lowers it.",
    )
    embeddings: dict[str, str | float] | None = Field(
        description="UMAP coordinates of the input row, as in the course: "
        "{'kind': 'inputs', 'x': ..., 'y': ..., 'z': ...} ('z' only for a 3-D UMAP).",
    )
    features: dict[str, float | None]
    created: datetime | None
    updated: datetime | None
    tasks: dict[str, str] | None = Field(
        default=None,
        description="Background task ids by role (explanation, embedding, monitoring); "
        "poll GET /tasks/{task_id}. Only in the response to a new prediction.",
    )
    complete: bool | None = Field(
        default=None,
        description="True when SHAP values and the embedding are included. False with "
        "block=false (or when waiting timed out): read GET /predictions/{id} later.",
    )

    @classmethod
    def from_job(cls, job: PredictionJob) -> PredictionResponse:
        return cls.from_domain(job.prediction).model_copy(
            update={"tasks": job.tasks, "complete": job.complete})

    @classmethod
    def from_domain(cls, p: Prediction) -> PredictionResponse:       # dataclass -> Pydantic
        if p.model is None or p.score is None:
            raise ValueError("prediction has not been scored")
        return cls(
            id=p.id,
            model_name=p.model.name,
            model_version=p.model.version,
            model_type=p.model.type,
            score=p.score,
            threshold=p.threshold,
            label=p.label_str if p.label_str is not None else p.label_numeric,
            label_str=p.label_str,
            label_numeric=p.label_numeric,
            actual_str=p.actual_str,
            actual_numeric=p.actual_numeric,
            # flatten like the course's to_dict(): the first (positive-class) Shap
            shap_values=p.shap_values[0].shap_values if p.shap_values else None,
            embeddings=_embeddings(p),
            features=p.features,
            created=p.created,
            updated=p.updated,
        )


AXES = ("x", "y", "z")


def _embeddings(p: Prediction) -> dict[str, str | float] | None:
    """[x, y, z] -> {"kind": "inputs", "x": ..., "y": ..., "z": ...}, like the course's to_dict()."""
    if p.embedding_values is None or not p.embedding_values.embeddings:
        return None
    axes = dict(zip(AXES, p.embedding_values.embeddings, strict=False))
    return {"kind": "inputs", **axes}



class TaskStatusResponse(BaseModel):
    task_id: str
    state: str = Field(description="PENDING (queued, or unknown id), STARTED, RETRY, SUCCESS or FAILURE")
    result: str | None = None
    error: str | None = None

    @classmethod
    def from_domain(cls, status: TaskStatus) -> TaskStatusResponse:
        return cls(task_id=status.task_id, state=status.state, result=status.result, error=status.error)


class ErrorResponse(BaseModel):
    error: str
