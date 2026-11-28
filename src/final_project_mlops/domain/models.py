"""Domain model. Standard library only: no FastAPI, SQLAlchemy, MLflow or pandas.

Field names and order follow the course's data5580_hw/models/prediction.py.
Differences on purpose:
- no to_sql / from_sql: conversion to and from the database lives in the repository
- no _model / _explainer / _embedding: the loaded MLflow objects live in the gateway
- timestamps are timezone-aware UTC (Arize and cross-machine comparisons need it)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4

REGRESSION = "REGRESSION"


def get_id() -> str:
    return uuid4().hex


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass
class Model:
    name: str
    version: str
    type: str | None = None                  # "BINARY_CLASSIFICATION" or "REGRESSION"
    threshold: float | None = None           # classification only
    updated: datetime | None = field(default_factory=utc_now)
    created: datetime | None = field(default_factory=utc_now)
    id: str = field(default_factory=get_id)
    labels: list[str] | None = None          # [below threshold, at or above], e.g.
                                             # ["paid_in_full", "charged_off"]


@dataclass
class Shap:
    """SHAP values for one class (or for the value, in regression).

    label: the class whose score is explained, e.g. "charged_off"; None for regression.
    shap_values: feature name -> contribution. For the SBA TreeExplainer the unit is
    log-odds of default, so the values rank features but do not add up to a probability.
    """

    id: str = field(default_factory=get_id)
    label: str | None = None
    shap_values: dict[str, float] = field(default_factory=dict)


@dataclass
class Embedding:
    """UMAP coordinates of one prediction's input row (the course's Embedding).

    embeddings: [x, y] or [x, y, z]; the length is the UMAP model's n_components.
    """

    id: str = field(default_factory=get_id)
    embeddings: list[float] | None = None


@dataclass
class Prediction:
    id: str = field(default_factory=get_id)
    model: Model | None = None
    features: dict[str, float | None] = field(default_factory=dict)   # None = unknown value
    score: float | None = None               # classification: P(positive class); regression: value
    threshold: float | None = None           # threshold used for THIS prediction
    label_str: str | None = None             # classification: class name
    label_numeric: int | float | None = None # regression: predicted value
    actual_str: str | None = None            # filled later by /actual
    actual_numeric: int | float | None = None
    shap_values: list[Shap] = field(default_factory=list)
    embedding_values: Embedding | None = None    # one per prediction
    updated: datetime | None = field(default_factory=utc_now)
    created: datetime | None = field(default_factory=utc_now)

    def apply_score(self, score: float) -> None:
        """Business rule: turn the model's raw output into the stored result."""
        if self.model is None:
            raise ValueError("prediction has no model")
        self.score = score
        self.updated = utc_now()
        if self.model.type == REGRESSION:
            self.label_numeric = score
            return
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"classification score must be in [0, 1], got {score}")
        if self.model.threshold is None or not self.model.labels or len(self.model.labels) != 2:
            raise ValueError(f"model {self.model.name} needs a threshold and two labels")
        below, at_or_above = self.model.labels
        self.threshold = self.model.threshold
        self.label_str = at_or_above if score >= self.model.threshold else below

    def apply_actual(self, actual: str | float) -> None:
        """Business rule: record the ground truth once it is known.

        Classification: actual is a class name from model.labels; actual_numeric is
        its index (0 = labels[0], 1 = labels[1]) so accuracy can be computed.
        Regression: actual is the true value.
        """
        if self.model is None:
            raise ValueError("prediction has no model")
        if self.model.type == REGRESSION:
            if isinstance(actual, str):
                raise ValueError(f"regression actual must be a number, got {actual!r}")
            self.actual_numeric = float(actual)
        else:
            labels = self.model.labels or []
            if actual not in labels:
                raise ValueError(f"actual must be one of {labels}, got {actual!r}")
            self.actual_str = str(actual)
            self.actual_numeric = labels.index(str(actual))
        self.updated = utc_now()


# Background work (Celery) -------------------------------------------------------
@dataclass
class TaskStatus:
    """State of one background task (the course's TaskStatus entity).

    state: PENDING (queued, or unknown id), STARTED, RETRY, SUCCESS or FAILURE.
    """

    task_id: str
    state: str
    result: str | None = None
    error: str | None = None


@dataclass
class PredictionJob:
    """A stored prediction plus the background tasks that enrich it.

    complete: True once SHAP and the embedding are stored (always True when the
    caller waited and the tasks finished in time).
    """

    prediction: Prediction
    tasks: dict[str, str] = field(default_factory=dict)   # "explanation" / "embedding" / "monitoring" -> task id
    complete: bool = False


# LLM explanation ------------------------------------------------------------------
@dataclass
class Neighbor:
    """One stored prediction close to the explained one in the model's UMAP space.

    Everything here is computed by code, not by the LLM: the LLM only puts it into words.
    distance: Euclidean distance between the UMAP coordinates (smaller = more similar;
        UMAP preserves neighbourhoods by distance). cosine_similarity is for reference.
    score_difference: neighbour score minus this prediction's score.
    feature_differences: feature -> {"this": value, "neighbor": value}, only features
        whose values differ, most influential first (by |SHAP| of this prediction).
    """

    prediction_id: str
    rank: int
    distance: float
    cosine_similarity: float | None
    score: float | None
    label: str | float | None
    actual: str | float | None = None
    score_difference: float | None = None
    feature_differences: dict[str, dict[str, float | None]] = field(default_factory=dict)
    copies: int = 1                     # stored predictions with exactly these inputs


@dataclass
class IdenticalInputs:
    """Stored predictions with exactly the same inputs as the explained one (e.g. a
    resubmitted application). They are not neighbours, since they hold no new
    information about the model, but their known outcomes are: the same inputs got the
    same score, so a known default among them matters to an analyst."""

    count: int = 0
    known_outcomes: dict[str, int] = field(default_factory=dict)   # actual -> how many


@dataclass
class Narration:
    """What the LLM wrote, after validation."""

    summary: str
    differences: list[str] = field(default_factory=list)
    model: str | None = None            # e.g. "groq:openai/gpt-oss-120b"


@dataclass
class Explanation:
    prediction: Prediction
    narration: Narration
    nearest: list[Neighbor] = field(default_factory=list)
    identical: IdenticalInputs = field(default_factory=IdenticalInputs)
    comparison: str = ""                # what was compared, or that nothing was found
