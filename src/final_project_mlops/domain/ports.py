"""Ports: what the domain needs from the outside world, declared by the domain.

Gateways implement these (no inheritance needed); bootstrap.py plugs them in.
"""
from __future__ import annotations

from typing import Any, Protocol

from final_project_mlops.domain.models import Model, Narration, Prediction, TaskStatus


class ModelRegistry(Protocol):
    def get_model(self, name: str, version: str) -> Model:
        """The registered model, created once and reused. Raises ModelNotFound."""
        ...

    def feature_names(self, model: Model) -> list[str]:
        """Feature names the model expects, in order."""
        ...

    def score(self, model: Model, features: dict[str, float | None]) -> float:
        """Raw model output for one row: P(positive class) or a regression value.
        Raises RegistryUnavailable."""
        ...


class Explainer(Protocol):
    def explain(self, model: Model, features: dict[str, float | None]) -> dict[str, float]:
        """SHAP value per feature for one row. Raises ExplanationFailed."""
        ...


class Embedder(Protocol):
    def embed(self, model: Model, features: dict[str, float | None]) -> list[float]:
        """UMAP coordinates of one row, e.g. [x, y, z]. Raises EmbeddingFailed."""
        ...


class PredictionRepository(Protocol):
    def save(self, prediction: Prediction) -> None:
        """Insert a new prediction (with whatever SHAP / embedding it already has)."""
        ...

    def get(self, prediction_id: str) -> Prediction | None: ...

    # Background tasks write only their own part, so two tasks working on the same
    # prediction at the same time never overwrite each other.
    def add_shap(self, prediction: Prediction) -> bool:
        """Store prediction.shap_values unless SHAP is already stored. True if written."""
        ...

    def add_embedding(self, prediction: Prediction) -> bool:
        """Store prediction.embedding_values unless one is already stored. True if written."""
        ...

    def update_actual(self, prediction: Prediction) -> None:
        """Store actual_str / actual_numeric only."""
        ...

    def with_embeddings(self, model_name: str, model_version: str, exclude_id: str) -> list[Prediction]:
        """Stored predictions of this model version that have an embedding (the
        candidates for nearest neighbours), without the one being explained."""
        ...


class PredictionMonitor(Protocol):
    """Model monitoring (Arize). Best effort: implementations never raise, because a
    monitoring outage must not fail a prediction. Data that cannot be sent is kept
    by the implementation for later resubmission."""

    def log_prediction(self, prediction: Prediction) -> None: ...

    def log_actual(self, prediction: Prediction) -> None: ...


class TaskQueue(Protocol):
    """Background work (Celery + Redis): SHAP, embedding and monitoring of a stored
    prediction run outside the HTTP request."""

    def enqueue_enrichment(self, prediction_id: str) -> dict[str, str]:
        """Queue SHAP and the embedding, then monitoring once both are done.
        Returns task ids by role. Raises TaskQueueUnavailable."""
        ...

    def wait(self, tasks: dict[str, str], timeout: float) -> bool:
        """Wait for SHAP and the embedding. False if they are not done in time;
        re-raises the task's error (e.g. ExplanationFailed) if one failed."""
        ...

    def status(self, task_id: str) -> TaskStatus: ...


class Narrator(Protocol):
    """LLM that turns already computed facts into readable text (Groq).

    Receives only the grounded context built by SummaryService (numbers, feature
    names, SHAP values): no free text from users. Raises NarratorUnavailable,
    NarratorTimeout or NarratorFailed."""

    async def narrate(self, context: dict[str, Any]) -> Narration: ...
