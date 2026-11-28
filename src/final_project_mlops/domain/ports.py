"""Ports: what the domain needs from the outside world, declared by the domain.

Gateways implement these (no inheritance needed); bootstrap.py plugs them in.
"""
from __future__ import annotations

from typing import Protocol

from final_project_mlops.domain.models import Model, Prediction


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
    def save(self, prediction: Prediction) -> None: ...

    def get(self, prediction_id: str) -> Prediction | None: ...


class PredictionMonitor(Protocol):
    """Model monitoring (Arize). Best effort: implementations never raise, because a
    monitoring outage must not fail a prediction. Data that cannot be sent is kept
    by the implementation for later resubmission."""

    def log_prediction(self, prediction: Prediction) -> None: ...

    def log_actual(self, prediction: Prediction) -> None: ...
