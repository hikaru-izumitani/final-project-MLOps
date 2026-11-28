"""Background use cases: enrich a prediction that is already stored.

Run by the Celery worker (adapters/tasks.py), one call per task:
    explain   SHAP values      (ExplainerService)
    embed     UMAP coordinates (EmbeddingService)
    monitor   send the complete prediction to Arize

Idempotent: a task that is retried, or delivered twice, finds its part already
stored and does nothing, so retries are safe.
"""
from __future__ import annotations

import logging

from final_project_mlops.domain.errors import PredictionNotFound
from final_project_mlops.domain.models import Prediction
from final_project_mlops.domain.ports import (
    ModelRegistry,
    PredictionMonitor,
    PredictionRepository,
)
from final_project_mlops.domain.services.embedding_service import EmbeddingService
from final_project_mlops.domain.services.explainer_service import ExplainerService

logger = logging.getLogger(__name__)


class EnrichmentService:
    def __init__(
        self,
        registry: ModelRegistry,
        repository: PredictionRepository,
        explainer_service: ExplainerService,
        embedding_service: EmbeddingService,
        monitor: PredictionMonitor,
    ) -> None:
        self.registry = registry
        self.repository = repository
        self.explainer_service = explainer_service
        self.embedding_service = embedding_service
        self.monitor = monitor

    def explain(self, prediction_id: str) -> bool:
        """True if SHAP was computed now, False if it was already stored."""
        prediction = self._load(prediction_id)
        if prediction.shap_values:
            logger.info("SHAP for %s already stored, skipping", prediction_id)
            return False
        self.explainer_service.create_explanation(prediction)
        logger.info("shap id=%s label=%s values=%s", prediction_id,
                    prediction.shap_values[0].label, prediction.shap_values[0].shap_values)
        return self.repository.add_shap(prediction)

    def embed(self, prediction_id: str) -> bool:
        """True if the embedding was computed now, False if it was already stored."""
        prediction = self._load(prediction_id)
        if prediction.embedding_values is not None:
            logger.info("embedding for %s already stored, skipping", prediction_id)
            return False
        self.embedding_service.create_embedding(prediction)
        logger.info("embedding id=%s values=%s", prediction_id,
                    prediction.embedding_values.embeddings if prediction.embedding_values else None)
        return self.repository.add_embedding(prediction)

    def monitor_prediction(self, prediction_id: str) -> None:
        """Send the prediction to monitoring, with its SHAP values and embedding."""
        self.monitor.log_prediction(self._load(prediction_id))

    def _load(self, prediction_id: str) -> Prediction:
        prediction = self.repository.get(prediction_id)
        if prediction is None or prediction.model is None:
            raise PredictionNotFound(f"prediction {prediction_id} not found")
        # The stored row has name, version and type; labels (which class SHAP
        # explains) come from the registry, as at prediction time.
        prediction.model = self.registry.get_model(prediction.model.name, prediction.model.version)
        return prediction
