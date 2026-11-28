"""Prediction use case: validate -> score -> explain -> embed -> save -> log.

Depends only on the domain model, errors and ports.
"""
from __future__ import annotations

import logging

from final_project_mlops.domain.errors import InvalidFeatures, PredictionNotFound
from final_project_mlops.domain.models import Prediction
from final_project_mlops.domain.ports import ModelRegistry, PredictionRepository
from final_project_mlops.domain.services.embedding_service import EmbeddingService
from final_project_mlops.domain.services.explainer_service import ExplainerService

logger = logging.getLogger(__name__)


class PredictionService:
    def __init__(
        self,
        registry: ModelRegistry,
        repository: PredictionRepository,
        explainer_service: ExplainerService,
        embedding_service: EmbeddingService,
    ) -> None:
        self.registry = registry
        self.repository = repository
        self.explainer_service = explainer_service
        self.embedding_service = embedding_service

    def create(self, name: str, version: str, features: dict[str, float | None]) -> Prediction:
        model = self.registry.get_model(name, version)
        expected = self.registry.feature_names(model)
        missing = sorted(set(expected) - set(features))
        unknown = sorted(set(features) - set(expected))
        if missing or unknown:
            raise InvalidFeatures(f"missing features: {missing}; unknown features: {unknown}")

        prediction = Prediction(
            model=model,
            features={key: features[key] for key in expected},   # model's column order
        )
        prediction.apply_score(self.registry.score(model, prediction.features))
        # Like HW6/HW7: SHAP and UMAP are computed before saving, so if either fails
        # nothing is stored and the caller gets the ExplanationFailed/EmbeddingFailed message.
        self.explainer_service.create_explanation(prediction)
        self.embedding_service.create_embedding(prediction)
        self.repository.save(prediction)
        logger.info(
            "prediction id=%s model=%s version=%s type=%s features=%s score=%s label=%s "
            "shap=%s embedding=%s",
            prediction.id, model.name, model.version, model.type, prediction.features,
            prediction.score,
            prediction.label_str if prediction.label_str is not None else prediction.label_numeric,
            prediction.shap_values[0].shap_values if prediction.shap_values else None,
            prediction.embedding_values.embeddings if prediction.embedding_values else None,
        )
        return prediction

    def get(self, prediction_id: str) -> Prediction:
        prediction = self.repository.get(prediction_id)
        if prediction is None:
            raise PredictionNotFound(f"prediction {prediction_id} not found")
        return prediction
