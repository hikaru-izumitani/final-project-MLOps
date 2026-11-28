"""Prediction use case.

    create:        validate -> score -> save -> queue SHAP + embedding (+ monitoring)
                   -> wait for them (block=True) or return at once (block=False)
    record_actual: ground truth -> save -> monitor

Scoring stays in the request (milliseconds, and the caller needs the label).
SHAP and UMAP are CPU-heavy and run in a background worker (EnrichmentService).
Depends only on the domain model, errors and ports.
"""
from __future__ import annotations

import logging

from final_project_mlops.domain.errors import (
    InvalidActual,
    InvalidFeatures,
    PredictionNotFound,
)
from final_project_mlops.domain.models import Prediction, PredictionJob, TaskStatus
from final_project_mlops.domain.ports import (
    ModelRegistry,
    PredictionMonitor,
    PredictionRepository,
    TaskQueue,
)

logger = logging.getLogger(__name__)


class PredictionService:
    def __init__(
        self,
        registry: ModelRegistry,
        repository: PredictionRepository,
        tasks: TaskQueue,
        monitor: PredictionMonitor,
        wait_timeout: float = 30.0,
    ) -> None:
        self.registry = registry
        self.repository = repository
        self.tasks = tasks
        self.monitor = monitor
        self.wait_timeout = wait_timeout

    def create(
        self, name: str, version: str, features: dict[str, float | None], block: bool = True
    ) -> PredictionJob:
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
        # Saved first: the background tasks read the prediction from the database.
        self.repository.save(prediction)
        tasks = self.tasks.enqueue_enrichment(prediction.id)
        logger.info(
            "prediction id=%s model=%s version=%s type=%s features=%s score=%s label=%s tasks=%s",
            prediction.id, model.name, model.version, model.type, prediction.features,
            prediction.score,
            prediction.label_str if prediction.label_str is not None else prediction.label_numeric,
            tasks,
        )

        job = PredictionJob(prediction=prediction, tasks=tasks)
        if block and self.tasks.wait(tasks, self.wait_timeout):
            stored = self.repository.get(prediction.id)       # now with SHAP and embedding
            job.prediction, job.complete = (stored or prediction), True
        elif block:
            logger.warning("prediction %s: tasks not finished after %.0fs, returning without them",
                           prediction.id, self.wait_timeout)
        return job

    def get(self, prediction_id: str) -> Prediction:
        prediction = self.repository.get(prediction_id)
        if prediction is None:
            raise PredictionNotFound(f"prediction {prediction_id} not found")
        return prediction

    def task_status(self, task_id: str) -> TaskStatus:
        return self.tasks.status(task_id)

    def record_actual(self, prediction_id: str, actual: str | float) -> Prediction:
        prediction = self.get(prediction_id)
        stored = prediction.model
        if stored is None:
            raise PredictionNotFound(f"prediction {prediction_id} has no model")
        # The stored row keeps name, version and type; the class names come from the
        # registry (config.MODELS), as at prediction time.
        prediction.model = self.registry.get_model(stored.name, stored.version)
        try:
            prediction.apply_actual(actual)
        except ValueError as error:
            raise InvalidActual(str(error)) from error
        self.repository.update_actual(prediction)
        logger.info(
            "actual id=%s model=%s version=%s actual=%s predicted=%s",
            prediction.id, stored.name, stored.version, actual,
            prediction.label_str if prediction.label_str is not None else prediction.label_numeric,
        )
        self.monitor.log_actual(prediction)
        return prediction
