"""Celery tasks: the worker's entry points (inbound adapter, like routes.py is for HTTP).

Each task receives only a prediction id, reads the stored prediction, and calls the
domain (EnrichmentService). No ML or database code lives here.

    explain_prediction   SHAP values                         (CPU, a few hundred ms)
    embed_prediction     UMAP coordinates                    (CPU; first call compiles)
    monitor_prediction   send the complete record to Arize   (runs after both)

Retries: only errors that can go away on their own (MLflow or the database being
unreachable) are retried, with exponential backoff. Domain errors such as a missing
explainer fail at once: retrying cannot fix them. Retrying is safe because the
domain skips work that is already stored (idempotent).

Time limits: soft limit -> SoftTimeLimitExceeded is raised inside the task (logged,
marked FAILURE); hard limit -> the worker process running it is replaced. Both are
enforced by the prefork pool; the solo/threads pools ignore them.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy.exc import OperationalError

from final_project_mlops.celery_app import celery_app
from final_project_mlops.domain.errors import RegistryUnavailable

RETRYABLE = (RegistryUnavailable, OperationalError)
RETRY = {
    "autoretry_for": RETRYABLE,
    "retry_backoff": 2,          # 2s, 4s, 8s ...
    "retry_backoff_max": 60,
    "retry_jitter": True,
    "max_retries": 3,
}


def _service() -> Any:
    from final_project_mlops.bootstrap import enrichment_service  # composition root

    return enrichment_service()


@celery_app.task(name="predictions.explain", soft_time_limit=60, time_limit=90, **RETRY)
def explain_prediction(prediction_id: str) -> dict[str, Any]:
    with _service() as service:
        computed = service.explain(prediction_id)
    return {"prediction_id": prediction_id, "shap": "computed" if computed else "already stored"}


@celery_app.task(name="predictions.embed", soft_time_limit=120, time_limit=180, **RETRY)
def embed_prediction(prediction_id: str) -> dict[str, Any]:
    with _service() as service:
        computed = service.embed(prediction_id)
    return {"prediction_id": prediction_id, "embedding": "computed" if computed else "already stored"}


@celery_app.task(name="predictions.monitor", soft_time_limit=30, time_limit=60)
def monitor_prediction(prediction_id: str) -> dict[str, Any]:
    """Not retried: the Arize gateway never raises and keeps failed sends itself,
    so a retry could only send the same record twice."""
    with _service() as service:
        service.monitor_prediction(prediction_id)
    return {"prediction_id": prediction_id, "monitoring": "sent"}
