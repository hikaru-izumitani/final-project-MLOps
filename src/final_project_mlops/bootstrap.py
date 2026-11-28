"""Composition root: the only module that knows which gateways implement which ports.

Settings come from environment variables, or from a .env file in the project
folder (real environment variables win; see .env.example):
    MLFLOW_TRACKING_URI   default http://127.0.0.1:8080
    DATABASE_URL          default sqlite:///predictions.db
    WARM_UP_MODELS        default true; "false" skips loading models at startup
    ARIZE_ENABLED         default true; "false" turns monitoring off
    ARIZE_API_KEY         } monitoring is off (with a warning) if either is missing
    ARIZE_SPACE_ID        }
    ARIZE_ENVIRONMENT     development (default) | staging | production
    ARIZE_QUEUE_PATH      default arize_queue.jsonl: records Arize did not accept
    BLOCK_TIMEOUT_SECONDS default 30: how long ?block=true waits for SHAP and UMAP
    CELERY_BROKER_URL, CELERY_RESULT_BACKEND, TASKS_EAGER: see celery_app.py
Per-model settings (type, threshold, labels, explainer, UMAP, Arize deployment)
come from config.MODELS.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from sqlalchemy.orm import Session, sessionmaker

from final_project_mlops.adapters.api.controller import PredictionController
from final_project_mlops.adapters.arize_gateway import ArizeGateway, NoMonitoring
from final_project_mlops.adapters.celery_gateway import CeleryTaskQueue
from final_project_mlops.adapters.db.repository import (
    SqlPredictionRepository,
    make_session_factory,
)
from final_project_mlops.adapters.mlflow_gateway import MlflowGateway
from final_project_mlops.config import MODELS
from final_project_mlops.domain.ports import PredictionMonitor, TaskQueue
from final_project_mlops.domain.services import (
    EmbeddingService,
    EnrichmentService,
    ExplainerService,
    PredictionService,
)

load_dotenv()          # .env next to pyproject.toml; never overrides real env variables
logger = logging.getLogger(__name__)
OFF = {"0", "false", "no"}


@lru_cache
def get_registry() -> MlflowGateway:     # implements ModelRegistry, Explainer, Embedder
    """One per process: loaded models and Model objects stay in memory between requests."""
    return MlflowGateway(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:8080"), MODELS)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    return make_session_factory(os.getenv("DATABASE_URL", "sqlite:///predictions.db"))


@lru_cache
def get_monitor() -> PredictionMonitor:
    """ArizeGateway if monitoring is on and configured, otherwise NoMonitoring."""
    if os.getenv("ARIZE_ENABLED", "true").lower() in OFF:
        logger.warning("Arize monitoring is disabled by ARIZE_ENABLED")
        return NoMonitoring()
    api_key, space_id = os.getenv("ARIZE_API_KEY"), os.getenv("ARIZE_SPACE_ID")
    if not api_key or not space_id:
        logger.warning("Arize monitoring is off: ARIZE_API_KEY or ARIZE_SPACE_ID is not set")
        return NoMonitoring()
    from arize import ArizeClient  # only imported when monitoring is on

    environment = os.getenv("ARIZE_ENVIRONMENT", "development")
    logger.info("Arize monitoring is on (deployment=%s)", environment)
    return ArizeGateway(
        ArizeClient(api_key=api_key),
        space_id,
        MODELS,
        environment=environment,
        queue_path=os.getenv("ARIZE_QUEUE_PATH", "arize_queue.jsonl"),
    )


def monitoring_status() -> dict[str, Any]:
    monitor = get_monitor()
    if isinstance(monitor, ArizeGateway):
        return {"arize": "on", "environment": monitor.environment, "queued": monitor.queued()}
    return {"arize": "off"}


@lru_cache
def get_task_queue() -> TaskQueue:
    return CeleryTaskQueue()


def get_controller() -> Iterator[PredictionController]:
    """API side. One DB session per request, closed when the response is sent."""
    session = get_session_factory()()
    try:
        service = PredictionService(
            registry=get_registry(),
            repository=SqlPredictionRepository(session),
            tasks=get_task_queue(),
            monitor=get_monitor(),
            wait_timeout=float(os.getenv("BLOCK_TIMEOUT_SECONDS", "30")),
        )
        yield PredictionController(service)
    finally:
        session.close()


@contextmanager
def enrichment_service() -> Iterator[EnrichmentService]:
    """Worker side (adapters/tasks.py). One DB session per task, closed afterwards.
    The gateways are the same cached objects as in the API, created once per process."""
    session = get_session_factory()()
    try:
        gateway = get_registry()     # one MlflowGateway serves ModelRegistry, Explainer, Embedder
        yield EnrichmentService(
            registry=gateway,
            repository=SqlPredictionRepository(session),
            explainer_service=ExplainerService(explainer=gateway),
            embedding_service=EmbeddingService(embedder=gateway),
            monitor=get_monitor(),
        )
    finally:
        session.close()


def warm_up() -> list[dict[str, Any]]:
    """Called once at startup by the API (main.py lifespan) and by each worker
    process (celery_app.py): load the configured models, explainers and UMAP models
    so the first request or task is as fast as the rest."""
    if os.getenv("WARM_UP_MODELS", "true").lower() in OFF:
        return []
    return get_registry().warm_up()
