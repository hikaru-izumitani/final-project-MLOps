"""Composition root: the only module that knows which gateways implement which ports.

Settings come from environment variables:
    MLFLOW_TRACKING_URI   default http://127.0.0.1:8080
    DATABASE_URL          default sqlite:///predictions.db
Per-model settings (type, threshold, labels) come from config.MODELS.
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy.orm import Session, sessionmaker

from final_project_mlops.adapters.api.controller import PredictionController
from final_project_mlops.adapters.db.repository import (
    SqlPredictionRepository,
    make_session_factory,
)
from final_project_mlops.adapters.mlflow_gateway import MlflowGateway
from final_project_mlops.config import MODELS
from final_project_mlops.domain.services import PredictionService


@lru_cache
def get_registry() -> MlflowGateway:         # gateway that implements the ModelRegistry port
    """One per process: loaded models and Model objects stay in memory between requests."""
    return MlflowGateway(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:8080"), MODELS)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    return make_session_factory(os.getenv("DATABASE_URL", "sqlite:///predictions.db"))


def get_controller() -> Iterator[PredictionController]:
    """One DB session per request, closed when the response is sent."""
    session = get_session_factory()()
    try:
        service = PredictionService(
            registry=get_registry(),
            repository=SqlPredictionRepository(session),
        )
        yield PredictionController(service)
    finally:
        session.close()
