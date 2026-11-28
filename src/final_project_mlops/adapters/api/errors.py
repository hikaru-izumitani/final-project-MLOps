"""Domain error -> HTTP status, in one place."""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from final_project_mlops.domain.errors import (
    EmbeddingFailed,
    ExplanationFailed,
    InvalidActual,
    InvalidFeatures,
    ModelNotFound,
    NarratorFailed,
    NarratorTimeout,
    NarratorUnavailable,
    PredictionNotFound,
    PredictionNotReady,
    RegistryUnavailable,
    TaskFailed,
    TaskQueueUnavailable,
)

logger = logging.getLogger(__name__)

STATUS_BY_ERROR: dict[type[Exception], int] = {
    ModelNotFound: 404,
    PredictionNotFound: 404,
    InvalidFeatures: 422,
    InvalidActual: 422,
    RegistryUnavailable: 503,
    ExplanationFailed: 500,
    EmbeddingFailed: 500,
    TaskFailed: 500,
    TaskQueueUnavailable: 503,
    PredictionNotReady: 409,
    NarratorUnavailable: 503,
    NarratorTimeout: 504,
    NarratorFailed: 502,
}


def install_error_handlers(app: FastAPI) -> None:
    for error_type, status in STATUS_BY_ERROR.items():
        app.add_exception_handler(error_type, _handler(status))

    @app.exception_handler(RequestValidationError)
    async def log_validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
        """Malformed body (Pydantic): log it, then answer exactly as FastAPI normally does."""
        logger.warning("%s %s -> 422: %s", request.method, request.url.path, error.errors())
        return await request_validation_exception_handler(request, error)


def _handler(status: int):
    async def handle(request: Request, error: Exception) -> JSONResponse:
        logger.warning("%s %s -> %d: %s", request.method, request.url.path, status, error)
        return JSONResponse(status_code=status, content={"error": str(error)})

    return handle
