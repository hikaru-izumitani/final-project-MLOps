"""Inbound adapter: HTTP endpoints. Declares paths, status codes and dependencies only."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from final_project_mlops.adapters.api.controller import PredictionController
from final_project_mlops.adapters.api.schemas import (
    ActualRequest,
    ErrorResponse,
    PredictionRequest,
    PredictionResponse,
)
from final_project_mlops.bootstrap import get_controller

router = APIRouter()
Controller = Annotated[PredictionController, Depends(get_controller)]


@router.post(
    "/v1/{model_name}/version/{model_version}/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_201_CREATED,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def create_prediction(
    model_name: str, model_version: str, body: PredictionRequest, controller: Controller
) -> PredictionResponse:
    return controller.create(model_name, model_version, body)


@router.get(
    "/predictions/{prediction_id}",
    response_model=PredictionResponse,
    responses={404: {"model": ErrorResponse}},
)
def get_prediction(prediction_id: str, controller: Controller) -> PredictionResponse:
    return controller.get(prediction_id)


@router.post(
    "/predictions/{prediction_id}/actual",
    response_model=PredictionResponse,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def record_actual(prediction_id: str, body: ActualRequest, controller: Controller) -> PredictionResponse:
    """Ground truth for a stored prediction; stored and sent to Arize."""
    return controller.record_actual(prediction_id, body)
