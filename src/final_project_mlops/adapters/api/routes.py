"""Inbound adapter: HTTP endpoints. Declares paths, status codes and dependencies only."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response, status

from final_project_mlops.adapters.api.controller import PredictionController
from final_project_mlops.adapters.api.schemas import (
    ActualRequest,
    ErrorResponse,
    ExplanationResponse,
    PredictionRequest,
    PredictionResponse,
    TaskStatusResponse,
)

from typing import Any
from final_project_mlops.bootstrap import get_controller

router = APIRouter()
Controller = Annotated[PredictionController, Depends(get_controller)]


@router.post(
    "/v1/{model_name}/version/{model_version}/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        202: {"model": PredictionResponse,
              "description": "Stored; SHAP and embedding still running"},
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    }
)
def create_prediction(
    model_name: str,
    model_version: str,
    body: PredictionRequest,
    controller: Controller,
    response: Response,
    block: Annotated[bool, Query(
        description="true: wait for SHAP and the embedding (201, complete response). "
        "false: return the label at once (202) and compute them in the background.",
    )] = True,
) -> PredictionResponse:
    result = controller.create(model_name, model_version, body, block=block)
    if not result.complete:
        response.status_code = status.HTTP_202_ACCEPTED
    return result


@router.get(
    "/predictions/{prediction_id}",
    response_model=PredictionResponse,
    responses={404: {"model": ErrorResponse}},
)
def get_prediction(prediction_id: str, controller: Controller) -> PredictionResponse:
    return controller.get(prediction_id)


@router.get(
    "/predictions/{prediction_id}/explainer",
    response_model=ExplanationResponse,
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse},
               502: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
               504: {"model": ErrorResponse}},
)
async def get_explanation(prediction_id: str, controller: Controller) -> ExplanationResponse:
    """The stored prediction plus an LLM summary, its nearest stored predictions and
    how they differ. Waits for the LLM (async: other requests are served meanwhile)."""
    return await controller.explain(prediction_id)


@router.post(
    "/predictions/{prediction_id}/actual",
    response_model=PredictionResponse,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def record_actual(prediction_id: str, body: ActualRequest, controller: Controller) -> PredictionResponse:
    """Ground truth for a stored prediction; stored and sent to Arize."""
    return controller.record_actual(prediction_id, body)


@router.get("/tasks/{task_id}", response_model=TaskStatusResponse)
def get_task_status(task_id: str, controller: Controller) -> TaskStatusResponse:
    """State of a background task. Always 200: a FAILURE is the task's result, not an
    error of this request (the error text is in "error")."""
    return controller.task_status(task_id)
