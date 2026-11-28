"""Inbound adapter: translate between HTTP shapes (Pydantic) and the domain.

Knows neither HTTP status codes nor the database.
"""
from __future__ import annotations

from final_project_mlops.adapters.api.schemas import (
    ActualRequest,
    ExplanationResponse,
    PredictionRequest,
    PredictionResponse,
    TaskStatusResponse,
)
from final_project_mlops.domain.services import PredictionService, SummaryService


class PredictionController:
    def __init__(self, service: PredictionService, summaries: SummaryService | None = None) -> None:
        self.service = service
        self.summaries = summaries

    def create(self, name: str, version: str, request: PredictionRequest,
               block: bool = True) -> PredictionResponse:
        job = self.service.create(name, version, dict(request.features), block=block)
        return PredictionResponse.from_job(job)

    def get(self, prediction_id: str) -> PredictionResponse:
        return PredictionResponse.from_domain(self.service.get(prediction_id))

    def record_actual(self, prediction_id: str, request: ActualRequest) -> PredictionResponse:
        return PredictionResponse.from_domain(self.service.record_actual(prediction_id, request.actual))

    def task_status(self, task_id: str) -> TaskStatusResponse:
        return TaskStatusResponse.from_domain(self.service.task_status(task_id))

    async def explain(self, prediction_id: str) -> ExplanationResponse:
        if self.summaries is None:
            raise RuntimeError("PredictionController was built without a SummaryService")
        return ExplanationResponse.from_explanation(await self.summaries.explain(prediction_id))
