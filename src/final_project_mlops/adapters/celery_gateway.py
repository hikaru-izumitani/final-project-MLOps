"""Gateway to Celery + Redis (outbound adapter): implements the TaskQueue port.

    enqueue_enrichment  chord( [explain, embed] ) -> monitor
                        SHAP and the embedding run in parallel; monitoring starts only
                        when both succeeded, so Arize always gets the complete record.
    wait                block until SHAP and the embedding are done (or time out)
    status              PENDING / STARTED / RETRY / SUCCESS / FAILURE of one task

Task ids are derived from the prediction id ("<prediction_id>-explanation", ...), so
a caller can find a prediction's tasks without storing anything extra.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from celery import chord, group
from celery.exceptions import TimeoutError as CeleryTimeout
from celery.result import AsyncResult
from kombu.exceptions import OperationalError as BrokerError
from redis.exceptions import RedisError

from final_project_mlops.adapters.tasks import (
    embed_prediction,
    explain_prediction,
    monitor_prediction,
)
from final_project_mlops.celery_app import celery_app
from final_project_mlops.domain import errors
from final_project_mlops.domain.errors import TaskFailed, TaskQueueUnavailable
from final_project_mlops.domain.models import TaskStatus

logger = logging.getLogger(__name__)
WAITED = ("explanation", "embedding")       # monitoring is not waited for
DOMAIN_ERRORS = tuple(
    value for value in vars(errors).values() if isinstance(value, type) and issubclass(value, Exception)
)
CONNECTION_ERRORS = (BrokerError, RedisError, OSError)


def is_connection_problem(error: BaseException | None) -> bool:
    """True if Redis (broker or result backend) could not be reached. Celery sometimes
    wraps the connection error, e.g. in RuntimeError("Retry limit exceeded while trying
    to reconnect to the Celery result store backend"), so follow the cause chain."""
    seen = 0
    while error is not None and seen < 10:
        if isinstance(error, CONNECTION_ERRORS):
            return True
        error, seen = error.__cause__ or error.__context__, seen + 1
    return False


class CeleryTaskQueue:
    def __init__(self, app: Any = celery_app) -> None:
        self.app = app

    def enqueue_enrichment(self, prediction_id: str) -> dict[str, str]:
        tasks = {role: f"{prediction_id}-{role}" for role in (*WAITED, "monitoring")}
        header = group(
            explain_prediction.si(prediction_id).set(task_id=tasks["explanation"]),
            embed_prediction.si(prediction_id).set(task_id=tasks["embedding"]),
        )
        try:
            chord(header)(monitor_prediction.si(prediction_id).set(task_id=tasks["monitoring"]))
        except Exception as error:
            if not is_connection_problem(error):
                raise
            raise TaskQueueUnavailable(
                f"prediction {prediction_id} was saved, but its background tasks could not be "
                f"queued (is Redis running at {self.app.conf.broker_url}?): {_reason(error)}"
            ) from error
        return tasks

    def wait(self, tasks: dict[str, str], timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        for role in WAITED:
            result = AsyncResult(tasks[role], app=self.app)
            try:
                result.get(timeout=max(deadline - time.monotonic(), 0.01), propagate=True)
            except CeleryTimeout:
                return False
            except DOMAIN_ERRORS:
                raise                      # e.g. ExplanationFailed -> same HTTP error as before
            except Exception as error:
                if is_connection_problem(error):
                    raise self._unavailable(error) from error
                raise TaskFailed(f"{role} task {tasks[role]} failed: {type(error).__name__}: {error}") from error
        return True

    def status(self, task_id: str) -> TaskStatus:
        result = AsyncResult(task_id, app=self.app)
        try:
            state = result.state
        except Exception as error:
            if is_connection_problem(error):
                raise self._unavailable(error) from error
            raise
        status = TaskStatus(task_id=task_id, state=state)
        if state == "SUCCESS":
            status.result = str(result.result)
        elif state in ("FAILURE", "RETRY"):
            status.error = f"{type(result.result).__name__}: {result.result}"
        return status


    def _unavailable(self, error: BaseException) -> TaskQueueUnavailable:
        return TaskQueueUnavailable(
            f"task states could not be read (is Redis running at {self.app.conf.result_backend}?): "
            f"{_reason(error)}"
        )


def _reason(error: BaseException) -> str:
    """The underlying connection error, not Celery's wrapper text."""
    seen = 0
    current: BaseException | None = error
    while current is not None and seen < 10:
        if isinstance(current, CONNECTION_ERRORS):
            return f"{type(current).__name__}: {current}"
        current, seen = current.__cause__ or current.__context__, seen + 1
    return f"{type(error).__name__}: {error}"
