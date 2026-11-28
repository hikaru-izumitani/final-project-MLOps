"""Celery application: Redis as broker and result backend, plus worker logging.

Start a worker (separately from the API, from the project folder):

    uv run celery -A final_project_mlops.celery_app worker --pool=threads --concurrency=4 -l info

(--pool=threads or --pool=solo on macOS: the default prefork pool forks the process,
which numba, used by UMAP, does not handle well.)

Settings (environment variables or .env):
    CELERY_BROKER_URL       default redis://localhost:6379/0   where tasks are queued
    CELERY_RESULT_BACKEND   default redis://localhost:6379/0   where states and results are kept
    TASKS_EAGER             default false; "true" runs tasks inside the API process,
                            without Redis or a worker (tests, quick local runs)

FastAPI has no Flask-style application context. Instead, the worker builds its own
gateways and services through bootstrap.py when it starts, and warms up the models.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any

from celery import Celery
from celery.signals import (
    task_failure,
    task_postrun,
    task_prerun,
    task_retry,
    worker_init,
    worker_process_init,
    worker_ready,
    worker_shutdown,
)
from dotenv import load_dotenv

load_dotenv()          # same .env as the API; real environment variables win
logger = logging.getLogger(__name__)

EAGER = os.getenv("TASKS_EAGER", "false").lower() in {"1", "true", "yes"}
REDIS_URL = "redis://localhost:6379/0"
if EAGER:
    # Celery itself reads CELERY_BROKER_URL / CELERY_RESULT_BACKEND from the environment,
    # and they win over the configuration below. Remove them so eager mode (tests,
    # quick local runs) never touches Redis, even when .env sets them.
    for name in ("CELERY_BROKER_URL", "CELERY_RESULT_BACKEND"):
        os.environ.pop(name, None)

celery_app = Celery("final_project_mlops", include=["final_project_mlops.adapters.tasks"])
celery_app.conf.update(
    broker_url="memory://" if EAGER else os.getenv("CELERY_BROKER_URL", REDIS_URL),
    result_backend="cache+memory://" if EAGER else os.getenv("CELERY_RESULT_BACKEND", REDIS_URL),
    task_always_eager=EAGER,
    task_store_eager_result=True,     # eager tasks still have a queryable state
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,          # report STARTED, not just PENDING -> SUCCESS
    result_expires=3600,              # states kept in Redis for an hour
    task_acks_late=True,              # a task is re-delivered if its worker dies mid-way
    task_reject_on_worker_lost=True,  #   (safe because the tasks are idempotent)
    worker_prefetch_multiplier=1,     # long tasks: take one at a time
    broker_connection_retry_on_startup=True,
    # If Redis is down, fail the HTTP request within a few seconds (503) instead of
    # retrying for a long time. Broker = sending tasks; result backend = reading states.
    task_publish_retry_policy={"max_retries": 2, "interval_start": 0, "interval_step": 0.5},
    broker_transport_options={"socket_connect_timeout": 2},
    result_backend_transport_options={
        "retry_policy": {"max_retries": 1, "interval_start": 0, "interval_step": 0.5, "interval_max": 0.5},
    },
    redis_socket_connect_timeout=2,
)


# ---- worker lifecycle ---------------------------------------------------------
def _warm_up() -> None:
    """Load models, explainers and UMAP models in this process."""
    from final_project_mlops.bootstrap import warm_up

    for line in warm_up():
        logger.info("worker warm-up %s:%s %s (%ss)",
                    line["model"], line["version"], line["status"], line["seconds"])


@worker_init.connect
def _warm_up_main_process(sender: Any = None, **_: Any) -> None:
    """solo / threads pools: tasks run in this process, so load the models here.
    prefork pool: NOT here. Loading UMAP starts numba's OpenMP runtime, and forking a
    process that uses OpenMP is unsafe (the worker aborts). Each child loads them."""
    pool = getattr(getattr(sender, "pool_cls", None), "__module__", "")
    if pool.endswith("prefork"):
        logger.info("prefork pool: models are loaded in each child process, after forking")
        return
    _warm_up()


@worker_process_init.connect
def _warm_up_child_process(**_: Any) -> None:
    """prefork pool: runs in each child process right after it is forked."""
    _warm_up()


@worker_ready.connect
def _ready(sender: Any = None, **_: Any) -> None:
    logger.info("Celery worker started: %s (broker %s)", getattr(sender, "hostname", "?"),
                celery_app.conf.broker_url)


@worker_shutdown.connect
def _shutdown(sender: Any = None, **_: Any) -> None:
    logger.info("Celery worker stopped: %s", getattr(sender, "hostname", "?"))


# ---- task logging and a simple duration metric ------------------------------------
_started: dict[str, float] = {}


@task_prerun.connect
def _task_started(task_id: str = "", task: Any = None, args: Any = None, **_: Any) -> None:
    _started[task_id] = time.perf_counter()
    logger.info("task %s %s started args=%s", getattr(task, "name", "?"), task_id, args)


@task_postrun.connect
def _task_finished(task_id: str = "", task: Any = None, state: str = "", **_: Any) -> None:
    seconds = time.perf_counter() - _started.pop(task_id, time.perf_counter())
    # one line per task with its duration: the hook for metrics (e.g. a Prometheus histogram)
    logger.info("task %s %s finished state=%s duration=%.3fs",
                getattr(task, "name", "?"), task_id, state, seconds)


@task_retry.connect
def _task_retried(request: Any = None, reason: Any = None, **_: Any) -> None:
    logger.warning("task %s %s will be retried: %s", getattr(request, "task", "?"),
                   getattr(request, "id", "?"), reason)


@task_failure.connect
def _task_failed(task_id: str = "", exception: BaseException | None = None,
                 sender: Any = None, **_: Any) -> None:
    logger.error("task %s %s failed: %s: %s", getattr(sender, "name", "?"), task_id,
                 type(exception).__name__, exception)
