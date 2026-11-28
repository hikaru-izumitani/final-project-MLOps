"""Celery tasks and CeleryTaskQueue, run eagerly (tests/conftest.py: TASKS_EAGER=true):
real Celery code paths (chord, task ids, stored states, signals) without Redis."""
import logging
from contextlib import contextmanager
from typing import ClassVar

import pytest
from celery.exceptions import TimeoutError as CeleryTimeout
from kombu.exceptions import OperationalError as BrokerError
from sqlalchemy.exc import OperationalError

from final_project_mlops import bootstrap, celery_app
from final_project_mlops.adapters import celery_gateway, tasks
from final_project_mlops.adapters.celery_gateway import CeleryTaskQueue
from final_project_mlops.domain.errors import (
    ExplanationFailed,
    RegistryUnavailable,
    TaskFailed,
    TaskQueueUnavailable,
)


class FakeEnrichment:
    def __init__(self, fail_explain=None):
        self.calls: list[tuple[str, str]] = []
        self.fail_explain = fail_explain

    def explain(self, pid):
        self.calls.append(("explain", pid))
        if self.fail_explain:
            raise self.fail_explain
        return True

    def embed(self, pid):
        self.calls.append(("embed", pid))
        return False                       # e.g. already stored

    def monitor_prediction(self, pid):
        self.calls.append(("monitor", pid))


@pytest.fixture
def enrichment(monkeypatch):
    fake = FakeEnrichment()

    @contextmanager
    def provide():
        yield fake

    monkeypatch.setattr(bootstrap, "enrichment_service", provide)
    return fake


# ---------- task configuration ----------
@pytest.mark.parametrize("task", [tasks.explain_prediction, tasks.embed_prediction])
def test_enrichment_tasks_retry_only_transient_errors(task):
    assert set(task.autoretry_for) == {RegistryUnavailable, OperationalError}
    assert ExplanationFailed not in task.autoretry_for         # deterministic: no retry
    assert task.max_retries == 3 and task.retry_backoff


@pytest.mark.parametrize("task, soft, hard", [
    (tasks.explain_prediction, 60, 90),
    (tasks.embed_prediction, 120, 180),
    (tasks.monitor_prediction, 30, 60),
])
def test_tasks_have_time_limits(task, soft, hard):
    assert (task.soft_time_limit, task.time_limit) == (soft, hard)


def test_monitoring_is_never_retried():
    assert not getattr(tasks.monitor_prediction, "autoretry_for", ())


def test_redis_settings_and_eager_mode():
    conf = celery_app.celery_app.conf
    assert conf.task_always_eager is True                       # tests/conftest.py
    assert conf.task_track_started and conf.task_acks_late
    assert conf.result_expires == 3600


# ---------- queue -> tasks -> domain ----------
def test_enqueue_runs_explain_and_embed_then_monitor(enrichment):
    queue = CeleryTaskQueue()
    ids = queue.enqueue_enrichment("p1")
    assert ids == {"explanation": "p1-explanation", "embedding": "p1-embedding", "monitoring": "p1-monitoring"}
    assert enrichment.calls == [("explain", "p1"), ("embed", "p1"), ("monitor", "p1")]
    assert queue.wait(ids, timeout=1) is True

    status = queue.status("p1-explanation")
    assert status.state == "SUCCESS"
    assert "computed" in status.result and status.error is None
    assert "already stored" in queue.status("p1-embedding").result


def test_unknown_task_is_pending():
    status = CeleryTaskQueue().status("never-queued")
    assert (status.state, status.result, status.error) == ("PENDING", None, None)


def test_failed_enrichment_skips_monitoring(monkeypatch):
    """Eager mode raises at once; with a worker the error comes back from wait()."""
    fake = FakeEnrichment(fail_explain=ExplanationFailed("SHAP computation failed: no explainer"))

    @contextmanager
    def provide():
        yield fake

    monkeypatch.setattr(bootstrap, "enrichment_service", provide)
    with pytest.raises(ExplanationFailed):
        CeleryTaskQueue().enqueue_enrichment("p2")
    assert ("monitor", "p2") not in fake.calls


def test_broker_down_is_task_queue_unavailable(monkeypatch):
    def down(header):
        raise BrokerError("Error 111 connecting to localhost:6379. Connection refused.")

    monkeypatch.setattr(celery_gateway, "chord", down)
    with pytest.raises(TaskQueueUnavailable, match="was saved, but its background tasks could not be queued"):
        CeleryTaskQueue().enqueue_enrichment("p3")


# ---------- wait / status with a worker (results faked) ----------
class FakeResult:
    outcomes: ClassVar[dict] = {}

    def __init__(self, task_id, app=None):
        self.task_id = task_id
        outcome = self.outcomes.get(task_id, "ok")
        self.state, self.result, self._raise = {
            "ok": ("SUCCESS", "done", None),
            "slow": ("STARTED", None, CeleryTimeout("not yet")),
            "domain": ("FAILURE", ExplanationFailed("no explainer"), ExplanationFailed("no explainer")),
            "other": ("FAILURE", ZeroDivisionError("boom"), ZeroDivisionError("boom")),
            "retry": ("RETRY", RegistryUnavailable("mlflow down"), None),
        }[outcome]

    def get(self, timeout, propagate):
        if self._raise:
            raise self._raise
        return self.result


@pytest.fixture
def results(monkeypatch):
    monkeypatch.setattr(celery_gateway, "AsyncResult", FakeResult)
    FakeResult.outcomes = {}
    return FakeResult.outcomes


IDS = {"explanation": "e", "embedding": "m", "monitoring": "x"}


def test_wait_times_out(results):
    results["m"] = "slow"
    assert CeleryTaskQueue().wait(IDS, timeout=0.1) is False


def test_wait_re_raises_domain_errors(results):
    results["e"] = "domain"
    with pytest.raises(ExplanationFailed):
        CeleryTaskQueue().wait(IDS, timeout=1)


def test_wait_wraps_other_errors(results):
    results["m"] = "other"
    with pytest.raises(TaskFailed, match="embedding task m failed: ZeroDivisionError: boom"):
        CeleryTaskQueue().wait(IDS, timeout=1)


@pytest.mark.parametrize("outcome, state, error", [
    ("domain", "FAILURE", "ExplanationFailed: no explainer"),
    ("retry", "RETRY", "RegistryUnavailable: mlflow down"),
])
def test_status_reports_errors(results, outcome, state, error):
    results["t"] = outcome
    status = CeleryTaskQueue().status("t")
    assert (status.state, status.error, status.result) == (state, error, None)


# ---------- worker logging ----------
def test_task_start_finish_and_duration_are_logged(enrichment, caplog):
    caplog.set_level(logging.INFO, logger="final_project_mlops.celery_app")
    CeleryTaskQueue().enqueue_enrichment("p4")
    text = caplog.text
    assert "task predictions.explain p4-explanation started" in text
    assert "task predictions.explain p4-explanation finished state=SUCCESS duration=" in text


def test_task_failure_is_logged(monkeypatch, caplog):
    fake = FakeEnrichment(fail_explain=ExplanationFailed("no explainer"))

    @contextmanager
    def provide():
        yield fake

    monkeypatch.setattr(bootstrap, "enrichment_service", provide)
    caplog.set_level(logging.INFO, logger="final_project_mlops.celery_app")
    with pytest.raises(ExplanationFailed):
        CeleryTaskQueue().enqueue_enrichment("p5")
    assert "task predictions.explain p5-explanation failed: ExplanationFailed: no explainer" in caplog.text


def test_worker_lifecycle_is_logged(monkeypatch, caplog):
    class Worker:
        hostname = "celery@test"

    caplog.set_level(logging.INFO, logger="final_project_mlops.celery_app")
    monkeypatch.setattr(bootstrap, "warm_up",
                        lambda: [{"model": "m", "version": "1", "status": "ok", "seconds": 0.5}])
    celery_app._warm_up_child_process()
    celery_app._ready(sender=Worker())
    celery_app._shutdown(sender=Worker())

    class Request:
        task, id = "predictions.explain", "p6-explanation"

    celery_app._task_retried(request=Request(), reason="mlflow down")
    assert "worker warm-up m:1 ok" in caplog.text
    assert "Celery worker started: celery@test" in caplog.text
    assert "Celery worker stopped: celery@test" in caplog.text
    assert "task predictions.explain p6-explanation will be retried: mlflow down" in caplog.text



@pytest.mark.parametrize("pool, warms_up_in_main_process", [
    ("celery.concurrency.solo", True),
    ("celery.concurrency.thread", True),
    ("celery.concurrency.prefork", False),     # would make the forked children abort (OpenMP)
])
def test_where_the_models_are_loaded_depends_on_the_pool(monkeypatch, pool, warms_up_in_main_process):
    calls = []
    monkeypatch.setattr(bootstrap, "warm_up", lambda: calls.append("loaded") or [])
    pool_cls = type("TaskPool", (), {"__module__": pool})
    celery_app._warm_up_main_process(sender=type("Worker", (), {"pool_cls": pool_cls})())
    assert bool(calls) is warms_up_in_main_process


# ---------- Redis down: always 503, also when Celery wraps the error ----------
def _wrapped_connection_error():
    """What Celery's result backend raises after its reconnect retries (seen live)."""
    from redis.exceptions import ConnectionError as RedisConnectionError

    try:
        try:
            raise RedisConnectionError("Error 111 connecting to localhost:6379. Connection refused.")
        except RedisConnectionError as error:
            raise RuntimeError("Retry limit exceeded while trying to reconnect to the "
                               "Celery result store backend.") from error
    except RuntimeError as wrapped:
        return wrapped


def test_wrapped_redis_error_on_enqueue_is_503(monkeypatch):
    def down(header):
        raise _wrapped_connection_error()

    monkeypatch.setattr(celery_gateway, "chord", down)
    with pytest.raises(TaskQueueUnavailable, match="ConnectionError: Error 111"):
        CeleryTaskQueue().enqueue_enrichment("p7")


def test_unrelated_runtime_error_on_enqueue_is_not_hidden(monkeypatch):
    def bug(header):
        raise RuntimeError("a bug, not Redis")

    monkeypatch.setattr(celery_gateway, "chord", bug)
    with pytest.raises(RuntimeError, match="a bug"):
        CeleryTaskQueue().enqueue_enrichment("p8")


class DownResult:
    def __init__(self, task_id, app=None):
        pass

    @property
    def state(self):
        raise _wrapped_connection_error()

    def get(self, timeout, propagate):
        raise _wrapped_connection_error()


def test_redis_down_while_waiting_or_reading_status_is_503(monkeypatch):
    monkeypatch.setattr(celery_gateway, "AsyncResult", DownResult)
    with pytest.raises(TaskQueueUnavailable, match="task states could not be read"):
        CeleryTaskQueue().wait(IDS, timeout=1)
    with pytest.raises(TaskQueueUnavailable, match="ConnectionError: Error 111"):
        CeleryTaskQueue().status("t")


def test_other_status_errors_are_not_hidden(monkeypatch):
    class Broken(DownResult):
        @property
        def state(self):
            raise ValueError("bad result data")

    monkeypatch.setattr(celery_gateway, "AsyncResult", Broken)
    with pytest.raises(ValueError):
        CeleryTaskQueue().status("t")


def test_connection_problem_detection():
    assert celery_gateway.is_connection_problem(_wrapped_connection_error())
    assert celery_gateway.is_connection_problem(ConnectionRefusedError())        # an OSError
    assert not celery_gateway.is_connection_problem(RuntimeError("other"))
    assert not celery_gateway.is_connection_problem(None)


def test_eager_mode_ignores_redis_settings_from_the_environment():
    """Celery reads CELERY_BROKER_URL / CELERY_RESULT_BACKEND itself, over the config.
    A .env that sets them must not make eager mode (and so the tests) use Redis."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "TASKS_EAGER": "true",
           "CELERY_BROKER_URL": "redis://localhost:1/0", "CELERY_RESULT_BACKEND": "redis://localhost:1/0"}
    script = ("from final_project_mlops.celery_app import celery_app as a; "
              "print(a.conf.broker_url, a.conf.result_backend)")
    out = subprocess.run([sys.executable, "-c", script],
                         env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == ["memory://", "cache+memory://"]
