"""The composition root wires real adapters; check it without touching MLflow."""
import pytest

from final_project_mlops import bootstrap
from final_project_mlops.adapters.arize_gateway import ArizeGateway, NoMonitoring
from final_project_mlops.adapters.celery_gateway import CeleryTaskQueue
from final_project_mlops.adapters.mlflow_gateway import MlflowGateway


def test_get_controller_wires_real_adapters(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://example.invalid:8080")
    bootstrap.get_session_factory.cache_clear()
    bootstrap.get_registry.cache_clear()
    try:
        generator = bootstrap.get_controller()
        controller = next(generator)
        assert isinstance(controller.service.registry, MlflowGateway)
        assert controller.service.registry.tracking_uri == "http://example.invalid:8080"
        assert "sba-default" in controller.service.registry.models_config
        assert isinstance(controller.service.tasks, CeleryTaskQueue)
        assert controller.service.wait_timeout == 30.0
        generator.close()                               # runs the finally: session closed
    finally:
        bootstrap.get_session_factory.cache_clear()
        bootstrap.get_registry.cache_clear()



def test_warm_up_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("WARM_UP_MODELS", "false")
    monkeypatch.setattr(bootstrap, "get_registry", lambda: pytest.fail("should not load"))
    assert bootstrap.warm_up() == []


def test_warm_up_loads_through_the_gateway(monkeypatch):
    class Gateway:
        def warm_up(self):
            return [{"model": "m", "version": "1", "status": "ok", "seconds": 0.1}]

    monkeypatch.delenv("WARM_UP_MODELS", raising=False)
    monkeypatch.setattr(bootstrap, "get_registry", lambda: Gateway())
    assert bootstrap.warm_up()[0]["status"] == "ok"



# ---------- Arize switch ----------
@pytest.fixture
def fresh_monitor():
    bootstrap.get_monitor.cache_clear()
    yield
    bootstrap.get_monitor.cache_clear()


def test_monitoring_can_be_switched_off(monkeypatch, fresh_monitor):
    monkeypatch.setenv("ARIZE_ENABLED", "false")
    monkeypatch.setenv("ARIZE_API_KEY", "key")
    monkeypatch.setenv("ARIZE_SPACE_ID", "space")
    assert isinstance(bootstrap.get_monitor(), NoMonitoring)
    assert bootstrap.monitoring_status() == {"arize": "off"}


def test_monitoring_is_off_without_credentials(monkeypatch, fresh_monitor, caplog):
    monkeypatch.setenv("ARIZE_ENABLED", "true")
    monkeypatch.delenv("ARIZE_API_KEY", raising=False)
    monkeypatch.setenv("ARIZE_SPACE_ID", "space")
    assert isinstance(bootstrap.get_monitor(), NoMonitoring)
    assert "ARIZE_API_KEY or ARIZE_SPACE_ID is not set" in caplog.text


def test_monitoring_on_builds_the_arize_gateway(monkeypatch, fresh_monitor, tmp_path):
    monkeypatch.setenv("ARIZE_ENABLED", "true")
    monkeypatch.setenv("ARIZE_API_KEY", "key")
    monkeypatch.setenv("ARIZE_SPACE_ID", "space")
    monkeypatch.setenv("ARIZE_ENVIRONMENT", "staging")
    monkeypatch.setenv("ARIZE_QUEUE_PATH", str(tmp_path / "q.jsonl"))
    monitor = bootstrap.get_monitor()
    assert isinstance(monitor, ArizeGateway)
    assert (monitor.space_id, monitor.environment, monitor.queue_path) == ("space", "staging", tmp_path / "q.jsonl")
    assert bootstrap.monitoring_status() == {"arize": "on", "environment": "staging", "queued": 0}


def test_resend_command(monkeypatch, capsys):
    from final_project_mlops import resend_arize

    monkeypatch.setattr(resend_arize, "get_monitor", lambda: NoMonitoring())
    assert resend_arize.main() == 1
    assert "monitoring is off" in capsys.readouterr().out

    class Gateway(ArizeGateway):
        def __init__(self):
            self.queue_path = "q.jsonl"

        def resend_queued(self):
            return {"sent": 3, "failed": 0}

    monkeypatch.setattr(resend_arize, "get_monitor", Gateway)
    assert resend_arize.main() == 0
    assert "sent 3, still queued 0" in capsys.readouterr().out



def test_worker_service_wires_real_adapters(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://example.invalid:8080")
    bootstrap.get_session_factory.cache_clear()
    bootstrap.get_registry.cache_clear()
    try:
        with bootstrap.enrichment_service() as service:
            assert isinstance(service.registry, MlflowGateway)
            assert service.explainer_service.explainer is service.registry   # one gateway, three ports
            assert service.embedding_service.embedder is service.registry
    finally:
        bootstrap.get_session_factory.cache_clear()
        bootstrap.get_registry.cache_clear()


def test_block_timeout_is_configurable(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("BLOCK_TIMEOUT_SECONDS", "5")
    bootstrap.get_session_factory.cache_clear()
    try:
        generator = bootstrap.get_controller()
        assert next(generator).service.wait_timeout == 5.0
        generator.close()
    finally:
        bootstrap.get_session_factory.cache_clear()



# ---------- LLM ----------
@pytest.fixture
def fresh_narrator():
    bootstrap.get_narrator.cache_clear()
    yield
    bootstrap.get_narrator.cache_clear()


def test_narrator_from_environment(monkeypatch, fresh_narrator):
    from final_project_mlops.adapters.llm_gateway import GroqNarrator

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "9")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    narrator = bootstrap.get_narrator()
    assert isinstance(narrator, GroqNarrator)
    assert (narrator.model, narrator.timeout) == ("openai/gpt-oss-120b", 9.0)


def test_narrator_without_key_is_friendly(monkeypatch, fresh_narrator):
    from final_project_mlops.adapters.llm_gateway import NoNarrator

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert isinstance(bootstrap.get_narrator(), NoNarrator)


def test_controller_has_the_summary_service(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("NEAREST_K", "5")
    bootstrap.get_session_factory.cache_clear()
    try:
        generator = bootstrap.get_controller()
        controller = next(generator)
        assert controller.summaries.neighbors.k == 5
        assert controller.summaries.repository is controller.service.repository
        generator.close()
    finally:
        bootstrap.get_session_factory.cache_clear()
