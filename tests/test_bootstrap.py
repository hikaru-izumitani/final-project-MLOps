"""The composition root wires real adapters; check it without touching MLflow."""
import pytest

from final_project_mlops import bootstrap
from final_project_mlops.adapters.arize_gateway import ArizeGateway, NoMonitoring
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
