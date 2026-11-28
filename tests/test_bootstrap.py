"""The composition root wires real adapters; check it without touching MLflow."""
import pytest

from final_project_mlops import bootstrap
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
