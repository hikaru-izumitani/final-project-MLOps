"""The composition root wires real adapters; check it without touching MLflow."""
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
