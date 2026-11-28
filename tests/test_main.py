"""API tests: real FastAPI app, real controller and service, fake model registry,
in-memory SQLite. Neither an MLflow server nor a database file is needed."""
import pytest
from fastapi.testclient import TestClient

from final_project_mlops.adapters.api.controller import PredictionController
from final_project_mlops.adapters.api.schemas import EXAMPLE_FEATURES
from final_project_mlops.adapters.arize_gateway import ArizeGateway, NoMonitoring
from final_project_mlops.adapters.db.repository import (
    SqlPredictionRepository,
    make_session_factory,
)
from final_project_mlops.bootstrap import get_controller
from final_project_mlops.domain.errors import (
    EmbeddingFailed,
    ExplanationFailed,
    ModelNotFound,
    RegistryUnavailable,
)
from final_project_mlops.domain.models import Model
from final_project_mlops.domain.services import (
    EmbeddingService,
    ExplainerService,
    PredictionService,
)
from final_project_mlops.main import app

URL = "/v1/sba-default/version/2/predict"


SBA = Model("sba-default", "2", type="BINARY_CLASSIFICATION", threshold=0.5,
            labels=["paid_in_full", "charged_off"])


HOUSING = Model("california-housing", "1", type="REGRESSION")


class FakeRegistry:
    def __init__(self, score=0.62, error=None, model=SBA):
        self._score, self.error, self.model = score, error, model

    def get_model(self, name, version):
        if self.error:
            raise self.error
        if version != self.model.version:
            raise ModelNotFound(f"model '{name}' version '{version}' is not registered")
        return self.model

    def feature_names(self, model):
        return list(EXAMPLE_FEATURES)

    def score(self, model, features):
        return self._score


class FakeExplainer:
    def __init__(self, fail=False):
        self.fail = fail

    def explain(self, model, features):
        if self.fail:
            raise ExplanationFailed(
                f"SHAP computation failed: explainer is not configured for model '{model.name}'")
        return {name: round(0.01 * (i + 1), 2) for i, name in enumerate(features)}


class FakeEmbedder:
    def __init__(self, values=(1.5, -0.25, 3.0), fail=False):
        self.values, self.fail = list(values), fail

    def embed(self, model, features):
        if self.fail:
            raise EmbeddingFailed(
                f"UMAP computation failed: embedding model is not configured for model '{model.name}'")
        return self.values


@pytest.fixture
def client_with():
    """client_with(registry) -> TestClient whose controller uses that registry."""
    factory = make_session_factory("sqlite://")

    def build(registry, explainer=None, embedder=None, monitor=None):
        def controller():
            session = factory()
            try:
                service = PredictionService(registry, SqlPredictionRepository(session),
                                            ExplainerService(explainer or FakeExplainer()),
                                            EmbeddingService(embedder or FakeEmbedder()),
                                            monitor or NoMonitoring())
                yield PredictionController(service)
            finally:
                session.close()

        app.dependency_overrides[get_controller] = controller
        return TestClient(app)

    build.factory = factory
    yield build
    app.dependency_overrides.clear()


def test_read_root_and_health():
    client = TestClient(app)
    assert client.get("/").json() == {"Hello": "World"}
    assert client.get("/health").json()["status"] == "ok"


def test_predict_then_get(client_with):
    client = client_with(FakeRegistry(score=0.62))
    created = client.post(URL, json={"features": EXAMPLE_FEATURES})
    assert created.status_code == 201
    body = created.json()
    assert body["score"] == 0.62
    assert body["threshold"] == 0.5
    assert body["label_str"] == "charged_off"
    assert body["label"] == "charged_off"                   # same field as the course API
    assert body["label_numeric"] is None
    assert (body["model_name"], body["model_version"]) == ("sba-default", "2")
    assert body["created"].endswith(("Z", "+00:00"))       # UTC

    fetched = client.get(f"/predictions/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json() == body


def test_unknown_prediction_is_404(client_with):
    response = client_with(FakeRegistry()).get("/predictions/nope")
    assert response.status_code == 404
    assert "not found" in response.json()["error"]


def test_unknown_model_version_is_404(client_with):
    response = client_with(FakeRegistry()).post(
        "/v1/sba-default/version/9/predict", json={"features": EXAMPLE_FEATURES}
    )
    assert response.status_code == 404


def test_feature_name_mismatch_is_422(client_with):
    features = {**EXAMPLE_FEATURES, "term_months": 84.0}
    response = client_with(FakeRegistry()).post(URL, json={"features": features})
    assert response.status_code == 422
    assert "term_months" in response.json()["error"]


@pytest.mark.parametrize("payload", [
    {"features": {"no_emp": "four"}},                 # not a number
    {"features": EXAMPLE_FEATURES, "extra": 1},       # unknown top-level key
    [1, 2, 3],                                        # not an object
])
def test_malformed_body_is_422_from_pydantic(client_with, payload):
    assert client_with(FakeRegistry()).post(URL, json=payload).status_code == 422


def test_registry_down_is_503(client_with):
    registry = FakeRegistry(error=RegistryUnavailable("MLflow is down"))
    response = client_with(registry).post(URL, json={"features": EXAMPLE_FEATURES})
    assert response.status_code == 503


def test_swagger_example_is_a_valid_request(client_with):
    """The example shown on /docs must work when someone clicks 'Try it out'."""
    example = app.openapi()["components"]["schemas"]["PredictionRequest"]["example"]
    assert set(example["features"]) == set(EXAMPLE_FEATURES)
    assert client_with(FakeRegistry()).post(URL, json=example).status_code == 201


def test_null_feature_value_is_accepted(client_with):
    features = {**EXAMPLE_FEATURES, "urban_rural": None}       # unknown value
    assert client_with(FakeRegistry()).post(URL, json={"features": features}).status_code == 201


def test_regression_model_returns_value_as_label(client_with):
    client = client_with(FakeRegistry(score=2.31, model=HOUSING))
    body = client.post("/v1/california-housing/version/1/predict",
                       json={"features": EXAMPLE_FEATURES}).json()
    assert body["model_type"] == "REGRESSION"
    assert body["label"] == body["label_numeric"] == body["score"] == 2.31
    assert body["label_str"] is None and body["threshold"] is None


def test_every_prediction_is_logged(client_with, caplog):
    caplog.set_level("INFO", logger="final_project_mlops.domain.services.prediction_service")
    body = client_with(FakeRegistry(score=0.62)).post(URL, json={"features": EXAMPLE_FEATURES}).json()
    line = next(r.getMessage() for r in caplog.records if r.name == "final_project_mlops.domain.services.prediction_service")
    for text in [body["id"], "model=sba-default", "version=2", "score=0.62", "label=charged_off", "'no_emp': 4.0"]:
        assert text in line
    assert "shap={" in line
    assert "embedding=[1.5, -0.25, 3.0]" in line


def test_validation_failures_are_logged_and_keep_fastapi_response(client_with, caplog):
    caplog.set_level("WARNING", logger="final_project_mlops.adapters.api.errors")
    response = client_with(FakeRegistry()).post(URL, json={"features": {"no_emp": "four"}})
    assert response.status_code == 422
    assert "detail" in response.json()                      # FastAPI's usual body
    assert any("-> 422" in r.getMessage() for r in caplog.records)


def test_domain_errors_are_logged(client_with, caplog):
    caplog.set_level("WARNING", logger="final_project_mlops.adapters.api.errors")
    client_with(FakeRegistry()).post("/v1/sba-default/version/9/predict", json={"features": EXAMPLE_FEATURES})
    assert any("-> 404" in r.getMessage() and "not registered" in r.getMessage() for r in caplog.records)


def test_response_contains_shap_values_per_feature(client_with):
    body = client_with(FakeRegistry()).post(URL, json={"features": EXAMPLE_FEATURES}).json()
    assert body["label"] == "charged_off"
    assert set(body["shap_values"]) == set(EXAMPLE_FEATURES)
    assert body["shap_values"]["no_emp"] == 0.01


def test_shap_values_are_stored_with_the_prediction(client_with):
    client = client_with(FakeRegistry())
    created = client.post(URL, json={"features": EXAMPLE_FEATURES}).json()
    assert client.get(f"/predictions/{created['id']}").json()["shap_values"] == created["shap_values"]


def test_shap_failure_returns_descriptive_error_and_saves_nothing(client_with):
    from sqlalchemy import func, select

    from final_project_mlops.adapters.db.orm import PredictionSQL

    client = client_with(FakeRegistry(), explainer=FakeExplainer(fail=True))
    response = client.post(URL, json={"features": EXAMPLE_FEATURES})
    assert response.status_code == 500
    assert response.json()["error"].startswith("SHAP computation failed: explainer is not configured")
    with client_with.factory() as session:
        assert session.scalar(select(func.count()).select_from(PredictionSQL)) == 0


# ---------- UMAP embedding (HW7) ----------
def test_response_contains_embedding_coordinates(client_with):
    body = client_with(FakeRegistry()).post(URL, json={"features": EXAMPLE_FEATURES}).json()
    assert body["embeddings"] == {"kind": "inputs", "x": 1.5, "y": -0.25, "z": 3.0}


def test_two_dimensional_embedding_has_no_z(client_with):
    client = client_with(FakeRegistry(), embedder=FakeEmbedder([0.1, 0.2]))
    body = client.post(URL, json={"features": EXAMPLE_FEATURES}).json()
    assert body["embeddings"] == {"kind": "inputs", "x": 0.1, "y": 0.2}


def test_embedding_is_stored_with_the_prediction(client_with):
    client = client_with(FakeRegistry())
    created = client.post(URL, json={"features": EXAMPLE_FEATURES}).json()
    assert client.get(f"/predictions/{created['id']}").json()["embeddings"] == created["embeddings"]


def test_embedding_failure_returns_descriptive_error_and_saves_nothing(client_with):
    from sqlalchemy import func, select

    from final_project_mlops.adapters.db.orm import EmbeddingSQL, PredictionSQL

    client = client_with(FakeRegistry(), embedder=FakeEmbedder(fail=True))
    response = client.post(URL, json={"features": EXAMPLE_FEATURES})
    assert response.status_code == 500
    assert response.json()["error"].startswith("UMAP computation failed: embedding model is not configured")
    with client_with.factory() as session:
        assert session.scalar(select(func.count()).select_from(PredictionSQL)) == 0
        assert session.scalar(select(func.count()).select_from(EmbeddingSQL)) == 0


def test_startup_warms_up_models_and_health_reports_it(monkeypatch):
    from final_project_mlops import main

    report = [{"model": "sba-default", "version": "2", "status": "ok", "seconds": 2.7}]
    monkeypatch.setattr(main, "warm_up", lambda: report)
    with TestClient(main.create_app()) as client:          # "with" runs the lifespan
        health = client.get("/health").json()
    assert (health["status"], health["warm_up"]) == ("ok", report)
    assert health["monitoring"] == {"arize": "off"}                   # tests/conftest.py



# ---------- ground truth and Arize (HW8) ----------
class Response:
    status_code, text = 200, "ok"


class FakeArizeClient:
    """Captures what the real ArizeGateway would send to Arize."""

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail
        self.ml = self

    def log_stream(self, **kwargs):
        from concurrent.futures import Future

        self.calls.append(kwargs)
        future = Future()
        if self.fail:
            future.set_exception(ConnectionError("arize unreachable"))
        else:
            future.set_result(Response())
        return future


def arize(tmp_path, fail=False):
    from final_project_mlops.config import MODELS

    client = FakeArizeClient(fail)
    return ArizeGateway(client, "space", MODELS, queue_path=tmp_path / "q.jsonl"), client


def test_actual_is_stored_and_returned(client_with):
    client = client_with(FakeRegistry(score=0.62))
    created = client.post(URL, json={"features": EXAMPLE_FEATURES}).json()
    response = client.post(f"/predictions/{created['id']}/actual", json={"actual": "paid_in_full"})
    assert response.status_code == 200
    body = response.json()
    assert (body["actual_str"], body["actual_numeric"], body["label_str"]) == ("paid_in_full", 0, "charged_off")
    assert client.get(f"/predictions/{created['id']}").json()["actual_str"] == "paid_in_full"


def test_regression_actual(client_with):
    client = client_with(FakeRegistry(score=2.31, model=HOUSING))
    created = client.post("/v1/california-housing/version/1/predict", json={"features": EXAMPLE_FEATURES}).json()
    body = client.post(f"/predictions/{created['id']}/actual", json={"actual": 2.5}).json()
    assert (body["actual_numeric"], body["actual_str"]) == (2.5, None)


def test_unknown_class_is_422(client_with):
    client = client_with(FakeRegistry())
    created = client.post(URL, json={"features": EXAMPLE_FEATURES}).json()
    response = client.post(f"/predictions/{created['id']}/actual", json={"actual": "defaulted"})
    assert response.status_code == 422
    assert "must be one of ['paid_in_full', 'charged_off']" in response.json()["error"]


def test_actual_for_unknown_prediction_is_404(client_with):
    response = client_with(FakeRegistry()).post("/predictions/nope/actual", json={"actual": "charged_off"})
    assert response.status_code == 404


def test_api_logs_prediction_and_actual_to_arize(client_with, tmp_path):
    """End to end through the real API and the real ArizeGateway; only the network
    call to Arize is replaced."""
    gateway, arize_client = arize(tmp_path)
    client = client_with(FakeRegistry(score=0.62), monitor=gateway)
    created = client.post(URL, json={"features": EXAMPLE_FEATURES}).json()
    client.post(f"/predictions/{created['id']}/actual", json={"actual": "charged_off"})

    prediction, actual = arize_client.calls
    assert prediction["prediction_id"] == actual["prediction_id"] == created["id"]
    assert (prediction["model_name"], prediction["model_version"]) == ("sba-default", "2")
    assert prediction["prediction_label"] == ("charged_off", 0.62)
    assert prediction["features"] == EXAMPLE_FEATURES
    assert prediction["shap_values"] == created["shap_values"]
    assert list(prediction["embedding_features"]["umap"].vector) == [1.5, -0.25, 3.0]
    assert prediction["tags"] == {"deployment": "production"}            # config.MODELS, version 2
    assert actual["actual_label"] == "charged_off"
    assert gateway.queued() == 0


def test_arize_outage_does_not_fail_the_api_and_keeps_the_data(client_with, tmp_path):
    gateway, _ = arize(tmp_path, fail=True)
    client = client_with(FakeRegistry(), monitor=gateway)
    created = client.post(URL, json={"features": EXAMPLE_FEATURES})
    assert created.status_code == 201                                     # prediction still served
    assert client.get(f"/predictions/{created.json()['id']}").status_code == 200
    assert gateway.queued() == 1                                          # and kept for resending
