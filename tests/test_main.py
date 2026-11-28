"""API tests: real FastAPI app, real controller and service, fake model registry,
in-memory SQLite. Neither an MLflow server nor a database file is needed."""
import pytest
from fastapi.testclient import TestClient

from final_project_mlops.adapters.api.controller import PredictionController
from final_project_mlops.adapters.api.schemas import EXAMPLE_FEATURES
from final_project_mlops.adapters.db.repository import (
    SqlPredictionRepository,
    make_session_factory,
)
from final_project_mlops.bootstrap import get_controller
from final_project_mlops.domain.errors import ModelNotFound, RegistryUnavailable
from final_project_mlops.domain.models import Model
from final_project_mlops.domain.services import PredictionService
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


@pytest.fixture
def client_with():
    """client_with(registry) -> TestClient whose controller uses that registry."""
    factory = make_session_factory("sqlite://")

    def build(registry):
        def controller():
            session = factory()
            try:
                service = PredictionService(registry, SqlPredictionRepository(session))
                yield PredictionController(service)
            finally:
                session.close()

        app.dependency_overrides[get_controller] = controller
        return TestClient(app)

    yield build
    app.dependency_overrides.clear()


def test_read_root_and_health():
    client = TestClient(app)
    assert client.get("/").json() == {"Hello": "World"}
    assert client.get("/health").json() == {"status": "ok"}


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
    caplog.set_level("INFO", logger="final_project_mlops.domain.services")
    body = client_with(FakeRegistry(score=0.62)).post(URL, json={"features": EXAMPLE_FEATURES}).json()
    line = next(r.getMessage() for r in caplog.records if r.name == "final_project_mlops.domain.services")
    for text in [body["id"], "model=sba-default", "version=2", "score=0.62", "label=charged_off", "'no_emp': 4.0"]:
        assert text in line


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
