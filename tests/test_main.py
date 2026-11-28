"""API tests: real FastAPI app, controller, services, Celery task queue and tasks
(run eagerly, tests/conftest.py), in-memory SQLite. Only the model registry, the
explainer and the embedder are fakes. No MLflow server, Redis or worker is needed."""
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from final_project_mlops import bootstrap
from final_project_mlops.adapters.api.controller import PredictionController
from final_project_mlops.adapters.api.schemas import EXAMPLE_FEATURES
from final_project_mlops.adapters.arize_gateway import ArizeGateway, NoMonitoring
from final_project_mlops.adapters.celery_gateway import CeleryTaskQueue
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
    EnrichmentService,
    ExplainerService,
    NeighborService,
    PredictionService,
    SummaryService,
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


class FakeNarrator:
    """Writes its text from the grounded context, like a well-behaved LLM would."""

    def __init__(self, error=None, delay=0.0):
        self.error, self.delay, self.contexts = error, delay, []

    async def narrate(self, context):
        import asyncio

        from final_project_mlops.domain.models import Narration

        self.contexts.append(context)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        p = context["prediction"]
        return Narration(
            summary=f"The model predicts {p['label']} with a {p['probability_of_charged_off']} "
                    f"probability of charged_off.",
            differences=[f"{n['name']} differs by {n['probability_difference_points']} points."
                         for n in context["neighbors"]],
            model="fake:narrator")


@pytest.fixture
def client_with(monkeypatch):
    """client_with(registry, ...) -> TestClient. The API side (controller) and the
    worker side (bootstrap.enrichment_service, used by the Celery tasks) share the
    same fakes and the same in-memory database."""
    factory = make_session_factory("sqlite://")

    def build(registry, explainer=None, embedder=None, monitor=None, narrator=None):
        monitor = monitor or NoMonitoring()
        narrator = narrator or FakeNarrator()

        @contextmanager
        def worker_service():
            session = factory()
            try:
                yield EnrichmentService(registry, SqlPredictionRepository(session),
                                        ExplainerService(explainer or FakeExplainer()),
                                        EmbeddingService(embedder or FakeEmbedder()), monitor)
            finally:
                session.close()

        def controller():
            session = factory()
            try:
                repository = SqlPredictionRepository(session)
                service = PredictionService(registry, repository, CeleryTaskQueue(), monitor)
                summaries = SummaryService(registry, repository, NeighborService(k=3), narrator)
                yield PredictionController(service, summaries)
            finally:
                session.close()

        monkeypatch.setattr(bootstrap, "enrichment_service", worker_service)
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
    # same record; tasks and complete belong to the creation response only
    assert fetched.json() == {**body, "tasks": None, "complete": None}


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
    caplog.set_level("INFO", logger="final_project_mlops.domain.services.enrichment_service")
    body = client_with(FakeRegistry(score=0.62)).post(URL, json={"features": EXAMPLE_FEATURES}).json()
    line = next(r.getMessage() for r in caplog.records if r.name == "final_project_mlops.domain.services.prediction_service")
    for text in [body["id"], "model=sba-default", "version=2", "score=0.62", "label=charged_off", "'no_emp': 4.0"]:
        assert text in line
    assert f"'explanation': '{body['id']}-explanation'" in line          # queued task ids
    # SHAP and UMAP are computed and logged by the worker (EnrichmentService)
    worker = [r.getMessage() for r in caplog.records
              if r.name == "final_project_mlops.domain.services.enrichment_service"]
    assert any(m.startswith(f"shap id={body['id']} label=charged_off values={{") for m in worker)
    assert f"embedding id={body['id']} values=[1.5, -0.25, 3.0]" in worker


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


def test_shap_failure_returns_descriptive_error_and_stores_no_shap(client_with):
    """Since the Celery stage the prediction is stored before SHAP runs; a SHAP
    failure is reported and leaves the prediction without SHAP values."""
    from sqlalchemy import func, select

    from final_project_mlops.adapters.db.orm import PredictionSQL, ShapSQL

    client = client_with(FakeRegistry(), explainer=FakeExplainer(fail=True))
    response = client.post(URL, json={"features": EXAMPLE_FEATURES})
    assert response.status_code == 500
    assert response.json()["error"].startswith("SHAP computation failed: explainer is not configured")
    with client_with.factory() as session:
        assert session.scalar(select(func.count()).select_from(PredictionSQL)) == 1
        assert session.scalar(select(func.count()).select_from(ShapSQL)) == 0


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


def test_embedding_failure_returns_descriptive_error_and_stores_no_embedding(client_with):
    from sqlalchemy import func, select

    from final_project_mlops.adapters.db.orm import EmbeddingSQL, PredictionSQL

    client = client_with(FakeRegistry(), embedder=FakeEmbedder(fail=True))
    response = client.post(URL, json={"features": EXAMPLE_FEATURES})
    assert response.status_code == 500
    assert response.json()["error"].startswith("UMAP computation failed: embedding model is not configured")
    with client_with.factory() as session:
        assert session.scalar(select(func.count()).select_from(PredictionSQL)) == 1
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



# ---------- Celery: block / non-block and task status ----------
def test_block_true_returns_201_with_shap_embedding_and_task_ids(client_with):
    body = client_with(FakeRegistry()).post(URL, json={"features": EXAMPLE_FEATURES}).json()
    assert body["complete"] is True
    assert body["shap_values"] and body["embeddings"]
    assert body["tasks"] == {role: f"{body['id']}-{role}" for role in ("explanation", "embedding", "monitoring")}


def test_block_false_returns_202_with_the_label_and_task_ids(client_with):
    client = client_with(FakeRegistry(score=0.62))
    response = client.post(URL + "?block=false", json={"features": EXAMPLE_FEATURES})
    assert response.status_code == 202
    body = response.json()
    assert (body["label"], body["complete"]) == ("charged_off", False)
    assert body["shap_values"] is None and body["embeddings"] is None   # not waited for

    # the tasks (run eagerly here) have stored the rest; the client reads it later
    for task_id in body["tasks"].values():
        status = client.get(f"/tasks/{task_id}").json()
        assert (status["task_id"], status["state"]) == (task_id, "SUCCESS")
    later = client.get(f"/predictions/{body['id']}").json()
    assert later["shap_values"] and later["embeddings"]
    assert later["tasks"] is None and later["complete"] is None          # only on creation


def test_unknown_task_is_pending(client_with):
    response = client_with(FakeRegistry()).get("/tasks/nope")
    assert response.status_code == 200
    assert response.json() == {"task_id": "nope", "state": "PENDING", "result": None, "error": None}


def test_queue_down_is_503(client_with, monkeypatch):
    from kombu.exceptions import OperationalError

    from final_project_mlops.adapters import celery_gateway

    def down(header):
        raise OperationalError("Connection refused")

    monkeypatch.setattr(celery_gateway, "chord", down)
    response = client_with(FakeRegistry()).post(URL, json={"features": EXAMPLE_FEATURES})
    assert response.status_code == 503
    assert "could not be queued" in response.json()["error"]



# ---------- LLM explanation: GET /predictions/{id}/explainer ----------
def test_explainer_adds_summary_neighbors_and_differences(client_with):
    client = client_with(FakeRegistry(score=0.62))
    first = client.post(URL, json={"features": EXAMPLE_FEATURES}).json()
    client.post(URL, json={"features": {**EXAMPLE_FEATURES, "no_emp": 9.0}})

    response = client.get(f"/predictions/{first['id']}/explainer")
    assert response.status_code == 200
    body = response.json()
    # the same prediction response as GET /predictions/{id} ...
    stored = client.get(f"/predictions/{first['id']}").json()
    assert {k: body[k] for k in stored} == stored
    # ... plus the explanation
    assert body["summary"] == "The model predicts charged_off with a 62.0% probability of charged_off."
    [neighbor] = body["nearest_predictions"]
    assert neighbor["rank"] == 1 and neighbor["distance"] == 0.0          # fake embedder: same point
    assert neighbor["feature_differences"]["no_emp"] == {"this": 4.0, "neighbor": 9.0}
    assert body["differences"] == ["Neighbor 1 differs by +0.0 points."]
    assert "Euclidean distance" in body["comparison"]
    assert body["llm_model"] == "fake:narrator" and "not a credit decision" in body["disclaimer"]


def test_explainer_without_neighbors_says_so(client_with):
    client = client_with(FakeRegistry())
    created = client.post(URL, json={"features": EXAMPLE_FEATURES}).json()
    body = client.get(f"/predictions/{created['id']}/explainer").json()
    assert body["nearest_predictions"] == [] and body["differences"] == []
    assert body["comparison"] == "No relevant predictions were found for comparison."


def test_explainer_unknown_prediction_is_404(client_with):
    response = client_with(FakeRegistry()).get("/predictions/nope/explainer")
    assert response.status_code == 404


def test_explainer_before_tasks_finished_is_409(client_with):
    from final_project_mlops.domain.models import Prediction

    client = client_with(FakeRegistry())
    pending = Prediction(model=SBA, features=dict(EXAMPLE_FEATURES))
    pending.apply_score(0.4)
    with client_with.factory() as session:                                 # stored, not enriched yet
        SqlPredictionRepository(session).save(pending)
    response = client.get(f"/predictions/{pending.id}/explainer")
    assert response.status_code == 409
    assert "still being processed" in response.json()["error"]


@pytest.mark.parametrize("error, status", [
    ("NarratorTimeout", 504), ("NarratorFailed", 502), ("NarratorUnavailable", 503),
])
def test_llm_failures_are_friendly_errors(client_with, error, status):
    from final_project_mlops.domain import errors

    exc = getattr(errors, error)(f"friendly message for {error}")
    client = client_with(FakeRegistry(), narrator=FakeNarrator(error=exc))
    created = client.post(URL, json={"features": EXAMPLE_FEATURES}).json()
    response = client.get(f"/predictions/{created['id']}/explainer")
    assert response.status_code == status
    assert response.json() == {"error": f"friendly message for {error}"}


def test_explanations_are_served_concurrently(client_with):
    """Two requests that each wait 0.5 s for the LLM finish in well under 1 s together:
    the endpoint is async, so waiting does not block other requests."""
    import asyncio
    import time

    import httpx

    client = client_with(FakeRegistry(), narrator=FakeNarrator(delay=0.5))
    ids = [client.post(URL, json={"features": EXAMPLE_FEATURES}).json()["id"] for _ in range(2)]

    async def both():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            started = time.perf_counter()
            responses = await asyncio.gather(*(http.get(f"/predictions/{i}/explainer") for i in ids))
            return responses, time.perf_counter() - started

    responses, seconds = asyncio.run(both())
    assert [r.status_code for r in responses] == [200, 200]
    assert seconds < 0.9


def test_explainer_reports_copies_instead_of_comparing_them(client_with):
    """What happened live: copies of the example loan filled all neighbour slots."""
    client = client_with(FakeRegistry())
    first, *copies = [client.post(URL, json={"features": EXAMPLE_FEATURES}).json() for _ in range(3)]
    client.post(f"/predictions/{copies[0]['id']}/actual", json={"actual": "charged_off"})
    different = client.post(URL, json={"features": {**EXAMPLE_FEATURES, "urban_rural": 2.0}}).json()

    body = client.get(f"/predictions/{first['id']}/explainer").json()
    assert [n["prediction_id"] for n in body["nearest_predictions"]] == [different["id"]]
    assert body["nearest_predictions"][0]["feature_differences"] == {"urban_rural": {"this": 1.0, "neighbor": 2.0}}
    assert body["identical_inputs"] == {"count": 2, "known_outcomes": {"charged_off": 1}}
    assert "2 other stored prediction(s) have exactly the same inputs (known outcomes: 1 charged_off)" \
        in body["comparison"]
