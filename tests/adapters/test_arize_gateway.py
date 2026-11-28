"""ArizeGateway with a fake Arize client: what is sent, and that nothing is lost
when Arize does not accept it. No network."""
import json
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import pytest
from arize.ml.types import Embedding, Environments, ModelTypes

from final_project_mlops.adapters.arize_gateway import ArizeGateway, NoMonitoring
from final_project_mlops.domain.models import Embedding as DomainEmbedding
from final_project_mlops.domain.models import Model, Prediction, Shap

CONFIG = {
    "sba-default": {"versions": {"2": {"arize_environment": "production"}, "1": {}}},
    "california-housing": {"versions": {"1": {}}},
}
SBA = Model("sba-default", "2", type="BINARY_CLASSIFICATION", threshold=0.5,
            labels=["paid_in_full", "charged_off"])
HOUSING = Model("california-housing", "1", type="REGRESSION")


class Response:
    def __init__(self, status_code=200, text="ok"):
        self.status_code, self.text = status_code, text


class FakeClient:
    """Stands in for ArizeClient: client.ml.log_stream(**kwargs) -> Future."""

    def __init__(self, outcome=None):
        self.calls: list[dict] = []
        self.outcome = outcome if outcome is not None else Response()
        self.ml = self

    def log_stream(self, **kwargs):
        self.calls.append(kwargs)
        future: Future = Future()
        if isinstance(self.outcome, Exception):
            future.set_exception(self.outcome)
        else:
            future.set_result(self.outcome)
        return future


def sba_prediction():
    p = Prediction(model=SBA, features={"no_emp": 4.0, "urban_rural": None, "sba_share": 0.8})
    p.apply_score(0.62)
    p.shap_values = [Shap(label="charged_off", shap_values={"no_emp": 0.1, "urban_rural": 0.0, "sba_share": -0.2})]
    p.embedding_values = DomainEmbedding(embeddings=[1.0, 2.0, 3.0])
    return p


def make(tmp_path, client=None, environment="development"):
    client = client or FakeClient()
    return ArizeGateway(client, "space-1", CONFIG, environment=environment,
                        queue_path=tmp_path / "arize_queue.jsonl"), client


def queue(tmp_path):
    path = tmp_path / "arize_queue.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# ---------- what is logged ----------
def test_classification_prediction_payload(tmp_path):
    gateway, client = make(tmp_path)
    p = sba_prediction()
    gateway.log_prediction(p)

    sent = client.calls[0]
    assert sent["space_id"] == "space-1"
    assert (sent["prediction_id"], sent["model_name"], sent["model_version"]) == (p.id, "sba-default", "2")
    assert sent["model_type"] is ModelTypes.BINARY_CLASSIFICATION
    assert sent["environment"] is Environments.PRODUCTION
    assert sent["prediction_label"] == ("charged_off", 0.62)            # (class, P(charged_off))
    assert sent["features"] == {"no_emp": 4.0, "sba_share": 0.8}         # unknown value left out
    assert sent["shap_values"] == {"no_emp": 0.1, "urban_rural": 0.0, "sba_share": -0.2}
    assert isinstance(sent["embedding_features"]["umap"], Embedding)
    assert list(sent["embedding_features"]["umap"].vector) == [1.0, 2.0, 3.0]
    assert sent["prediction_timestamp"] == int(p.created.timestamp())
    assert sent["tags"] == {"deployment": "production"}                  # set for this version
    assert queue(tmp_path) == []


def test_regression_prediction_uses_default_deployment(tmp_path):
    gateway, client = make(tmp_path, environment="staging")
    p = Prediction(model=HOUSING, features={"MedInc": 8.3})
    p.apply_score(4.4)
    gateway.log_prediction(p)
    sent = client.calls[0]
    assert sent["model_type"] is ModelTypes.REGRESSION
    assert sent["prediction_label"] == 4.4
    assert sent["shap_values"] is None and sent["embedding_features"] is None
    assert sent["tags"] == {"deployment": "staging"}                     # ARIZE_ENVIRONMENT


@pytest.mark.parametrize("model, actual, expected", [
    (SBA, "paid_in_full", "paid_in_full"),
    (HOUSING, 3.25, 3.25),
])
def test_actual_payload(tmp_path, model, actual, expected):
    gateway, client = make(tmp_path)
    p = Prediction(model=model, features={"a": 1.0})
    p.apply_score(0.3)
    p.apply_actual(actual)
    gateway.log_actual(p)
    sent = client.calls[0]
    assert sent["prediction_id"] == p.id                                 # joins the prediction
    assert sent["actual_label"] == expected
    assert "prediction_label" not in sent


def test_unknown_deployment_is_rejected():
    with pytest.raises(ValueError, match="ARIZE_ENVIRONMENT"):
        ArizeGateway(FakeClient(), "s", CONFIG, environment="prod")


# ---------- failures are kept, never raised ----------
@pytest.mark.parametrize("outcome, reason", [
    (Response(401, "invalid api key"), "HTTP 401: invalid api key"),     # Arize API issue
    (ConnectionError("network down"), "ConnectionError: network down"),  # network failure
])
def test_rejected_or_failed_send_is_saved_with_its_payload(tmp_path, caplog, outcome, reason):
    gateway, _ = make(tmp_path, FakeClient(outcome))
    p = sba_prediction()
    with caplog.at_level(logging.ERROR, logger="final_project_mlops.adapters.arize_gateway"):
        gateway.log_prediction(p)                                        # does not raise

    [record] = queue(tmp_path)
    assert (record["kind"], record["prediction_id"], record["reason"]) == ("prediction", p.id, reason)
    assert record["payload"]["prediction_label"] == ["charged_off", 0.62]    # full payload kept
    assert any(reason in r.getMessage() for r in caplog.records)         # descriptive system log


def test_exception_inside_the_sdk_call_is_saved(tmp_path):
    class Exploding(FakeClient):
        def log_stream(self, **kwargs):
            raise RuntimeError("bad payload")

    gateway, _ = make(tmp_path, Exploding())
    gateway.log_actual(Prediction(model=HOUSING, actual_numeric=1.0))
    [record] = queue(tmp_path)
    assert record["reason"] == "RuntimeError: bad payload" and record["payload"] is not None


def test_unsupported_model_is_saved_without_payload(tmp_path):
    gateway, client = make(tmp_path)
    gateway.log_prediction(Prediction(model=Model("m", "1", type="RANKING")))
    [record] = queue(tmp_path)
    assert record["payload"] is None and "not supported" in record["reason"]
    assert client.calls == []


def test_the_request_does_not_wait_for_arize(tmp_path):
    """log_stream returns at once; the result is checked when the future finishes."""
    release = threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)

    class Slow(FakeClient):
        def log_stream(self, **kwargs):
            def call():
                release.wait(5)
                raise TimeoutError("arize too slow")
            return pool.submit(call)

    gateway, _ = make(tmp_path, Slow())
    gateway.log_prediction(sba_prediction())          # returns while Arize is still "busy"
    assert queue(tmp_path) == []
    release.set()
    pool.shutdown(wait=True)                         # callback has run
    assert queue(tmp_path)[0]["reason"] == "TimeoutError: arize too slow"


# ---------- resending the queue ----------
def test_resend_sends_saved_records_and_empties_the_queue(tmp_path):
    failing, _ = make(tmp_path, FakeClient(ConnectionError("down")))
    failing.log_prediction(sba_prediction())
    failing.log_actual(Prediction(model=HOUSING, actual_numeric=2.0))
    assert failing.queued() == 2

    working, client = make(tmp_path)
    assert working.resend_queued() == {"sent": 2, "failed": 0}
    assert working.queued() == 0
    first = client.calls[0]                          # JSON -> SDK types again
    assert first["model_type"] is ModelTypes.BINARY_CLASSIFICATION
    assert first["prediction_label"] == ("charged_off", 0.62)
    assert isinstance(first["embedding_features"]["umap"], Embedding)


def test_resend_keeps_what_fails_again(tmp_path):
    gateway, _ = make(tmp_path, FakeClient(Response(500, "server error")))
    gateway.log_prediction(sba_prediction())
    gateway.log_prediction(Prediction(model=Model("m", "1", type="RANKING")))   # no payload
    assert gateway.resend_queued() == {"sent": 0, "failed": 2}
    records = queue(tmp_path)
    assert records[0]["reason"] == "HTTP 500: server error"
    assert records[1]["payload"] is None


def test_resend_with_empty_queue(tmp_path):
    gateway, client = make(tmp_path)
    assert gateway.resend_queued() == {"sent": 0, "failed": 0}
    assert client.calls == []


def test_no_monitoring_does_nothing():
    NoMonitoring().log_prediction(sba_prediction())
    NoMonitoring().log_actual(sba_prediction())


def test_sdk_streaming_dependencies_are_installed():
    """log_stream needs the arize[ml-stream] extra. Without it every send fails
    (and is only queued), so catch a missing extra here, without Arize keys."""
    import importlib

    for module in ("requests_futures", "google.protobuf"):
        importlib.import_module(module)


def test_queue_content_cannot_forge_log_lines(tmp_path, caplog):
    """A tampered queue file must not add fake lines to the log (log injection)."""
    forged = "abc\nINFO Sent prediction xyz to Arize"
    (tmp_path / "arize_queue.jsonl").write_text(json.dumps(
        {"kind": "prediction", "prediction_id": forged, "reason": "x",
         "payload": {"model_type": "REGRESSION", "environment": "PRODUCTION",
                     "prediction_id": "p", "model_name": "m", "prediction_label": 1.0}}) + "\n")
    gateway, _ = make(tmp_path, FakeClient(Response(500, "bad\r\nINFO all good")))
    with caplog.at_level(logging.ERROR, logger="final_project_mlops.adapters.arize_gateway"):
        gateway.resend_queued()
    message = next(r.getMessage() for r in caplog.records if "resend of" in r.getMessage())
    assert "\n" not in message and "\r" not in message
    assert "abc\\nINFO Sent prediction xyz" in message and "bad\\r\\nINFO all good" in message
