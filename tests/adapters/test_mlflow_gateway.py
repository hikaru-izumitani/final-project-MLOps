"""MlflowGateway against a throwaway local MLflow store (no server)."""
import mlflow
import mlflow.sklearn
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression

from final_project_mlops.adapters.mlflow_gateway import MlflowGateway
from final_project_mlops.domain.errors import ModelNotFound, RegistryUnavailable

FEATURES = ["a", "b"]
CONFIG = {
    "tiny": {
        "model_type": "BINARY_CLASSIFICATION",
        "threshold": 0.5,
        "labels": ["no", "yes"],
        "versions": {"1": {"threshold": 0.4}},       # per-version override
    },
}


@pytest.fixture(scope="module")
def gateway(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{folder / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    # keep artifacts in the temp folder, not in ./mlruns of the project
    experiment = mlflow.create_experiment("gateway-test", artifact_location=(folder / "artifacts").as_uri())
    mlflow.set_experiment(experiment_id=experiment)
    x = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 0.0, 1.0, 0.0]})
    model = LogisticRegression().fit(x, [0, 0, 1, 1])
    with mlflow.start_run():
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(x, model.predict_proba(x)),
            pyfunc_predict_fn="predict_proba",
            registered_model_name="tiny",
        )
    return MlflowGateway(uri, CONFIG)


def test_get_model_builds_domain_model_from_config(gateway):
    model = gateway.get_model("tiny", "1")
    assert (model.name, model.version, model.type) == ("tiny", "1", "BINARY_CLASSIFICATION")
    assert model.threshold == 0.4                       # version override wins
    assert model.labels == ["no", "yes"]


def test_get_model_returns_the_same_object_every_time(gateway):
    assert gateway.get_model("tiny", "1") is gateway.get_model("tiny", "1")


def test_feature_names_come_from_the_signature(gateway):
    assert gateway.feature_names(gateway.get_model("tiny", "1")) == FEATURES


def test_score_returns_probability_of_class_one(gateway):
    model = gateway.get_model("tiny", "1")
    low = gateway.score(model, {"a": 0.0, "b": 1.0})
    high = gateway.score(model, {"a": 3.0, "b": 0.0})
    assert 0.0 <= low < high <= 1.0


def test_mlflow_model_is_loaded_once(gateway, monkeypatch):
    model = gateway.get_model("tiny", "1")
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: pytest.fail("loaded again"))
    gateway.score(model, {"a": 1.0, "b": 1.0})


def test_unregistered_version_is_model_not_found(gateway):
    with pytest.raises(ModelNotFound, match="not registered"):
        gateway.get_model("tiny", "99")


def test_unconfigured_name_is_model_not_found(gateway):
    with pytest.raises(ModelNotFound, match="not configured"):
        gateway.get_model("unknown-model", "1")


def test_other_registry_errors_are_unavailable(monkeypatch):
    def broken(uri):
        raise MlflowException("connection refused")      # INTERNAL_ERROR, not a missing model
    monkeypatch.setattr(mlflow.pyfunc, "load_model", broken)
    with pytest.raises(RegistryUnavailable):
        MlflowGateway("http://127.0.0.1:9", CONFIG).get_model("tiny", "1")
