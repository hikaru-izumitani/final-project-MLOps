"""MlflowGateway against a throwaway local MLflow store (no server)."""
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.pyfunc import PythonModel
from sklearn.linear_model import LogisticRegression

from final_project_mlops.adapters.mlflow_gateway import MlflowGateway, one_row
from final_project_mlops.domain.errors import (
    EmbeddingFailed,
    ExplanationFailed,
    ModelNotFound,
    RegistryUnavailable,
)

FEATURES = ["a", "b"]
CONFIG = {
    "tiny": {
        "model_type": "BINARY_CLASSIFICATION",
        "threshold": 0.5,
        "labels": ["no", "yes"],
        "versions": {
            "1": {"threshold": 0.4, "explainer_path": "tiny-explainer/1",
                  "embedding_path": "tiny-umap/1"},
            "99": {},                                 # enabled, but never registered
        },
    },
    "tiny-no-explainer": {"model_type": "BINARY_CLASSIFICATION", "threshold": 0.5,
                          "labels": ["no", "yes"], "versions": {"1": {}}},
    "tiny-broken-path": {"model_type": "BINARY_CLASSIFICATION", "threshold": 0.5,
                         "labels": ["no", "yes"], "explainer_path": "missing-explainer/1",
                         "embedding_path": "missing-umap/1",
                         "versions": {"1": {}}},
}


class LinearShap(PythonModel):
    """Stand-in explainer: contribution = 2 * a, -1 * b (like the course's SHAPModel,
    it returns a 2-D array, one row per input row)."""

    def predict(self, context, model_input: pd.DataFrame, params=None):
        return np.column_stack([2 * model_input["a"], -1 * model_input["b"]])


class LinearUmap(PythonModel):
    """Stand-in UMAP: (a + b, a - b, 0), returned as a DataFrame like the SBA EmbeddingModel."""

    def predict(self, context, model_input: pd.DataFrame, params=None):
        a, b = model_input["a"], model_input["b"]
        return pd.DataFrame({"x": a + b, "y": a - b, "z": 0.0 * a})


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
        for name in ["tiny-no-explainer", "tiny-broken-path"]:
            mlflow.sklearn.log_model(model, name=name, signature=infer_signature(x, model.predict_proba(x)),
                                     pyfunc_predict_fn="predict_proba", registered_model_name=name)
        mlflow.pyfunc.log_model(name="explainer", python_model=LinearShap(),
                                signature=infer_signature(x, np.zeros((4, 2))),
                                input_example=x.head(2),
                                registered_model_name="tiny-explainer")
        mlflow.pyfunc.log_model(name="umap", python_model=LinearUmap(),
                                signature=infer_signature(x, pd.DataFrame({"x": [0.0], "y": [0.0], "z": [0.0]})),
                                input_example=x.head(2),
                                registered_model_name="tiny-umap")
    return MlflowGateway(uri, CONFIG)


def test_get_model_builds_domain_model_from_config(gateway):
    model = gateway.get_model("tiny", "1")
    assert model.id == "tiny:1"                         # stable across restarts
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


def test_enabled_but_unregistered_version_is_model_not_found(gateway):
    with pytest.raises(ModelNotFound, match="not registered"):
        gateway.get_model("tiny", "99")


def test_version_not_listed_in_config_is_rejected_without_loading(gateway, monkeypatch):
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: pytest.fail("must not load"))
    with pytest.raises(ModelNotFound, match=r"version '2' is not enabled .*enabled: \['1', '99'\]"):
        gateway.get_model("tiny", "2")


def test_unconfigured_name_is_model_not_found(gateway):
    with pytest.raises(ModelNotFound, match="not configured"):
        gateway.get_model("unknown-model", "1")


def test_other_registry_errors_are_unavailable(monkeypatch):
    def broken(uri):
        raise MlflowException("connection refused")      # INTERNAL_ERROR, not a missing model
    monkeypatch.setattr(mlflow.pyfunc, "load_model", broken)
    with pytest.raises(RegistryUnavailable):
        MlflowGateway("http://127.0.0.1:9", CONFIG).get_model("tiny", "1")



# ---------- SHAP ----------
def test_explain_maps_values_to_feature_names(gateway):
    values = gateway.explain(gateway.get_model("tiny", "1"), {"a": 1.5, "b": 3.0})
    assert values == {"a": 3.0, "b": -3.0}


def test_explainer_is_loaded_once(gateway, monkeypatch):
    model = gateway.get_model("tiny", "1")
    gateway.explain(model, {"a": 1.0, "b": 1.0})
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: pytest.fail("loaded again"))
    gateway.explain(model, {"a": 2.0, "b": 2.0})


def test_model_without_explainer_is_explanation_failed(gateway):
    with pytest.raises(ExplanationFailed, match="explainer is not configured for model 'tiny-no-explainer'"):
        gateway.explain(gateway.get_model("tiny-no-explainer", "1"), {"a": 1.0, "b": 1.0})


def test_unregistered_explainer_is_explanation_failed(gateway):
    with pytest.raises(ExplanationFailed, match="'missing-explainer/1' is not registered"):
        gateway.explain(gateway.get_model("tiny-broken-path", "1"), {"a": 1.0, "b": 1.0})


def test_error_inside_shap_is_explanation_failed(gateway, monkeypatch):
    model = gateway.get_model("tiny", "1")
    explainer = gateway._load_explainer("tiny-explainer/1")
    monkeypatch.setattr(explainer, "predict", lambda row: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(ExplanationFailed, match="SHAP computation failed: boom"):
        gateway.explain(model, {"a": 1.0, "b": 1.0})


@pytest.mark.parametrize("raw", [
    np.array([[0.1, 0.2, 0.3]]),                                  # (rows, features)
    np.array([[[9, 0.1], [9, 0.2], [9, 0.3]]])[:, :, 1],          # positive class picked upstream
    [np.zeros((1, 3)), np.array([[0.1, 0.2, 0.3]])],              # list per class -> last class
    pd.DataFrame([[0.1, 0.2, 0.3]], columns=["x", "y", "z"]),     # DataFrame (SBA explainer)
    np.array([0.1, 0.2, 0.3]),                                    # already 1-D
])
def test_one_row_normalises_explainer_output(raw):
    assert one_row(raw, 3) == pytest.approx([0.1, 0.2, 0.3])


def test_one_row_takes_first_row_of_3d_output():
    raw = np.array([[[0.1, 0.9], [0.2, 0.8]]])                    # (rows, features, classes)
    assert one_row(raw, 2).shape == (2,)


# ---------- UMAP embedding ----------
def test_embed_returns_coordinates_of_the_row(gateway):
    assert gateway.embed(gateway.get_model("tiny", "1"), {"a": 2.0, "b": 0.5}) == [2.5, 1.5, 0.0]


def test_embedding_model_is_loaded_once(gateway, monkeypatch):
    model = gateway.get_model("tiny", "1")
    gateway.embed(model, {"a": 1.0, "b": 1.0})
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: pytest.fail("loaded again"))
    gateway.embed(model, {"a": 2.0, "b": 2.0})


def test_model_without_embedding_is_embedding_failed(gateway):
    with pytest.raises(EmbeddingFailed, match="embedding model is not configured for model 'tiny-no-explainer'"):
        gateway.embed(gateway.get_model("tiny-no-explainer", "1"), {"a": 1.0, "b": 1.0})


def test_unregistered_embedding_is_embedding_failed(gateway):
    with pytest.raises(EmbeddingFailed, match="'missing-umap/1' is not registered"):
        gateway.embed(gateway.get_model("tiny-broken-path", "1"), {"a": 1.0, "b": 1.0})


def test_error_inside_umap_is_embedding_failed(gateway, monkeypatch):
    model = gateway.get_model("tiny", "1")
    embedder = gateway._embedder_for(model)
    monkeypatch.setattr(embedder, "predict", lambda row: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(EmbeddingFailed, match="UMAP computation failed: boom"):
        gateway.embed(model, {"a": 1.0, "b": 1.0})


def test_other_registry_errors_on_embedding_are_unavailable(gateway, monkeypatch):
    fresh = MlflowGateway(gateway.tracking_uri, CONFIG)
    model = fresh.get_model("tiny", "1")

    def broken(uri):
        raise MlflowException("connection refused")

    monkeypatch.setattr(mlflow.pyfunc, "load_model", broken)
    with pytest.raises(RegistryUnavailable):
        fresh.embed(model, {"a": 1.0, "b": 1.0})


# ---------- warm-up ----------
def test_warm_up_loads_configured_versions_and_skips_missing_ones(gateway, caplog):
    config = {
        "tiny": {**CONFIG["tiny"], "versions": {"1": CONFIG["tiny"]["versions"]["1"], "7": {}}},
        "tiny-no-explainer": {**CONFIG["tiny-no-explainer"], "versions": {}},  # none enabled: not warmed
    }
    fresh = MlflowGateway(gateway.tracking_uri, config)
    caplog.set_level("INFO", logger="final_project_mlops.adapters.mlflow_gateway")

    report = fresh.warm_up()

    assert [(r["model"], r["version"]) for r in report] == [("tiny", "1"), ("tiny", "7")]
    assert report[0]["status"] == "ok"
    assert report[1]["status"].startswith("skipped:") and "not registered" in report[1]["status"]
    assert ("tiny", "1") in fresh._loaded and "tiny-explainer/1" in fresh._explainers
    assert "tiny-umap/1" in fresh._embedders              # loaded and run once (numba JIT)
    assert any("warm-up tiny:1 ok" in r.getMessage() for r in caplog.records)
