"""generate_regression_model.main() end to end against a throwaway MLflow store,
with synthetic data in place of the California housing download."""
from contextlib import contextmanager

import mlflow
import numpy as np
import pandas as pd
import pytest

import final_project_mlops.training.generate_regression_model as reg
from final_project_mlops import bootstrap
from final_project_mlops.adapters.arize_gateway import NoMonitoring
from final_project_mlops.adapters.celery_gateway import CeleryTaskQueue
from final_project_mlops.adapters.db.repository import (
    SqlPredictionRepository,
    make_session_factory,
)
from final_project_mlops.adapters.mlflow_gateway import MlflowGateway
from final_project_mlops.config import MODELS
from final_project_mlops.domain.services import (
    EmbeddingService,
    EnrichmentService,
    ExplainerService,
    PredictionService,
)

COLUMNS = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
           "Population", "AveOccup", "Latitude", "Longitude"]


def synthetic_housing(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(COLUMNS))), columns=COLUMNS)
    y = pd.Series(2.0 + 0.8 * X["MedInc"] - 0.1 * X["HouseAge"] + rng.normal(0, 0.1, n))
    return X, y


@pytest.fixture
def registered(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)                       # artifacts go to tmp_path/mlruns
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setattr(reg, "TRACKING_URI", uri)
    monkeypatch.setattr(reg, "load_data", synthetic_housing)
    reg.main()
    return uri, capsys.readouterr().out


def test_main_registers_model_explainer_and_embedding(registered):
    uri, out = registered
    mlflow.set_tracking_uri(uri)
    x = synthetic_housing(5, seed=1)[0]

    values = mlflow.pyfunc.load_model("models:/california-housing/1").predict(x)
    assert np.asarray(values).shape == (5,)                         # one value per row

    shap_values = mlflow.pyfunc.load_model("models:/california-housing-explainer/1").predict(x)
    assert np.asarray(shap_values).shape == (5, len(COLUMNS))

    coords = mlflow.pyfunc.load_model("models:/california-housing-umap/1").predict(x)
    assert np.asarray(coords).shape == (5, 3)

    assert "Registered california-housing version 1" in out
    assert '"california-housing": {"model_type": "REGRESSION"}' in out


def test_api_service_serves_the_regression_model(registered, monkeypatch):
    """The registered model, explainer and UMAP model go through the real MLflow
    gateway, the domain, the Celery tasks (run eagerly) and SQLite: the value lands
    in score and label_numeric, SHAP in shap_values, UMAP in embedding_values."""
    uri, _ = registered
    gateway = MlflowGateway(uri, MODELS)
    factory = make_session_factory("sqlite://")

    @contextmanager
    def worker_service():
        with factory() as session:
            yield EnrichmentService(gateway, SqlPredictionRepository(session), ExplainerService(gateway),
                                    EmbeddingService(gateway), NoMonitoring())

    monkeypatch.setattr(bootstrap, "enrichment_service", worker_service)
    service = PredictionService(gateway, SqlPredictionRepository(factory()), CeleryTaskQueue(),
                                NoMonitoring())
    features = synthetic_housing(1, seed=2)[0].iloc[0].to_dict()

    job = service.create("california-housing", "1", features, block=True)
    assert job.complete is True
    p = job.prediction

    mlflow.set_tracking_uri(uri)
    expected = float(mlflow.pyfunc.load_model("models:/california-housing/1").predict(
        pd.DataFrame([features], columns=COLUMNS))[0])
    assert p.model is not None and p.model.type == "REGRESSION"
    assert p.score == pytest.approx(expected)
    assert p.label_numeric == pytest.approx(expected)
    assert (p.label_str, p.threshold) == (None, None)

    # SHAP from california-housing-explainer/1 (config.MODELS), one value per feature
    assert p.shap_values[0].label is None
    assert list(p.shap_values[0].shap_values) == COLUMNS

    # UMAP from california-housing-umap/1 (config.MODELS): same coordinates as calling it directly
    direct = np.asarray(mlflow.pyfunc.load_model("models:/california-housing-umap/1").predict(
        pd.DataFrame([features], columns=COLUMNS)))[0]
    assert p.embedding_values is not None
    assert p.embedding_values.embeddings == pytest.approx(direct.tolist())
