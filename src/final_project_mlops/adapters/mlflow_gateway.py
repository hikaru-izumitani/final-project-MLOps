"""Gateway to MLflow (outbound adapter).

Implements three ports from domain/ports.py using the MLflow Model Registry:
    ModelRegistry   the model itself       (models:/<name>/<version>)
    Explainer       its SHAP explainer     (models:/<explainer_path> from config.MODELS)
    Embedder        its UMAP model         (models:/<embedding_path> from config.MODELS)
The only module in the API that imports mlflow, pandas or numpy.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException

from final_project_mlops.domain.errors import (
    EmbeddingFailed,
    ExplanationFailed,
    ModelNotFound,
    RegistryUnavailable,
)
from final_project_mlops.domain.models import Model

NOT_FOUND_CODES = {"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND"}

logger = logging.getLogger(__name__)


class MlflowGateway:
    """ModelRegistry, Explainer and Embedder ports -> MLflow.

    For each (name, version) the MLflow model, its explainer, its UMAP model and
    one domain Model are each created once and reused for every later request (no reload, no
    re-download: this is the caching the SHAP user story asks for).
    """

    def __init__(self, tracking_uri: str, models_config: dict[str, dict[str, Any]]) -> None:
        self.tracking_uri = tracking_uri
        self.models_config = models_config
        self._loaded: dict[tuple[str, str], Any] = {}      # (name, version) -> pyfunc model
        self._models: dict[tuple[str, str], Model] = {}    # (name, version) -> domain Model
        self._explainers: dict[str, Any] = {}               # explainer_path -> pyfunc explainer
        self._embedders: dict[str, Any] = {}                # embedding_path -> pyfunc UMAP

    def get_model(self, name: str, version: str) -> Model:
        key = (name, version)
        if key not in self._models:
            settings = self._settings(name, version)
            self._load(name, version)                      # fail now if not registered
            self._models[key] = Model(
                id=f"{name}:{version}",                  # same id for the same model, always
                name=name,
                version=version,
                type=settings.get("model_type"),
                threshold=settings.get("threshold"),
                labels=settings.get("labels"),
            )
        return self._models[key]

    def feature_names(self, model: Model) -> list[str]:
        schema = self._load(model.name, model.version).metadata.get_input_schema()
        if schema is None:
            raise ModelNotFound(f"model '{model.name}' version '{model.version}' has no input signature")
        return list(schema.input_names())

    def score(self, model: Model, features: dict[str, float | None]) -> float:
        output = np.asarray(self._load(model.name, model.version).predict(self._row(model, features)))
        # classifiers are logged with pyfunc_predict_fn="predict_proba": column 1 = P(positive)
        return float(output[0, 1] if output.ndim == 2 else output[0])

    def explain(self, model: Model, features: dict[str, float | None]) -> dict[str, float]:
        explainer_path = self._settings(model.name, model.version).get("explainer_path")
        if not explainer_path:
            raise ExplanationFailed(
                "SHAP computation failed: explainer is not configured for "
                f"model '{model.name}' version '{model.version}'"
            )
        explainer = self._load_explainer(explainer_path)
        names = self.feature_names(model)
        try:
            raw = explainer.predict(self._row(model, features))
        except Exception as error:      # any failure inside SHAP becomes a domain error
            raise ExplanationFailed(f"SHAP computation failed: {error}") from error
        values = one_row(raw, len(names))
        if len(values) != len(names):
            raise ExplanationFailed(
                f"SHAP computation failed: expected {len(names)} values, got {len(values)}"
            )
        return {name: float(value) for name, value in zip(names, values, strict=True)}

    def embed(self, model: Model, features: dict[str, float | None]) -> list[float]:
        embedder = self._embedder_for(model)
        try:
            raw = embedder.predict(self._row(model, features))
        except Exception as error:      # any failure inside UMAP becomes a domain error
            raise EmbeddingFailed(f"UMAP computation failed: {error}") from error
        values = np.asarray(raw, dtype=float)
        # (rows, n_components) array or DataFrame -> first row
        return [float(value) for value in (values[0] if values.ndim == 2 else values.reshape(-1))]

    def warm_up(self) -> list[dict[str, Any]]:
        """Load every model version listed in config.MODELS, its explainer and its
        UMAP model now instead of on the first request. UMAP also runs one transform
        on a row of zeros: its first transform compiles with numba, which takes
        seconds. A version that fails is reported and skipped, so one missing model
        does not stop the API from starting."""
        report: list[dict[str, Any]] = []
        for name, settings in self.models_config.items():
            for version in (settings.get("versions") or {}):
                started = time.perf_counter()
                try:
                    model = self.get_model(name, version)
                    self.feature_names(model)
                    explainer_path = self._settings(name, version).get("explainer_path")
                    if explainer_path:
                        self._load_explainer(explainer_path)
                    if self._settings(name, version).get("embedding_path"):
                        self.embed(model, dict.fromkeys(self.feature_names(model), 0.0))
                    status = "ok"
                except (ModelNotFound, ExplanationFailed, EmbeddingFailed, RegistryUnavailable) as error:
                    status = f"skipped: {error}"
                seconds = round(time.perf_counter() - started, 2)
                report.append({"model": name, "version": version, "status": status, "seconds": seconds})
                logger.info("warm-up %s:%s %s (%.2fs)", name, version, status, seconds)
        return report

    # ----------------------------------------------------------------------
    def _settings(self, name: str, version: str) -> dict[str, Any]:
        """Settings for one model version. Only versions listed under "versions" in
        config.MODELS are served: anything else is rejected before touching MLflow."""
        if name not in self.models_config:
            raise ModelNotFound(f"model '{name}' is not configured in config.MODELS")
        base = dict(self.models_config[name])
        versions = base.pop("versions", None) or {}
        if version not in versions:
            raise ModelNotFound(
                f"model '{name}' version '{version}' is not enabled in config.MODELS "
                f"(enabled: {sorted(versions)})"
            )
        return {**base, **(versions[version] or {})}

    def _row(self, model: Model, features: dict[str, float | None]) -> pd.DataFrame:
        names = self.feature_names(model)
        return pd.DataFrame([[features[n] for n in names]], columns=names, dtype="float64")

    def _embedder_for(self, model: Model) -> Any:
        embedding_path = self._settings(model.name, model.version).get("embedding_path")
        if not embedding_path:
            raise EmbeddingFailed(
                "UMAP computation failed: embedding model is not configured for "
                f"model '{model.name}' version '{model.version}'"
            )
        if embedding_path not in self._embedders:
            mlflow.set_tracking_uri(self.tracking_uri)
            try:
                self._embedders[embedding_path] = mlflow.pyfunc.load_model(f"models:/{embedding_path}")
            except MlflowException as error:
                if error.error_code in NOT_FOUND_CODES:
                    raise EmbeddingFailed(
                        f"UMAP computation failed: embedding model '{embedding_path}' is not registered"
                    ) from error
                raise RegistryUnavailable(f"MLflow registry error: {error}") from error
        return self._embedders[embedding_path]

    def _load_explainer(self, explainer_path: str) -> Any:
        if explainer_path not in self._explainers:
            mlflow.set_tracking_uri(self.tracking_uri)
            try:
                self._explainers[explainer_path] = mlflow.pyfunc.load_model(f"models:/{explainer_path}")
            except MlflowException as error:
                if error.error_code in NOT_FOUND_CODES:
                    raise ExplanationFailed(
                        f"SHAP computation failed: explainer '{explainer_path}' is not registered"
                    ) from error
                raise RegistryUnavailable(f"MLflow registry error: {error}") from error
        return self._explainers[explainer_path]

    def _load(self, name: str, version: str) -> Any:
        key = (name, version)
        if key not in self._loaded:
            mlflow.set_tracking_uri(self.tracking_uri)
            try:
                self._loaded[key] = mlflow.pyfunc.load_model(f"models:/{name}/{version}")
            except MlflowException as error:
                if error.error_code in NOT_FOUND_CODES:
                    raise ModelNotFound(f"model '{name}' version '{version}' is not registered") from error
                raise RegistryUnavailable(f"MLflow registry error: {error}") from error
        return self._loaded[key]


def one_row(raw: Any, n_features: int) -> np.ndarray:
    """SHAP values for the first row as a 1-D array, whatever shape the explainer returns.

    From the course's explainer_service._one_row:
        list of arrays (one per class)  -> take the last class (the positive one)
        (rows, features, classes)       -> first row
        (rows, features)                -> first row
        DataFrame                       -> its values
    """
    if isinstance(raw, list):
        raw = raw[-1]
    values = np.asarray(raw, dtype=float)
    if values.ndim == 3:
        values = values[0]
    if values.ndim == 2:
        values = values[0] if values.shape[0] == 1 or values.shape[1] == n_features else values.reshape(-1)
    else:
        values = values.reshape(-1)
    return values
