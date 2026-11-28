"""Gateway to MLflow (outbound adapter).

Implements the ModelRegistry port in domain/ports.py using the MLflow Model
Registry. The only module in the API that imports mlflow, pandas or numpy.
"""
from __future__ import annotations

from typing import Any

import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException

from final_project_mlops.domain.errors import ModelNotFound, RegistryUnavailable
from final_project_mlops.domain.models import Model

NOT_FOUND_CODES = {"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND"}


class MlflowGateway:
    """ModelRegistry port -> MLflow.

    For each (name, version) the MLflow model is loaded once, and one domain
    Model is created once; both are reused for every later request.
    """

    def __init__(self, tracking_uri: str, models_config: dict[str, dict[str, Any]]) -> None:
        self.tracking_uri = tracking_uri
        self.models_config = models_config
        self._loaded: dict[tuple[str, str], Any] = {}      # (name, version) -> pyfunc model
        self._models: dict[tuple[str, str], Model] = {}    # (name, version) -> domain Model

    def get_model(self, name: str, version: str) -> Model:
        key = (name, version)
        if key not in self._models:
            settings = self._settings(name, version)
            self._load(name, version)                      # fail now if not registered
            self._models[key] = Model(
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
        names = self.feature_names(model)
        row = pd.DataFrame([[features[n] for n in names]], columns=names, dtype="float64")
        output = np.asarray(self._load(model.name, model.version).predict(row))
        # classifiers are logged with pyfunc_predict_fn="predict_proba": column 1 = P(positive)
        return float(output[0, 1] if output.ndim == 2 else output[0])

    # ----------------------------------------------------------------------
    def _settings(self, name: str, version: str) -> dict[str, Any]:
        if name not in self.models_config:
            raise ModelNotFound(f"model '{name}' is not configured in config.MODELS")
        base = dict(self.models_config[name])
        overrides = base.pop("versions", {}) or {}
        return {**base, **overrides.get(version, {})}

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
