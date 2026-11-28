"""SHAP step of a prediction (the course's explainer_service.py, without numpy or MLflow).

Kept separate from PredictionService so a background worker can later compute
SHAP for an already stored prediction with the same code.
"""
from __future__ import annotations

from final_project_mlops.domain.errors import ExplanationFailed
from final_project_mlops.domain.models import REGRESSION, Prediction, Shap
from final_project_mlops.domain.ports import Explainer


class ExplainerService:
    def __init__(self, explainer: Explainer) -> None:
        self.explainer = explainer

    def create_explanation(self, prediction: Prediction) -> Prediction:
        model = prediction.model
        if model is None:
            raise ExplanationFailed("SHAP computation failed: prediction has no model")

        values = self.explainer.explain(model, prediction.features)
        if set(values) != set(prediction.features):
            raise ExplanationFailed(
                "SHAP computation failed: explainer returned values for "
                f"{sorted(values)}, expected {sorted(prediction.features)}"
            )

        # A binary classifier's explainer explains the positive class (labels[1]);
        # a regression explainer explains the value itself.
        label = None
        if model.type != REGRESSION and model.labels:
            label = model.labels[-1]
        prediction.shap_values = [
            Shap(label=label, shap_values={name: values[name] for name in prediction.features})
        ]
        return prediction
