"""Use cases (the course's services/ folder).

    prediction_service.py   PredictionService: validate -> score -> explain -> save
    explainer_service.py    ExplainerService: SHAP values -> Shap

The course's inference_service.py has no counterpart here: running the model is
the gateway's job (MlflowGateway.score) and turning the score into a label is a
domain rule (Prediction.apply_score).
"""
from final_project_mlops.domain.services.explainer_service import ExplainerService
from final_project_mlops.domain.services.prediction_service import PredictionService

__all__ = ["ExplainerService", "PredictionService"]
