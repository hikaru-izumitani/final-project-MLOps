"""Domain model and PredictionService with fake ports: no MLflow, no database, no HTTP."""
from datetime import UTC

import pytest

from final_project_mlops.domain.errors import InvalidFeatures, PredictionNotFound
from final_project_mlops.domain.models import Model, Prediction
from final_project_mlops.domain.services import PredictionService

FEATURES = ["no_emp", "gross_approved", "sba_share"]
SBA = Model("sba-default", "2", type="BINARY_CLASSIFICATION", threshold=0.5,
            labels=["paid_in_full", "charged_off"])


class FakeRegistry:
    def __init__(self, score: float = 0.7, model: Model = SBA) -> None:
        self._score, self.model = score, model
        self.seen: list[dict] = []

    def get_model(self, name, version):
        return self.model

    def feature_names(self, model):
        return FEATURES

    def score(self, model, features):
        self.seen.append(features)
        return self._score


class FakeRepository:
    def __init__(self) -> None:
        self.rows: dict[str, Prediction] = {}

    def save(self, prediction):
        self.rows[prediction.id] = prediction

    def get(self, prediction_id):
        return self.rows.get(prediction_id)


def make_service(score=0.7, model=SBA):
    return PredictionService(FakeRegistry(score, model), FakeRepository())


# ---------- the business rule ----------
@pytest.mark.parametrize("score, label", [(0.7, "charged_off"), (0.5, "charged_off"), (0.2, "paid_in_full")])
def test_classification_uses_model_threshold_and_labels(score, label):
    p = Prediction(model=SBA)
    p.apply_score(score)
    assert (p.score, p.threshold, p.label_str, p.label_numeric) == (score, 0.5, label, None)


def test_regression_stores_value_in_label_numeric():
    p = Prediction(model=Model("housing", "5", type="REGRESSION"))
    p.apply_score(2.31)
    assert (p.score, p.label_numeric, p.label_str, p.threshold) == (2.31, 2.31, None, None)


@pytest.mark.parametrize("model, score", [
    (SBA, 1.5),                                                   # not a probability
    (Model("x", "1", type="BINARY_CLASSIFICATION"), 0.4),         # no threshold or labels
])
def test_invalid_scoring_is_rejected(model, score):
    with pytest.raises(ValueError):
        Prediction(model=model).apply_score(score)


def test_prediction_without_model_cannot_be_scored():
    with pytest.raises(ValueError):
        Prediction().apply_score(0.3)


def test_timestamps_are_utc():
    p = Prediction(model=SBA)
    assert p.created is not None and p.created.tzinfo is UTC
    assert SBA.created is not None and SBA.created.tzinfo is UTC


# ---------- the use case ----------
def test_create_scores_labels_and_saves():
    service = make_service(score=0.7)
    p = service.create("sba-default", "2", {"sba_share": 0.8, "no_emp": 4.0, "gross_approved": 6e4})
    assert p.model is SBA
    assert (p.score, p.threshold, p.label_str) == (0.7, 0.5, "charged_off")
    assert service.repository.get(p.id) is p


def test_features_are_passed_in_model_order():
    service = make_service()
    service.create("m", "1", {"sba_share": 0.8, "gross_approved": 1.0, "no_emp": 2.0})
    assert list(service.registry.seen[0]) == FEATURES


def test_missing_values_are_allowed():
    p = make_service().create("m", "1", {"no_emp": None, "gross_approved": 1.0, "sba_share": 0.5})
    assert p.features["no_emp"] is None


@pytest.mark.parametrize("features, text", [
    ({"no_emp": 1.0, "gross_approved": 1.0}, r"missing features: \['sba_share'\]"),
    ({**dict.fromkeys(FEATURES, 1.0), "term_months": 84.0}, r"unknown features: \['term_months'\]"),
])
def test_feature_mismatch_is_rejected_and_not_saved(features, text):
    service = make_service()
    with pytest.raises(InvalidFeatures, match=text):
        service.create("m", "1", features)
    assert service.repository.rows == {}


def test_get_unknown_id_raises():
    with pytest.raises(PredictionNotFound):
        make_service().get("nope")
