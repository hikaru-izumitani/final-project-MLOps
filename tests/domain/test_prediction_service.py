"""Domain model and PredictionService with fake ports: no MLflow, no database, no HTTP."""
from datetime import UTC

import pytest

from final_project_mlops.domain.errors import (
    EmbeddingFailed,
    ExplanationFailed,
    InvalidFeatures,
    PredictionNotFound,
)
from final_project_mlops.domain.models import Model, Prediction
from final_project_mlops.domain.services import (
    EmbeddingService,
    ExplainerService,
    PredictionService,
)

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


class FakeExplainer:
    def __init__(self, fail: bool = False, drop: str | None = None) -> None:
        self.fail, self.drop = fail, drop

    def explain(self, model, features):
        if self.fail:
            raise ExplanationFailed("SHAP computation failed: explainer is not configured")
        values = {name: 0.1 * (i + 1) for i, name in enumerate(features)}
        if self.drop:
            values.pop(self.drop)
        return values


class FakeEmbedder:
    def __init__(self, values=(0.5, -1.0, 2.0), fail: bool = False) -> None:
        self.values, self.fail = list(values), fail

    def embed(self, model, features):
        if self.fail:
            raise EmbeddingFailed("UMAP computation failed: embedding model is not configured")
        return self.values


class FakeRepository:
    def __init__(self) -> None:
        self.rows: dict[str, Prediction] = {}

    def save(self, prediction):
        self.rows[prediction.id] = prediction

    def get(self, prediction_id):
        return self.rows.get(prediction_id)


def make_service(score=0.7, model=SBA, explainer=None, embedder=None):
    return PredictionService(FakeRegistry(score, model), FakeRepository(),
                             ExplainerService(explainer or FakeExplainer()),
                             EmbeddingService(embedder or FakeEmbedder()))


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



# ---------- SHAP ----------
def test_create_attaches_shap_for_the_positive_class():
    p = make_service().create("m", "1", dict.fromkeys(FEATURES, 1.0))
    assert len(p.shap_values) == 1
    assert p.shap_values[0].label == "charged_off"
    assert list(p.shap_values[0].shap_values) == FEATURES


def test_regression_shap_has_no_label():
    housing = Model("housing", "1", type="REGRESSION")
    p = make_service(score=2.3, model=housing).create("housing", "1", dict.fromkeys(FEATURES, 1.0))
    assert p.shap_values[0].label is None


def test_shap_failure_fails_the_request_and_saves_nothing():
    service = make_service(explainer=FakeExplainer(fail=True))
    with pytest.raises(ExplanationFailed, match="SHAP computation failed"):
        service.create("m", "1", dict.fromkeys(FEATURES, 1.0))
    assert service.repository.rows == {}


def test_explainer_returning_wrong_features_is_rejected():
    service = make_service(explainer=FakeExplainer(drop="sba_share"))
    with pytest.raises(ExplanationFailed, match="expected"):
        service.create("m", "1", dict.fromkeys(FEATURES, 1.0))


def test_explaining_without_model_is_rejected():
    with pytest.raises(ExplanationFailed):
        ExplainerService(FakeExplainer()).create_explanation(Prediction())



# ---------- UMAP embedding ----------
def test_create_attaches_embedding():
    p = make_service().create("m", "1", dict.fromkeys(FEATURES, 1.0))
    assert p.embedding_values is not None
    assert p.embedding_values.embeddings == [0.5, -1.0, 2.0]


def test_two_dimensional_embedding_is_allowed():
    p = make_service(embedder=FakeEmbedder([1.0, 2.0])).create("m", "1", dict.fromkeys(FEATURES, 1.0))
    assert p.embedding_values is not None and p.embedding_values.embeddings == [1.0, 2.0]


def test_embedding_failure_fails_the_request_and_saves_nothing():
    service = make_service(embedder=FakeEmbedder(fail=True))
    with pytest.raises(EmbeddingFailed, match="UMAP computation failed"):
        service.create("m", "1", dict.fromkeys(FEATURES, 1.0))
    assert service.repository.rows == {}


@pytest.mark.parametrize("values, text", [
    ([1.0], "expected 2 or 3 values, got 1"),
    ([1.0, 2.0, 3.0, 4.0], "expected 2 or 3 values, got 4"),
    ([1.0, float("nan"), 2.0], "non-finite"),
])
def test_bad_embedding_is_rejected(values, text):
    service = make_service(embedder=FakeEmbedder(values))
    with pytest.raises(EmbeddingFailed, match=text):
        service.create("m", "1", dict.fromkeys(FEATURES, 1.0))
    assert service.repository.rows == {}


def test_embedding_without_model_is_rejected():
    with pytest.raises(EmbeddingFailed):
        EmbeddingService(FakeEmbedder()).create_embedding(Prediction())
