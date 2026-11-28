"""Domain model, PredictionService and EnrichmentService with fake ports:
no MLflow, no database, no Celery, no HTTP.

InlineTaskQueue stands in for Celery: it runs the real EnrichmentService when the
caller waits (block=True), or later via run_pending() (block=False), the way a
worker would.
"""
from datetime import UTC

import pytest

from final_project_mlops.domain.errors import (
    EmbeddingFailed,
    ExplanationFailed,
    InvalidActual,
    InvalidFeatures,
    PredictionNotFound,
)
from final_project_mlops.domain.models import Embedding, Model, Prediction, TaskStatus
from final_project_mlops.domain.services import (
    EmbeddingService,
    EnrichmentService,
    ExplainerService,
    PredictionService,
)

FEATURES = ["no_emp", "gross_approved", "sba_share"]
SBA = Model("sba-default", "2", type="BINARY_CLASSIFICATION", threshold=0.5,
            labels=["paid_in_full", "charged_off"])
HOUSING = Model("housing", "1", type="REGRESSION")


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
        self.calls = 0

    def explain(self, model, features):
        self.calls += 1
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


class FakeMonitor:
    def __init__(self) -> None:
        self.predictions: list[Prediction] = []
        self.actuals: list[Prediction] = []

    def log_prediction(self, prediction):
        self.predictions.append(prediction)

    def log_actual(self, prediction):
        self.actuals.append(prediction)


class FakeRepository:
    def __init__(self) -> None:
        self.rows: dict[str, Prediction] = {}
        self.writes: list[str] = []

    def save(self, prediction):
        self.rows[prediction.id] = prediction
        self.writes.append("save")

    def get(self, prediction_id):
        return self.rows.get(prediction_id)

    def add_shap(self, prediction):
        self.writes.append("shap")
        return True

    def add_embedding(self, prediction):
        self.writes.append("embedding")
        return True

    def update_actual(self, prediction):
        self.writes.append("actual")


class InlineTaskQueue:
    """TaskQueue that runs the enrichment in-process, like a worker would."""

    def __init__(self, enrichment: EnrichmentService, finishes: bool = True) -> None:
        self.enrichment, self.finishes = enrichment, finishes
        self.pending: list[str] = []
        self.states: dict[str, str] = {}

    def enqueue_enrichment(self, prediction_id):
        self.pending.append(prediction_id)
        tasks = {role: f"{prediction_id}-{role}" for role in ("explanation", "embedding", "monitoring")}
        self.states.update(dict.fromkeys(tasks.values(), "PENDING"))
        return tasks

    def wait(self, tasks, timeout):
        if not self.finishes:                    # a slow worker: time out
            return False
        self.run_pending()
        return True

    def run_pending(self):
        """explain + embed; monitor only if both succeeded (the chord). Errors propagate."""
        while self.pending:
            pid = self.pending.pop(0)
            for role, work in (("explanation", self.enrichment.explain), ("embedding", self.enrichment.embed)):
                try:
                    work(pid)
                except Exception:
                    self.states[f"{pid}-{role}"] = "FAILURE"
                    raise
                self.states[f"{pid}-{role}"] = "SUCCESS"
            self.enrichment.monitor_prediction(pid)
            self.states[f"{pid}-monitoring"] = "SUCCESS"

    def status(self, task_id):
        return TaskStatus(task_id=task_id, state=self.states.get(task_id, "PENDING"))


def make_service(score=0.7, model=SBA, explainer=None, embedder=None, finishes=True):
    registry, repository, monitor = FakeRegistry(score, model), FakeRepository(), FakeMonitor()
    enrichment = EnrichmentService(registry, repository,
                                   ExplainerService(explainer or FakeExplainer()),
                                   EmbeddingService(embedder or FakeEmbedder()), monitor)
    return PredictionService(registry, repository, InlineTaskQueue(enrichment, finishes), monitor)


def create(service, features=None, block=True):
    return service.create("m", "1", features or dict.fromkeys(FEATURES, 1.0), block=block)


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
    job = service.create("sba-default", "2", {"sba_share": 0.8, "no_emp": 4.0, "gross_approved": 6e4})
    p = job.prediction
    assert p.model is SBA
    assert (p.score, p.threshold, p.label_str) == (0.7, 0.5, "charged_off")
    assert service.repository.get(p.id) is p
    assert job.complete is True
    assert set(job.tasks) == {"explanation", "embedding", "monitoring"}


def test_features_are_passed_in_model_order():
    service = make_service()
    create(service, {"sba_share": 0.8, "gross_approved": 1.0, "no_emp": 2.0})
    assert list(service.registry.seen[0]) == FEATURES


def test_missing_values_are_allowed():
    p = create(make_service(), {"no_emp": None, "gross_approved": 1.0, "sba_share": 0.5}).prediction
    assert p.features["no_emp"] is None


@pytest.mark.parametrize("features, text", [
    ({"no_emp": 1.0, "gross_approved": 1.0}, r"missing features: \['sba_share'\]"),
    ({**dict.fromkeys(FEATURES, 1.0), "term_months": 84.0}, r"unknown features: \['term_months'\]"),
])
def test_feature_mismatch_is_rejected_and_nothing_is_queued(features, text):
    service = make_service()
    with pytest.raises(InvalidFeatures, match=text):
        create(service, features)
    assert service.repository.rows == {}
    assert service.tasks.pending == [] and service.tasks.states == {}


def test_get_unknown_id_raises():
    with pytest.raises(PredictionNotFound):
        make_service().get("nope")


# ---------- block / async (Celery homework) ----------
def test_saved_before_the_tasks_are_queued():
    service = make_service()
    create(service)
    assert service.repository.writes[:3] == ["save", "shap", "embedding"]


def test_block_false_returns_the_label_at_once():
    service = make_service()
    job = create(service, block=False)
    assert job.complete is False
    assert job.prediction.label_str == "charged_off"            # the label is already there
    assert job.prediction.shap_values == [] and job.prediction.embedding_values is None
    assert service.task_status(job.tasks["explanation"]).state == "PENDING"

    service.tasks.run_pending()                                  # the worker catches up
    stored = service.get(job.prediction.id)
    assert stored.shap_values and stored.embedding_values is not None
    assert service.task_status(job.tasks["explanation"]).state == "SUCCESS"


def test_block_true_that_times_out_returns_without_enrichment():
    job = create(make_service(finishes=False), block=True)
    assert job.complete is False and job.prediction.shap_values == []


# ---------- SHAP (now computed by EnrichmentService in the worker) ----------
def test_create_attaches_shap_for_the_positive_class():
    p = create(make_service()).prediction
    assert len(p.shap_values) == 1
    assert p.shap_values[0].label == "charged_off"
    assert list(p.shap_values[0].shap_values) == FEATURES


def test_regression_shap_has_no_label():
    p = create(make_service(score=2.3, model=HOUSING)).prediction
    assert p.shap_values[0].label is None


def test_shap_failure_is_reported_and_the_prediction_stays_without_shap():
    service = make_service(explainer=FakeExplainer(fail=True))
    with pytest.raises(ExplanationFailed, match="SHAP computation failed"):
        create(service)
    [stored] = service.repository.rows.values()
    assert stored.label_str == "charged_off" and stored.shap_values == []
    assert service.monitor.predictions == []                    # chord: not monitored


def test_explainer_returning_wrong_features_is_rejected():
    service = make_service(explainer=FakeExplainer(drop="sba_share"))
    with pytest.raises(ExplanationFailed, match="expected"):
        create(service)


def test_explaining_without_model_is_rejected():
    with pytest.raises(ExplanationFailed):
        ExplainerService(FakeExplainer()).create_explanation(Prediction())


def test_enrichment_is_idempotent():
    """A retried or re-delivered task finds its part stored and does nothing."""
    explainer = FakeExplainer()
    service = make_service(explainer=explainer)
    pid = create(service).prediction.id
    enrichment = service.tasks.enrichment
    assert enrichment.explain(pid) is False and enrichment.embed(pid) is False
    assert explainer.calls == 1


def test_enrichment_of_unknown_prediction_is_not_found():
    enrichment = make_service().tasks.enrichment
    with pytest.raises(PredictionNotFound):
        enrichment.explain("nope")


# ---------- UMAP embedding ----------
def test_create_attaches_embedding():
    p = create(make_service()).prediction
    assert p.embedding_values is not None
    assert p.embedding_values.embeddings == [0.5, -1.0, 2.0]


def test_two_dimensional_embedding_is_allowed():
    p = create(make_service(embedder=FakeEmbedder([1.0, 2.0]))).prediction
    assert p.embedding_values is not None and p.embedding_values.embeddings == [1.0, 2.0]


def test_embedding_failure_is_reported_and_not_monitored():
    service = make_service(embedder=FakeEmbedder(fail=True))
    with pytest.raises(EmbeddingFailed, match="UMAP computation failed"):
        create(service)
    [stored] = service.repository.rows.values()
    assert stored.embedding_values is None and stored.shap_values       # SHAP still done
    assert service.monitor.predictions == []


@pytest.mark.parametrize("values, text", [
    ([1.0], "expected 2 or 3 values, got 1"),
    ([1.0, 2.0, 3.0, 4.0], "expected 2 or 3 values, got 4"),
    ([1.0, float("nan"), 2.0], "non-finite"),
])
def test_bad_embedding_is_rejected(values, text):
    service = make_service(embedder=FakeEmbedder(values))
    with pytest.raises(EmbeddingFailed, match=text):
        create(service)
    assert next(iter(service.repository.rows.values())).embedding_values is None


def test_embedding_without_model_is_rejected():
    with pytest.raises(EmbeddingFailed):
        EmbeddingService(FakeEmbedder()).create_embedding(Prediction())


def test_stored_embedding_is_not_recomputed():
    service = make_service()
    pid = create(service, block=False).prediction.id
    service.repository.rows[pid].embedding_values = Embedding(embeddings=[9.0, 9.0])
    assert service.tasks.enrichment.embed(pid) is False


# ---------- monitoring (HW8) ----------
def test_complete_prediction_is_sent_to_the_monitor():
    service = make_service()
    p = create(service).prediction
    [sent] = service.monitor.predictions
    assert sent.id == p.id and sent.shap_values and sent.embedding_values   # after both tasks


def test_record_actual_classification():
    service = make_service(score=0.7)
    p = create(service).prediction
    updated = service.record_actual(p.id, "paid_in_full")
    assert (updated.actual_str, updated.actual_numeric) == ("paid_in_full", 0)
    assert updated.label_str == "charged_off"            # the prediction itself is unchanged
    assert service.monitor.actuals == [updated]
    assert service.repository.writes[-1] == "actual"     # only the actual columns


def test_record_actual_regression():
    service = make_service(score=2.3, model=HOUSING)
    p = create(service).prediction
    updated = service.record_actual(p.id, 2.75)
    assert (updated.actual_numeric, updated.actual_str) == (2.75, None)


@pytest.mark.parametrize("model, actual, text", [
    (SBA, "defaulted", "must be one of"),
    (HOUSING, "high", "must be a number"),
])
def test_invalid_actual_is_rejected_and_not_monitored(model, actual, text):
    service = make_service(model=model)
    p = create(service).prediction
    with pytest.raises(InvalidActual, match=text):
        service.record_actual(p.id, actual)
    assert service.monitor.actuals == []
    assert "actual" not in service.repository.writes


def test_actual_for_unknown_prediction_is_not_found():
    with pytest.raises(PredictionNotFound):
        make_service().record_actual("nope", "charged_off")


def test_apply_actual_needs_a_model():
    with pytest.raises(ValueError):
        Prediction().apply_actual("charged_off")
