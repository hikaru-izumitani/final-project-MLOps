"""SummaryService: grounded context -> LLM -> verification. The LLM is a fake."""
import pytest

from final_project_mlops.domain.errors import (
    ModelNotFound,
    NarratorFailed,
    PredictionNotFound,
    PredictionNotReady,
)
from final_project_mlops.domain.models import (
    Embedding,
    Model,
    Narration,
    Prediction,
    Shap,
)
from final_project_mlops.domain.services import NeighborService, SummaryService
from final_project_mlops.domain.services.summary_service import (
    NO_NEIGHBORS,
    _num,
    build_context,
    complete_differences,
    computed_differences,
    unsupported,
)

pytestmark = pytest.mark.anyio

SBA = Model("sba-default", "2", type="BINARY_CLASSIFICATION", threshold=0.5,
            labels=["paid_in_full", "charged_off"])
STORED = Model("sba-default", "2", type="BINARY_CLASSIFICATION")       # as read back: no labels
HOUSING = Model("california-housing", "1", type="REGRESSION")


@pytest.fixture
def anyio_backend():
    return "asyncio"


def stored(pid, xyz=(0.0, 0.0, 0.0), score=0.382, label="paid_in_full", model=STORED,
           shap=True, features=None):
    return Prediction(
        id=pid, model=model, score=score, threshold=0.5, label_str=label,
        features=features or {"no_emp": 4.0, "sba_share": 0.8, "gross_approved": 60000.0},
        shap_values=[Shap(label="charged_off",
                          shap_values={"no_emp": 0.04, "sba_share": 0.658, "gross_approved": -0.12})]
        if shap else [],
        embedding_values=Embedding(embeddings=list(xyz)) if xyz is not None else None,
    )


class Repo:
    def __init__(self, *rows):
        self.rows = {r.id: r for r in rows}

    def get(self, pid):
        return self.rows.get(pid)

    def with_embeddings(self, name, version, exclude_id):
        return [r for r in self.rows.values() if r.id != exclude_id and r.embedding_values]


class Registry:
    def __init__(self, model=SBA, missing=False):
        self.model, self.missing = model, missing

    def get_model(self, name, version):
        if self.missing:
            raise ModelNotFound(f"model '{name}' version '{version}' is not enabled")
        return self.model


class Narrator:
    """Returns the given narrations in order (the last one repeats)."""

    def __init__(self, *narrations):
        self.narrations = list(narrations) or [Narration(
            summary="The model predicts paid_in_full with a 38.2% probability of charged_off. "
                    "sba_share raises the risk most (+0.658).",
            differences=["Neighbor 1 has a higher probability of charged_off."], model="fake")]
        self.contexts = []

    async def narrate(self, context):
        self.contexts.append(context)
        return self.narrations.pop(0) if len(self.narrations) > 1 else self.narrations[0]


def service(repo, narrator=None, registry=None):
    return SummaryService(registry or Registry(), repo, NeighborService(k=3), narrator or Narrator())


# ---------- happy paths ----------
async def test_explanation_with_neighbors():
    repo = Repo(stored("here"), stored("n1", (1, 0, 0), score=0.55, label="charged_off",
                                      features={"no_emp": 9.0, "sba_share": 0.8, "gross_approved": 60000.0}))
    narrator = Narrator()
    e = await service(repo, narrator).explain("here")
    assert e.prediction.id == "here"
    assert e.prediction.model.labels == ["paid_in_full", "charged_off"]   # from the registry
    assert [n.prediction_id for n in e.nearest] == ["n1"]
    assert e.narration.summary.startswith("The model predicts paid_in_full")
    assert e.narration.differences == ["Neighbor 1 has a higher probability of charged_off."]
    assert "Euclidean distance" in e.comparison and "sba-default version 2" in e.comparison
    assert e.identical.count == 0 and "same inputs" not in e.comparison


async def test_identical_inputs_are_reported_not_compared():
    """Copies of the same loan are not neighbours; their known outcomes are reported
    and handed to the LLM, which may mention them (numbers still verified)."""
    copy = stored("copy", (0, 0, 0))
    copy.actual_str = "charged_off"
    repo = Repo(stored("here"), copy, stored("twin", (0, 0, 0)),
                stored("n1", (1, 0, 0), score=0.55, label="charged_off", features={"no_emp": 9.0, "sba_share": 0.8, "gross_approved": 60000.0}))
    narrator = Narrator(Narration(
        summary="The model predicts paid_in_full (38.2% charged_off). Of 2 stored loans with the "
                "same inputs, 1 was charged_off.",
        differences=["Neighbor 1 has a higher probability of charged_off."]))
    e = await service(repo, narrator).explain("here")
    assert [n.prediction_id for n in e.nearest] == ["n1"]
    assert (e.identical.count, e.identical.known_outcomes) == (2, {"charged_off": 1})
    assert e.comparison.endswith("2 other stored prediction(s) have exactly the same inputs "
                                 "(known outcomes: 1 charged_off).")
    assert narrator.contexts[0]["same_inputs_elsewhere"] == {"count": 2, "known_outcomes": {"charged_off": 1}}
    assert "1 was charged_off" in e.narration.summary                 # verified, not rejected


async def test_no_neighbors_says_so():
    narrator = Narrator(Narration(summary="The model predicts paid_in_full. No similar predictions "
                                          "were available.", differences=["made up"]))
    e = await service(Repo(stored("here")), narrator).explain("here")
    assert e.nearest == [] and e.comparison == NO_NEIGHBORS
    assert e.narration.differences == []                         # nothing to compare: nothing kept
    assert narrator.contexts[0]["neighbors"] == []


# ---------- not found / not ready ----------
async def test_unknown_prediction():
    with pytest.raises(PredictionNotFound):
        await service(Repo()).explain("nope")


@pytest.mark.parametrize("row", [stored("here", shap=False), stored("here", xyz=None)])
async def test_not_ready_until_shap_and_embedding_are_stored(row):
    with pytest.raises(PredictionNotReady, match="still being processed"):
        await service(Repo(row)).explain("here")


async def test_disabled_model_version_is_not_explained():
    with pytest.raises(ModelNotFound):
        await service(Repo(stored("here")), registry=Registry(missing=True)).explain("here")


# ---------- verification of the LLM's text ----------
async def test_invented_summary_is_regenerated_once():
    bad = Narration(summary="Default risk is 71.3% because of term_months.")
    good = Narration(summary="The model predicts paid_in_full (38.2% charged_off).")
    narrator = Narrator(bad, good)
    e = await service(Repo(stored("here")), narrator).explain("here")
    assert e.narration.summary == good.summary and len(narrator.contexts) == 2


async def test_summary_that_stays_invented_is_rejected():
    narrator = Narrator(Narration(summary="Default risk is 71.3% because of term_months."))
    with pytest.raises(NarratorFailed, match="could not be verified.*term_months"):
        await service(Repo(stored("here")), narrator).explain("here")
    assert len(narrator.contexts) == 2


async def test_invented_bullets_are_dropped_and_replaced_by_computed_ones():
    repo = Repo(stored("here"), stored("n1", (1, 0, 0), score=0.55, label="charged_off",
                                      features={"no_emp": 9.0, "sba_share": 0.8, "gross_approved": 60000.0}))
    narrator = Narrator(Narration(summary="The model predicts paid_in_full.",
                                  differences=["Neighbor 4 has 99 employees", "term_months is higher"]))
    e = await service(repo, narrator).explain("here")
    [bullet] = e.narration.differences
    assert bullet.startswith("Neighbor 1 (distance 1): predicted charged_off, difference +16.8 percentage points")
    assert "no_emp 4 vs 9" in bullet
    assert unsupported(bullet, narrator.contexts[0]) == []       # the fallback itself verifies


@pytest.mark.parametrize("text, problems", [
    ("Neighbor 1 is at 38% vs a 50% threshold; sba_share adds 0.66", []),          # rounding is fine
    ("It uses 3 neighbours and 12.0 is not there", ["number 12.0"]),
    ("term_months and 84 months", ["name 'term_months'", "number 84"]),
    ("Neighbor 2 differs", ["Neighbor 2"]),
])
def test_unsupported(text, problems):
    context = build_context(stored("here"), [])
    context["neighbors"] = [{"name": "Neighbor 1"}]
    assert unsupported(text, context) == problems


# ---------- what the LLM is given ----------
def test_context_is_grounded_and_pre_formatted():
    here = stored("here", model=SBA)
    [n] = NeighborService().nearest(here, [stored("n1", (3, 4, 0), score=0.55, label="charged_off", model=SBA,
                                                  features={"no_emp": 9.0, "sba_share": 0.8, "gross_approved": 60000.0})])
    c = build_context(here, [n])
    assert c["prediction"] == {"label": "paid_in_full", "probability_of_charged_off": "38.2%",
                               "decision_threshold": "50.0%"}
    assert c["features"] == {"no_emp": "4", "sba_share": "0.8", "gross_approved": "60000"}
    assert [f["feature"] for f in c["top_factors"]] == ["sba_share", "gross_approved", "no_emp"]  # by |SHAP|
    assert c["top_factors"][0] == {"feature": "sba_share", "value": "0.8", "shap": "+0.658",
                                   "effect": "raises the charged_off probability"}
    assert c["shap_unit"] == "log-odds of charged_off (not a probability)"
    assert c["neighbors"][0]["name"] == "Neighbor 1" and c["neighbors"][0]["distance"] == "5"
    assert c["neighbors"][0]["probability_difference_points"] == "+16.8"
    assert c["neighbors"][0]["actual_outcome"] == "not known yet"
    import json
    assert '"here"' not in json.dumps(c) and '"n1"' not in json.dumps(c)   # ids are not given to the LLM


def test_regression_context():
    here = stored("h", model=HOUSING, score=4.436, label=None)
    [n] = NeighborService().nearest(here, [stored("n", (1, 0, 0), model=HOUSING, score=4.0, label=None,
                                                  features={"no_emp": 9.0, "sba_share": 0.8, "gross_approved": 60000.0})])
    n.label = 4.0
    c = build_context(here, [n])
    assert c["prediction"] == {"predicted_value": "4.44"} and c["shap_unit"] == "units of the predicted value"
    assert c["neighbors"][0]["value_difference"] == "-0.436"
    assert computed_differences(c) == [
        "Neighbor 1 (distance 1): predicted 4, difference -0.436; differs in no_emp 4 vs 9"]


@pytest.mark.parametrize("value, text", [
    (60000, "60000"), (60000.5, "60000.5"), (0.8, "0.8"), (1234.567, "1234.57"),
    (0.000123, "0.000123"), (-122.23, "-122.23"), (None, None),
])
def test_number_formatting(value, text):
    assert _num(value) == text



# ---------- one bullet per neighbour ----------
def _three_neighbor_context():
    here = stored("here", model=SBA)
    others = [stored(f"n{i}", (i, 0, 0), score=0.3 + i / 100, model=SBA,
                     features={"no_emp": float(i), "sba_share": 0.8, "gross_approved": 60000.0})
              for i in (1, 2, 3)]
    return build_context(here, NeighborService().nearest(here, others))


def test_uncovered_neighbor_gets_a_computed_bullet_in_order():
    """Seen live: the LLM wrote bullets for Neighbor 2 and 3 only."""
    c = _three_neighbor_context()
    result = complete_differences(["Neighbor 2 differs in no_emp.", "Neighbor 3 differs in no_emp."], c)
    assert [b.split()[1] for b in result] == ["1", "2", "3"]
    assert result[0] == computed_differences(c)[0]                 # code-written, verified
    assert result[1:] == ["Neighbor 2 differs in no_emp.", "Neighbor 3 differs in no_emp."]


def test_dropped_bullet_is_replaced_for_that_neighbor_only():
    c = _three_neighbor_context()
    result = complete_differences(["Neighbor 1 differs in no_emp.",
                                   "Neighbor 2 is 35000 dollars cheaper.",          # invented number
                                   "Neighbor 3 differs in no_emp."], c)
    assert result == ["Neighbor 1 differs in no_emp.", computed_differences(c)[1], "Neighbor 3 differs in no_emp."]


def test_complete_llm_bullets_are_kept_as_written():
    c = _three_neighbor_context()
    bullets = [f"Neighbor {i} differs in no_emp." for i in (1, 2, 3)]
    assert complete_differences(bullets, c) == bullets


def test_a_bullet_about_several_neighbors_covers_them_all():
    c = _three_neighbor_context()
    result = complete_differences(["Neighbor 1 and Neighbor 3 both differ in no_emp."], c)
    assert result == ["Neighbor 1 and Neighbor 3 both differ in no_emp.", computed_differences(c)[1]]


def test_no_neighbors_means_no_bullets():
    c = build_context(stored("here", model=SBA), [])
    assert complete_differences(["Neighbor 1 something"], c) == []
