"""NeighborService: nearest stored predictions by UMAP distance, and their differences."""
import math

import pytest

from final_project_mlops.domain.models import Embedding, Model, Prediction, Shap
from final_project_mlops.domain.services.neighbor_service import NeighborService

SBA = Model("sba-default", "2", type="BINARY_CLASSIFICATION", threshold=0.5,
            labels=["paid_in_full", "charged_off"])


def make(pid, xyz, score=0.3, model=SBA, features=None, label="paid_in_full", shap=None, actual=None):
    return Prediction(
        id=pid, model=model, score=score, label_str=label, actual_str=actual,
        features=features or {"a": 1.0, "b": float(sum(map(ord, pid)))},   # distinct per id
        embedding_values=Embedding(embeddings=list(xyz)) if xyz is not None else None,
        shap_values=[Shap(shap_values=shap)] if shap else [],
    )


def test_ranks_by_euclidean_distance_not_cosine():
    """far is on the same ray as here (cosine similarity 1.0) but 9 units away;
    near points elsewhere but is 0.5 away. UMAP keeps neighbours close by distance."""
    here = make("here", [1.0, 0.0, 0.0])
    far = make("far", [10.0, 0.0, 0.0])
    near = make("near", [1.0, 0.5, 0.0])
    [first, second] = NeighborService(k=2).nearest(here, [far, near])
    assert (first.prediction_id, first.rank) == ("near", 1)
    assert first.distance == pytest.approx(0.5)
    assert second.prediction_id == "far" and second.cosine_similarity == pytest.approx(1.0)
    assert first.cosine_similarity < second.cosine_similarity     # cosine would rank them the other way


def test_only_the_same_model_version_is_compared():
    here = make("here", [0, 0, 0])
    other_version = make("v1", [0, 0, 0.1], model=Model("sba-default", "1", type="BINARY_CLASSIFICATION"))
    other_model = make("housing", [0, 0, 0.1], model=Model("california-housing", "2", type="REGRESSION"))
    same = make("same", [5, 5, 5])
    assert [n.prediction_id for n in NeighborService().nearest(here, [other_version, other_model, same])] == ["same"]


def test_skips_itself_missing_and_mismatched_embeddings():
    here = make("here", [0, 0, 0])
    candidates = [make("here", [0, 0, 0]), make("none", None), make("2d", [0, 0]),
                  make("nan", [0, float("nan"), 0]), make("ok", [1, 1, 1])]
    assert [n.prediction_id for n in NeighborService().nearest(here, candidates)] == ["ok"]


def test_without_an_embedding_there_are_no_neighbors():
    assert NeighborService().nearest(make("here", None), [make("ok", [1, 1, 1])]) == []


def test_keeps_the_k_nearest_in_order():
    here = make("here", [0, 0, 0])
    candidates = [make(f"p{d}", [d, 0, 0]) for d in (4, 1, 3, 2, 5)]
    result = NeighborService(k=3).nearest(here, candidates)
    assert [n.prediction_id for n in result] == ["p1", "p2", "p3"]
    assert [n.rank for n in result] == [1, 2, 3]
    assert [n.distance for n in result] == [1.0, 2.0, 3.0]


def test_score_difference_label_and_actual():
    here = make("here", [0, 0, 0], score=0.30)
    other = make("other", [1, 0, 0], score=0.55, label="charged_off", actual="charged_off")
    [n] = NeighborService().nearest(here, [other])
    assert n.score_difference == pytest.approx(0.25)                 # neighbour minus this
    assert (n.label, n.actual, n.score) == ("charged_off", "charged_off", 0.55)


def test_feature_differences_are_ranked_by_shap_and_capped():
    features = {f"f{i}": float(i) for i in range(8)}
    shap = {f"f{i}": 0.1 * i for i in range(8)}                     # f7 most influential
    here = make("here", [0, 0, 0], features=features, shap=shap)
    other = make("other", [1, 0, 0], features={**{k: v + 100 for k, v in features.items()}, "f0": 0.0})
    [n] = NeighborService().nearest(here, [other])
    assert list(n.feature_differences) == ["f7", "f6", "f5", "f4", "f3"]   # top 5 by |SHAP|; f0 equal
    assert n.feature_differences["f7"] == {"this": 7.0, "neighbor": 107.0}


def test_differences_and_zero_vector_has_no_cosine():
    here = make("here", [0, 0, 0], features={"a": 1.0, "b": 2.0})
    [n] = NeighborService().nearest(here, [make("other", [3, 4, 0], features={"a": 1.0, "b": 5.0})])
    assert n.feature_differences == {"b": {"this": 2.0, "neighbor": 5.0}}    # only what differs
    assert n.distance == 5.0 and n.cosine_similarity is None
    assert math.isfinite(n.distance)


# ---------- duplicates ----------
SAME = {"a": 1.0, "b": 2.0}


def test_identical_inputs_are_not_neighbors_but_are_counted_with_outcomes():
    """The case seen live: three stored copies of the example loan filled every slot
    with distance 0 and no differences. Now they are counted, and the slots go to
    loans with different inputs."""
    here = make("here", [0, 0, 0], features=SAME)
    copies = [make("c1", [0, 0, 0], features=SAME, actual="charged_off"),
              make("c2", [0, 0, 0], features=SAME, actual="paid_in_full"),
              make("c3", [0, 0, 0], features=SAME)]
    different = make("d1", [1, 0, 0], features={"a": 1.0, "b": 3.0})
    neighbors, identical = NeighborService().compare(here, [*copies, different])
    assert [n.prediction_id for n in neighbors] == ["d1"]
    assert (identical.count, identical.known_outcomes) == (3, {"charged_off": 1, "paid_in_full": 1})


def test_copies_among_neighbors_take_one_slot():
    here = make("here", [0, 0, 0], features=SAME)
    twin_a = make("twin-a", [2, 0, 0], features={"a": 9.0, "b": 9.0})
    twin_b = make("twin-b", [1, 0, 0], features={"a": 9.0, "b": 9.0})       # closer copy
    other = make("other", [3, 0, 0], features={"a": 5.0, "b": 5.0})
    neighbors, identical = NeighborService(k=3).compare(here, [twin_a, twin_b, other])
    assert [(n.prediction_id, n.copies) for n in neighbors] == [("twin-b", 2), ("other", 1)]
    assert identical.count == 0 and identical.known_outcomes == {}


def test_identical_inputs_of_another_model_version_are_ignored():
    here = make("here", [0, 0, 0], features=SAME)
    v1 = make("v1", [0, 0, 0], features=SAME, model=Model("sba-default", "1", type="BINARY_CLASSIFICATION"))
    assert NeighborService().compare(here, [v1])[1].count == 0
