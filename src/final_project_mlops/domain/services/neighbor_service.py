"""Nearest stored predictions and how they differ (pure computation, no LLM).

Distance: Euclidean, in the UMAP space of ONE model version. UMAP keeps points that
are close in feature space close in its output, so distance is the meaningful
similarity. Cosine similarity only compares directions from the origin: two points
far apart on the same ray would count as "identical". It is reported for reference.
Different model versions have different UMAP spaces, so they are never compared
(the course code compared every stored prediction regardless of model).

Duplicates: stored predictions with exactly the same inputs as the explained one are
not neighbours (distance 0, no differences, nothing to learn); they are counted
separately with their known outcomes. Among the others, identical inputs are
collapsed into one neighbour with a copy count, so the k slots show k different loans.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

from final_project_mlops.domain.models import IdenticalInputs, Neighbor, Prediction

MAX_FEATURE_DIFFERENCES = 5


class NeighborService:
    def __init__(self, k: int = 3) -> None:
        self.k = k

    def nearest(self, prediction: Prediction, candidates: list[Prediction]) -> list[Neighbor]:
        return self.compare(prediction, candidates)[0]

    def compare(self, prediction: Prediction,
                candidates: list[Prediction]) -> tuple[list[Neighbor], IdenticalInputs]:
        here = _vector(prediction)
        if here is None:
            return [], IdenticalInputs()
        mine = _inputs(prediction)
        identical: list[Prediction] = []
        groups: dict[Any, list[tuple[float, Prediction, list[float]]]] = {}
        for other in candidates:
            there = _vector(other)
            if other.id == prediction.id or there is None or len(there) != len(here):
                continue
            if not _same_model(prediction, other):
                continue
            if _inputs(other) == mine:
                identical.append(other)
                continue
            groups.setdefault(_inputs(other), []).append((math.dist(here, there), other, there))

        # one neighbour per distinct input: the closest copy (ties: stable by id)
        ranked = []
        for copies in groups.values():
            copies.sort(key=lambda item: (item[0], item[1].id))
            ranked.append((*copies[0], len(copies)))
        ranked.sort(key=lambda item: (item[0], item[1].id))

        importance = _importance(prediction)
        neighbors = [
            Neighbor(
                prediction_id=other.id,
                rank=rank,
                distance=distance,
                cosine_similarity=_cosine(here, there),
                score=other.score,
                label=other.label_str if other.label_str is not None else other.label_numeric,
                actual=other.actual_str if other.actual_str is not None else other.actual_numeric,
                score_difference=(other.score - prediction.score
                                  if other.score is not None and prediction.score is not None else None),
                feature_differences=_feature_differences(prediction, other, importance),
                copies=count,
            )
            for rank, (distance, other, there, count) in enumerate(ranked[: self.k], start=1)
        ]
        outcomes = Counter(
            str(p.actual_str if p.actual_str is not None else p.actual_numeric)
            for p in identical if p.actual_str is not None or p.actual_numeric is not None
        )
        return neighbors, IdenticalInputs(count=len(identical), known_outcomes=dict(sorted(outcomes.items())))


def _inputs(prediction: Prediction) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(prediction.features.items()))


def _vector(prediction: Prediction) -> list[float] | None:
    values = prediction.embedding_values.embeddings if prediction.embedding_values else None
    if not values:
        return None
    try:
        vector = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    return vector if all(math.isfinite(v) for v in vector) else None


def _same_model(a: Prediction, b: Prediction) -> bool:
    return (a.model is not None and b.model is not None
            and (a.model.name, a.model.version) == (b.model.name, b.model.version))


def _cosine(a: list[float], b: list[float]) -> float | None:
    norm = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else None


def _importance(prediction: Prediction) -> dict[str, float]:
    """|SHAP| per feature of the explained prediction: which differences matter most."""
    if not prediction.shap_values:
        return {}
    return {name: abs(value) for name, value in prediction.shap_values[0].shap_values.items()}


def _feature_differences(prediction: Prediction, other: Prediction,
                         importance: dict[str, float]) -> dict[str, dict[str, float | None]]:
    differing = [
        name for name, value in prediction.features.items()
        if other.features.get(name) != value
    ]
    differing.sort(key=lambda name: (-importance.get(name, 0.0), name))
    return {
        name: {"this": prediction.features.get(name), "neighbor": other.features.get(name)}
        for name in differing[:MAX_FEATURE_DIFFERENCES]
    }
