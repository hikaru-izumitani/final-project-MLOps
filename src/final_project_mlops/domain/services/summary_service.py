"""LLM explanation of a stored prediction: "code computes, the LLM explains".

    explain(id): load -> nearest neighbours (NeighborService, computed) -> grounded
                 context (every number pre-formatted by code) -> Narrator (LLM)
                 -> verify the text against the context -> Explanation

Risk controls that live here, not in the prompt alone:
- The context holds only model output, feature values and SHAP values. Users cannot
  put free text into it (features are numbers), so there is no prompt-injection path.
- Every number, feature name and "Neighbor N" in the LLM's text must appear in the
  context. A summary that fails is regenerated once, then rejected (502). Difference
  bullets that fail are replaced by bullets written by code, so they are never invented.
- The class label comes from the model; the LLM is told it must not approve or deny.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any

from final_project_mlops.domain.errors import (
    NarratorFailed,
    PredictionNotFound,
    PredictionNotReady,
)
from final_project_mlops.domain.models import (
    REGRESSION,
    Explanation,
    IdenticalInputs,
    Narration,
    Neighbor,
    Prediction,
)
from final_project_mlops.domain.ports import (
    ModelRegistry,
    Narrator,
    PredictionRepository,
)
from final_project_mlops.domain.services.neighbor_service import NeighborService

logger = logging.getLogger(__name__)

NO_NEIGHBORS = "No relevant predictions were found for comparison."
TOP_FACTORS = 5
ATTEMPTS = 2
_SNAKE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_NEIGHBOR = re.compile(r"\bNeighbor (\d+)\b", re.IGNORECASE)


class SummaryService:
    def __init__(self, registry: ModelRegistry, repository: PredictionRepository,
                 neighbors: NeighborService, narrator: Narrator) -> None:
        self.registry = registry
        self.repository = repository
        self.neighbors = neighbors
        self.narrator = narrator

    async def explain(self, prediction_id: str) -> Explanation:
        # The repository is synchronous (SQLAlchemy); run it off the event loop so
        # other requests keep being served while the database is read.
        prediction = await asyncio.to_thread(self.repository.get, prediction_id)
        if prediction is None or prediction.model is None:
            raise PredictionNotFound(f"prediction {prediction_id} not found")
        # class names (which class the probability is for) come from the registry,
        # as at prediction time; the stored row has name, version and type only
        prediction.model = await asyncio.to_thread(
            self.registry.get_model, prediction.model.name, prediction.model.version)
        if not prediction.shap_values or prediction.embedding_values is None:
            raise PredictionNotReady(
                f"prediction {prediction_id} is still being processed (SHAP values or the "
                "embedding are not stored yet); check its tasks and try again shortly"
            )
        candidates = await asyncio.to_thread(
            self.repository.with_embeddings, prediction.model.name, prediction.model.version, prediction.id)
        nearest, identical = self.neighbors.compare(prediction, candidates)
        context = build_context(prediction, nearest, identical)

        started = time.perf_counter()
        narration = await self._narrate_verified(context, nearest)
        logger.info("explanation id=%s model=%s neighbors=%d llm=%s seconds=%.2f",
                    prediction.id, prediction.model.name, len(nearest), narration.model,
                    time.perf_counter() - started)
        return Explanation(prediction=prediction, narration=narration, nearest=nearest,
                           identical=identical, comparison=comparison_text(prediction, nearest, identical))

    async def _narrate_verified(self, context: dict[str, Any], nearest: list[Neighbor]) -> Narration:
        problems: list[str] = []
        for attempt in range(1, ATTEMPTS + 1):
            narration = await self.narrator.narrate(context)
            problems = unsupported(narration.summary, context)
            if not problems:
                break
            logger.warning("LLM summary attempt %d failed verification: %s", attempt, problems)
        else:
            raise NarratorFailed(
                "The explanation could not be verified against the prediction data "
                f"(unsupported: {', '.join(problems[:5])}). Please try again."
            )

        return Narration(summary=narration.summary.strip(),
                         differences=complete_differences(narration.differences, context),
                         model=narration.model)


def comparison_text(prediction: Prediction, nearest: list[Neighbor], identical: IdenticalInputs) -> str:
    assert prediction.model is not None
    text = (f"Compared with the {len(nearest)} nearest stored prediction(s) of "
            f"{prediction.model.name} version {prediction.model.version} with different inputs "
            "(Euclidean distance in the model's UMAP space)." if nearest else NO_NEIGHBORS)
    if identical.count:
        known = ", ".join(f"{n} {outcome}" for outcome, n in identical.known_outcomes.items())
        text += (f" {identical.count} other stored prediction(s) have exactly the same inputs"
                 + (f" (known outcomes: {known})." if known else " (no outcomes known yet)."))
    return text


# ---- grounded context -------------------------------------------------------------
def build_context(prediction: Prediction, nearest: list[Neighbor],
                  identical: IdenticalInputs | None = None) -> dict[str, Any]:
    """Everything the LLM may use, with numbers already formatted. It is told to copy
    numbers exactly as written here, which is what unsupported() checks."""
    model = prediction.model
    assert model is not None
    classification = model.type != REGRESSION
    shap = prediction.shap_values[0].shap_values if prediction.shap_values else {}
    top = sorted(shap.items(), key=lambda item: -abs(item[1]))[:TOP_FACTORS]
    positive = (model.labels or ["", "positive class"])[-1]
    return {
        "model": {"name": model.name, "version": model.version,
                  "type": "binary classification" if classification else "regression"},
        "prediction": (
            {"label": prediction.label_str,
             "probability_of_" + positive: _pct(prediction.score),
             "decision_threshold": _pct(prediction.threshold)}
            if classification else
            {"predicted_value": _num(prediction.score)}
        ),
        "features": {name: _num(value) for name, value in prediction.features.items()},
        "top_factors": [
            {"feature": name, "value": _num(prediction.features.get(name)), "shap": _signed(value),
             "effect": (f"raises the {positive} probability" if classification else "raises the prediction")
             if value > 0 else
             (f"lowers the {positive} probability" if classification else "lowers the prediction")}
            for name, value in top
        ],
        "shap_unit": (f"log-odds of {positive} (not a probability)" if classification
                      else "units of the predicted value"),
        "neighbors": [
            {"name": f"Neighbor {n.rank}",
             "distance": _num(n.distance),
             "label": n.label if isinstance(n.label, str) else _num(n.label),
             ("probability_of_" + positive if classification else "predicted_value"):
                 _pct(n.score) if classification else _num(n.score),
             ("probability_difference_points" if classification else "value_difference"):
                 _signed_pct_points(n.score_difference) if classification else _signed(n.score_difference),
             "actual_outcome": n.actual if n.actual is not None else "not known yet",
             "stored_copies": n.copies,
             "feature_differences": [
                 {"feature": f, "this": _num(v["this"]), "neighbor": _num(v["neighbor"])}
                 for f, v in n.feature_differences.items()
             ]}
            for n in nearest
        ],
        "same_inputs_elsewhere": {
            "count": (identical or IdenticalInputs()).count,
            "known_outcomes": (identical or IdenticalInputs()).known_outcomes,
        },
    }


def complete_differences(bullets: list[str], context: dict[str, Any]) -> list[str]:
    """One verified bullet per neighbour, in neighbour order.

    The LLM's bullets are kept only if they verify. Any neighbour that no kept bullet
    mentions ("Neighbor N") gets the code-written bullet instead, so a neighbour is
    never silently left out (seen live: the LLM covered Neighbor 2 and 3, not 1).
    """
    count = len(context["neighbors"])
    if count == 0:
        return []
    kept = [b for b in bullets if b.strip() and not unsupported(b, context)]
    if len(kept) < len(bullets):
        logger.warning("dropped %d unverifiable difference bullet(s)", len(bullets) - len(kept))
    covered = {int(n) for b in kept for n in _NEIGHBOR.findall(b)}
    computed = computed_differences(context)
    missing = [computed[i] for i in range(count) if i + 1 not in covered]
    if missing:
        logger.info("added %d code-written difference bullet(s) for uncovered neighbours", len(missing))
    return sorted(kept + missing, key=_first_neighbor)       # stable: keeps the LLM's order


def _first_neighbor(bullet: str) -> int:
    found = _NEIGHBOR.search(bullet)
    return int(found.group(1)) if found else 10**6           # bullets without a neighbour last


def computed_differences(context: dict[str, Any]) -> list[str]:
    """Plain bullets written by code from the context: the fallback when the LLM's
    bullets cannot be verified."""
    bullets = []
    for n in context["neighbors"]:
        diff_key = next(k for k in n if k in ("probability_difference_points", "value_difference"))
        unit = " percentage points" if diff_key == "probability_difference_points" else ""
        changed = ", ".join(f"{d['feature']} {d['this']} vs {d['neighbor']}" for d in n["feature_differences"])
        bullets.append(f"{n['name']} (distance {n['distance']}): predicted {n['label']}, "
                       f"difference {n[diff_key]}{unit}" + (f"; differs in {changed}" if changed else ""))
    return bullets


# ---- verification -------------------------------------------------------------------
def unsupported(text: str, context: dict[str, Any]) -> list[str]:
    """Names, numbers and neighbour references in text that the context does not contain.

    A number is supported if some number in the context rounds to it at the precision
    it is written with ("50%" matches "50.0%", "0.66" matches "+0.658"): rounding is
    fine, inventing is not. Small counts (0-10, e.g. "3 neighbours") are allowed."""
    source = json.dumps(context)
    allowed_names = set(_SNAKE.findall(source))
    source_numbers = [float(n) for n in _NUMBER.findall(source)]
    problems = [f"name {name!r}" for name in sorted(set(_SNAKE.findall(text)) - allowed_names)]
    for token in sorted(set(_NUMBER.findall(text))):
        value = float(token)
        decimals = len(token.split(".")[1]) if "." in token else 0
        if value.is_integer() and value <= 10:
            continue
        if not any(round(n, decimals) == value for n in source_numbers):
            problems.append(f"number {token}")
    problems += [f"Neighbor {n}" for n in sorted({int(n) for n in _NEIGHBOR.findall(text)})
                 if n < 1 or n > len(context["neighbors"])]
    return problems


# ---- formatting (the only place numbers are turned into text) -------------------------
def _num(value: Any) -> str | None:
    """60000 -> "60000", 0.8 -> "0.8", 1234.567 -> "1234.57", 0.000123 -> "0.000123"."""
    if value is None:
        return None
    value = float(value)
    if value.is_integer():
        return str(int(value))
    if abs(value) >= 1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.3g}"


def _pct(value: float | None) -> str | None:
    return None if value is None else f"{value * 100:.1f}%"


def _signed(value: float | None) -> str | None:
    return None if value is None else f"{value:+.3f}"


def _signed_pct_points(value: float | None) -> str | None:
    return None if value is None else f"{value * 100:+.1f}"
