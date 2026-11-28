"""Model settings the API needs besides the MLflow artifact itself.

Like MODELS in the course's config.py, keyed by registered model name. The
values match what training/generate_sba_model.py prints after registration.
A version listed under "versions" overrides the defaults for that version only.
"""
from __future__ import annotations

from typing import Any

MODELS: dict[str, dict[str, Any]] = {
    "sba-default": {
        "model_type": "BINARY_CLASSIFICATION",
        "threshold": 0.5,
        "labels": ["paid_in_full", "charged_off"],
        "versions": {},          # e.g. {"3": {"threshold": 0.3}}
    },
    "california-housing": {
        "model_type": "REGRESSION",   # no threshold or labels: the value is the result
    },
}
