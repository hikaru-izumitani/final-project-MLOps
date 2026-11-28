"""Model settings the API needs besides the MLflow artifact itself.

Like MODELS in the course's config.py, keyed by registered model name. The
values match what the training scripts print after registration.
Only versions listed under "versions" are served and warmed up at startup;
comment one out to take it offline. A version's entry overrides the defaults for
that version only; explainer_path and embedding_path are per version because each
training run registers its own explainer and UMAP model.
arize_environment (development / staging / production) says which deployment a
version's predictions are tagged with in Arize; without it, ARIZE_ENVIRONMENT is used.
"""
from __future__ import annotations

from typing import Any

MODELS: dict[str, dict[str, Any]] = {
    "sba-default": {
        "model_type": "BINARY_CLASSIFICATION",
        "threshold": 0.5,
        "labels": ["paid_in_full", "charged_off"],
        "versions": {
            #"1": {"explainer_path": "sba-default-explainer/1",
            #      "embedding_path": "sba-default-umap/1",
            #      "arize_environment": "staging"},
            "2": {"explainer_path": "sba-default-explainer/2",
                  "embedding_path": "sba-default-umap/2",
                  "arize_environment": "production"},
        },
    },
    "california-housing": {
        "model_type": "REGRESSION",   # no threshold or labels: the value is the result
        "versions": {
            "1": {"explainer_path": "california-housing-explainer/1",
                  "embedding_path": "california-housing-umap/1"},
        },
    },
}
