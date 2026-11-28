"""UMAP step of a prediction (the course's embedding_service.py, without numpy or MLflow).

Kept separate from PredictionService, like ExplainerService, so a background
worker can later compute the embedding for an already stored prediction.
"""
from __future__ import annotations

import math

from final_project_mlops.domain.errors import EmbeddingFailed
from final_project_mlops.domain.models import Embedding, Prediction
from final_project_mlops.domain.ports import Embedder

# The response names the axes x, y (, z), so the UMAP model must have
# n_components 2 or 3. The course checks for exactly 3; HW7 allows 2 as well.
ALLOWED_DIMENSIONS = (2, 3)


class EmbeddingService:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder

    def create_embedding(self, prediction: Prediction) -> Prediction:
        model = prediction.model
        if model is None:
            raise EmbeddingFailed("UMAP computation failed: prediction has no model")

        values = self.embedder.embed(model, prediction.features)
        if len(values) not in ALLOWED_DIMENSIONS:
            raise EmbeddingFailed(
                f"UMAP computation failed: expected {' or '.join(map(str, ALLOWED_DIMENSIONS))} "
                f"values, got {len(values)}"
            )
        if not all(math.isfinite(value) for value in values):
            raise EmbeddingFailed(f"UMAP computation failed: non-finite coordinates {values}")

        prediction.embedding_values = Embedding(embeddings=[float(value) for value in values])
        return prediction
