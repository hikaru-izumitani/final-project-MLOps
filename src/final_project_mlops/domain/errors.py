"""Domain errors. The API adapter maps each one to an HTTP status in one place."""


class ModelNotFound(Exception):
    """No registered model with this name and version (HTTP 404)."""


class PredictionNotFound(Exception):
    """No stored prediction with this id (HTTP 404)."""


class InvalidFeatures(Exception):
    """Features do not match what the model was trained on (HTTP 422)."""


class InvalidActual(Exception):
    """Ground truth that does not fit the model, e.g. an unknown class name (HTTP 422)."""


class RegistryUnavailable(Exception):
    """The model registry could not be reached (HTTP 503)."""


class ExplanationFailed(Exception):
    """SHAP values could not be computed, e.g. no explainer is configured (HTTP 500)."""


class EmbeddingFailed(Exception):
    """UMAP coordinates could not be computed, e.g. no embedding model is configured (HTTP 500)."""


class TaskQueueUnavailable(Exception):
    """Background tasks could not be queued, e.g. Redis is down (HTTP 503)."""


class TaskFailed(Exception):
    """A background task failed for a reason that is not a domain error (HTTP 500)."""
