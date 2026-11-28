"""Gateway to Arize (outbound adapter): model monitoring.

Implements the PredictionMonitor port in domain/ports.py with the Arize Python SDK
(arize>=8, ArizeClient.ml.log_stream). The only module in the API that imports arize.

Differences from the course's arize_gateway.py, on purpose:
- log_stream returns a Future; the request does not wait for it. The result is
  checked in a callback, so a slow or unreachable Arize does not slow predictions.
- a failed record is saved WITH its full payload (not just id and reason), so
  resend_queued() can submit it later and nothing is lost.
- the deployment environment (development / staging / production) can be set per
  model version in config.MODELS ("arize_environment").
"""
from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from arize.ml.types import Embedding, Environments, ModelTypes

from final_project_mlops.domain.models import REGRESSION, Prediction

logger = logging.getLogger(__name__)

# Our model types (config.MODELS) -> Arize model types
MODEL_TYPES = {
    "BINARY_CLASSIFICATION": ModelTypes.BINARY_CLASSIFICATION,
    "REGRESSION": ModelTypes.REGRESSION,
}
DEPLOYMENTS = ("development", "staging", "production")


class ArizeGateway:
    """PredictionMonitor port -> Arize.

    Arize itself only knows the environments TRAINING / VALIDATION / PRODUCTION.
    Every live inference is PRODUCTION data; which deployment it came from
    (development, staging, production) is sent as the "deployment" tag, so each
    can be filtered and monitored separately in Arize.
    """

    def __init__(
        self,
        client: Any,
        space_id: str,
        models_config: dict[str, dict[str, Any]],
        environment: str = "development",
        queue_path: str | Path = "arize_queue.jsonl",
        timeout: float = 10.0,
    ) -> None:
        if environment not in DEPLOYMENTS:
            raise ValueError(f"ARIZE_ENVIRONMENT must be one of {DEPLOYMENTS}, got {environment!r}")
        self.client = client
        self.space_id = space_id
        self.models_config = models_config
        self.environment = environment
        self.queue_path = Path(queue_path)
        self.timeout = timeout
        self._lock = threading.Lock()          # callbacks run on SDK worker threads

    # ---- PredictionMonitor port ------------------------------------------
    def log_prediction(self, prediction: Prediction) -> None:
        self._log("prediction", prediction, self._prediction_payload)

    def log_actual(self, prediction: Prediction) -> None:
        self._log("actual", prediction, self._actual_payload)

    # ---- fallback ----------------------------------------------------------
    def resend_queued(self) -> dict[str, int]:
        """Submit every saved record again, waiting for each result. Records that
        fail again stay in the queue with the new reason."""
        with self._lock:
            records = self._read_queue()
            kept: list[dict[str, Any]] = []
            for record in records:
                if record.get("payload") is None:      # could not even be built: keep for a human
                    kept.append(record)
                    continue
                try:
                    response = self._submit(record["payload"]).result(timeout=self.timeout)
                    reason = _failure(response)
                except Exception as error:  # noqa: BLE001 - kept in the queue, logged below
                    reason = f"{type(error).__name__}: {error}"
                if reason:
                    kept.append({**record, "reason": reason, "failed_at": _now()})
                    logger.error("Arize resend of %s %s failed: %s", for_log(record.get("kind")),
                                 for_log(record.get("prediction_id")), for_log(reason))
            self._write_queue(kept)
        sent = len(records) - len(kept)
        logger.info("Arize resend: %d sent, %d still queued", sent, len(kept))
        return {"sent": sent, "failed": len(kept)}

    def queued(self) -> int:
        with self._lock:
            return len(self._read_queue())

    # ----------------------------------------------------------------------
    def _log(self, kind: str, prediction: Prediction,
             build: Callable[[Prediction], dict[str, Any]]) -> None:
        """Send without waiting. Never raises: any failure is saved for later."""
        payload: dict[str, Any] | None = None
        try:
            payload = build(prediction)
            future = self._submit(payload)
        except Exception as error:
            logger.exception("Could not send %s %s to Arize", kind, prediction.id)
            self._save_for_later(kind, prediction.id, payload, f"{type(error).__name__}: {error}")
            return
        future.add_done_callback(lambda done: self._check(kind, prediction.id, payload, done))

    def _check(self, kind: str, prediction_id: str, payload: dict[str, Any], future: Future) -> None:
        try:
            reason = _failure(future.result())
        except Exception as error:  # noqa: BLE001 - network failure: saved and logged below
            reason = f"{type(error).__name__}: {error}"
        if reason:
            self._save_for_later(kind, prediction_id, payload, reason)
        else:
            logger.info("Sent %s %s to Arize", kind, prediction_id)

    def _submit(self, payload: dict[str, Any]) -> Future:
        """JSON payload (as saved in the queue) -> SDK call."""
        kwargs = dict(payload)
        kwargs["model_type"] = ModelTypes[kwargs["model_type"]]
        kwargs["environment"] = Environments[kwargs["environment"]]
        if isinstance(kwargs.get("prediction_label"), list):          # JSON has no tuples
            kwargs["prediction_label"] = tuple(kwargs["prediction_label"])
        if kwargs.get("embedding_features"):
            kwargs["embedding_features"] = {
                name: Embedding(vector=vector) for name, vector in kwargs["embedding_features"].items()
            }
        return self.client.ml.log_stream(space_id=self.space_id, timeout=self.timeout, **kwargs)

    def _save_for_later(self, kind: str, prediction_id: str,
                        payload: dict[str, Any] | None, reason: str) -> None:
        record = {"kind": kind, "prediction_id": prediction_id, "payload": payload,
                  "reason": reason, "failed_at": _now()}
        with self._lock:
            self.queue_path.parent.mkdir(parents=True, exist_ok=True)
            with self.queue_path.open("a", encoding="utf-8") as queue:
                queue.write(json.dumps(record) + "\n")
        logger.error("Saved %s %s for later Arize submission (%s): %s",
                     kind, for_log(prediction_id), self.queue_path, for_log(reason))

    def _read_queue(self) -> list[dict[str, Any]]:
        if not self.queue_path.exists():
            return []
        lines = self.queue_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def _write_queue(self, records: list[dict[str, Any]]) -> None:
        self.queue_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    # ---- payloads (plain JSON, so they can be queued) -----------------------
    def _common(self, prediction: Prediction) -> dict[str, Any]:
        model = prediction.model
        if model is None or model.type not in MODEL_TYPES:
            raise ValueError(f"cannot monitor prediction {prediction.id}: model type "
                             f"{model.type if model else None!r} is not supported")
        return {
            "prediction_id": prediction.id,
            "model_name": model.name,
            "model_version": model.version,
            "model_type": MODEL_TYPES[model.type].name,
            "environment": Environments.PRODUCTION.name,
        }

    def _prediction_payload(self, prediction: Prediction) -> dict[str, Any]:
        payload = self._common(prediction)
        assert prediction.model is not None                  # checked in _common
        if prediction.model.type == REGRESSION:
            label: Any = float(prediction.label_numeric) if prediction.label_numeric is not None else None
        else:
            label = [prediction.label_str, float(prediction.score or 0.0)]   # (class, P(class 1))
        payload.update(
            prediction_timestamp=int((prediction.created or datetime.now(UTC)).timestamp()),
            prediction_label=label,
            # unknown values (None) are left out: Arize treats a missing feature as missing
            features={name: value for name, value in prediction.features.items() if value is not None},
            shap_values=dict(prediction.shap_values[0].shap_values) if prediction.shap_values else None,
            embedding_features=(
                {"umap": list(prediction.embedding_values.embeddings)}
                if prediction.embedding_values and prediction.embedding_values.embeddings else None
            ),
            tags={"deployment": self._deployment(prediction)},
        )
        return payload

    def _actual_payload(self, prediction: Prediction) -> dict[str, Any]:
        payload = self._common(prediction)
        assert prediction.model is not None
        if prediction.model.type == REGRESSION:
            if prediction.actual_numeric is None:
                raise ValueError(f"prediction {prediction.id} has no actual value")
            payload["actual_label"] = float(prediction.actual_numeric)
        else:
            if prediction.actual_str is None:
                raise ValueError(f"prediction {prediction.id} has no actual class")
            payload["actual_label"] = prediction.actual_str
        return payload

    def _deployment(self, prediction: Prediction) -> str:
        """config.MODELS[name]["versions"][version]["arize_environment"], else the
        model's default, else ARIZE_ENVIRONMENT."""
        assert prediction.model is not None
        settings = self.models_config.get(prediction.model.name, {})
        version = (settings.get("versions") or {}).get(prediction.model.version) or {}
        return str(version.get("arize_environment") or settings.get("arize_environment") or self.environment)


class NoMonitoring:
    """PredictionMonitor that does nothing: used when Arize is disabled or not configured."""

    def log_prediction(self, prediction: Prediction) -> None:
        logger.debug("Arize monitoring off: prediction %s not sent", prediction.id)

    def log_actual(self, prediction: Prediction) -> None:
        logger.debug("Arize monitoring off: actual for %s not sent", prediction.id)


def for_log(value: object) -> str:
    """Escape line breaks in text from outside (the queue file, Arize's response) so it
    cannot forge extra log lines (log injection)."""
    return str(value).replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n")


def _failure(response: Any) -> str | None:
    """None if Arize accepted the record, else why not."""
    status = getattr(response, "status_code", None)
    if status == 200:
        return None
    return f"HTTP {status}: {getattr(response, 'text', '')}"[:500]


def _now() -> str:
    return datetime.now(UTC).isoformat()
