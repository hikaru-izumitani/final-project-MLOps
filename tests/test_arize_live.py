"""Live check against a real Arize space (development deployment).

Skipped unless ARIZE_LIVE_API_KEY and ARIZE_LIVE_SPACE_ID are set, so CI and normal
runs never send data:

    ARIZE_LIVE_API_KEY=... ARIZE_LIVE_SPACE_ID=... uv run pytest tests/test_arize_live.py -v

Then look for model "sba-default-live-test" in the Arize space (records can take a
few minutes to appear).
"""
import os

import pytest

from final_project_mlops.adapters.arize_gateway import ArizeGateway
from final_project_mlops.domain.models import Embedding, Model, Prediction, Shap

API_KEY = os.getenv("ARIZE_LIVE_API_KEY")
SPACE_ID = os.getenv("ARIZE_LIVE_SPACE_ID")

pytestmark = pytest.mark.skipif(not (API_KEY and SPACE_ID), reason="no live Arize credentials")


def test_prediction_and_actual_are_accepted_by_arize(tmp_path):
    from arize import ArizeClient

    model = Model("sba-default-live-test", "1", type="BINARY_CLASSIFICATION", threshold=0.5,
                  labels=["paid_in_full", "charged_off"])
    gateway = ArizeGateway(ArizeClient(api_key=API_KEY), SPACE_ID, {}, environment="development",
                           queue_path=tmp_path / "queue.jsonl")
    p = Prediction(model=model, features={"no_emp": 4.0, "sba_share": 0.8})
    p.apply_score(0.62)
    p.shap_values = [Shap(label="charged_off", shap_values={"no_emp": 0.1, "sba_share": -0.2})]
    p.embedding_values = Embedding(embeddings=[1.0, 2.0, 3.0])

    assert gateway.resend_queued() == {"sent": 0, "failed": 0}
    gateway._check("prediction", p.id, gateway._prediction_payload(p),
                   gateway._submit(gateway._prediction_payload(p)))      # wait for Arize's answer
    p.apply_actual("charged_off")
    gateway._check("actual", p.id, gateway._actual_payload(p),
                   gateway._submit(gateway._actual_payload(p)))
    assert gateway.queued() == 0, (tmp_path / "queue.jsonl").read_text()
