"""Live check against Groq: the real model's answer must pass the same verification
the API applies (no invented numbers, features or neighbours).

Skipped unless GROQ_LIVE_API_KEY is set, so CI and normal runs never call Groq:

    GROQ_LIVE_API_KEY=$GROQ_API_KEY uv run pytest tests/test_groq_live.py -v -s
"""
import os

import pytest

from final_project_mlops.adapters.llm_gateway import build_narrator
from final_project_mlops.domain.models import Embedding, Model, Prediction, Shap
from final_project_mlops.domain.services import NeighborService
from final_project_mlops.domain.services.summary_service import (
    build_context,
    unsupported,
)

API_KEY = os.getenv("GROQ_LIVE_API_KEY")
pytestmark = [pytest.mark.anyio,
              pytest.mark.skipif(not API_KEY, reason="no live Groq key (GROQ_LIVE_API_KEY)")]
SBA = Model("sba-default", "2", type="BINARY_CLASSIFICATION", threshold=0.5,
            labels=["paid_in_full", "charged_off"])
FEATURES = {"no_emp": 4.0, "new_business": 1.0, "create_job": 0.0, "retained_job": 0.0,
            "is_franchise": 0.0, "urban_rural": 1.0, "rev_line_cr": 0.0, "low_doc": 1.0,
            "gross_approved": 60000.0, "sba_share": 0.8, "same_state_bank": 0.0, "naics_sector": 45.0}
SHAP = {"no_emp": 0.042, "new_business": 0.164, "create_job": 0.088, "retained_job": 0.073,
        "is_franchise": -0.017, "urban_rural": 0.658, "rev_line_cr": -0.004, "low_doc": 0.03,
        "gross_approved": 0.043, "sba_share": 0.544, "same_state_bank": 0.102, "naics_sector": 0.315}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def prediction(pid, xyz, score, label, **changes):
    return Prediction(id=pid, model=SBA, score=score, threshold=0.5, label_str=label,
                      features={**FEATURES, **changes},
                      shap_values=[Shap(label="charged_off", shap_values=SHAP)],
                      embedding_values=Embedding(embeddings=list(xyz)))


async def test_groq_answer_passes_verification():
    here = prediction("here", (5.47, -3.74, 5.98), 0.382, "paid_in_full")
    others = [prediction("a", (5.5, -3.7, 6.0), 0.55, "charged_off", sba_share=0.5, urban_rural=2.0),
              prediction("b", (5.2, -3.9, 5.8), 0.21, "paid_in_full", no_emp=25.0, low_doc=0.0)]
    context = build_context(here, NeighborService().nearest(here, others))

    narration = await build_narrator("groq", API_KEY, timeout=30).narrate(context)
    print("\nSUMMARY:", narration.summary, "\nDIFFERENCES:", *narration.differences, sep="\n")

    assert narration.summary.strip()
    assert unsupported(narration.summary, context) == []
    assert len(narration.differences) == 2
