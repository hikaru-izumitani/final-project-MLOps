"""SqlPredictionRepository against an in-memory SQLite database."""
import pytest

from final_project_mlops.adapters.db.repository import (
    SqlPredictionRepository,
    make_session_factory,
)
from final_project_mlops.domain.models import Model, Prediction

SBA = Model("sba-default", "2", type="BINARY_CLASSIFICATION", threshold=0.5,
            labels=["paid_in_full", "charged_off"])


def test_save_and_get_round_trip():
    factory = make_session_factory("sqlite://")
    original = Prediction(model=SBA, features={"no_emp": 4.0, "urban_rural": None})
    original.apply_score(0.31)

    SqlPredictionRepository(factory()).save(original)
    loaded = SqlPredictionRepository(factory()).get(original.id)   # new session: read from the DB

    assert loaded is not None
    assert loaded.model is not None
    assert (loaded.model.id, loaded.model.name, loaded.model.version) == (SBA.id, "sba-default", "2")
    for name in ["id", "features", "score", "threshold", "label_str", "label_numeric",
                 "actual_str", "actual_numeric", "created", "updated"]:
        assert getattr(loaded, name) == getattr(original, name), name   # UTC kept


def test_get_unknown_returns_none():
    assert SqlPredictionRepository(make_session_factory("sqlite://")()).get("nope") is None


def test_prediction_without_model_is_not_saved():
    with pytest.raises(ValueError):
        SqlPredictionRepository(make_session_factory("sqlite://")()).save(Prediction())
