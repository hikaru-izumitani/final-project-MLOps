"""SqlPredictionRepository against an in-memory SQLite database."""
import pytest

from final_project_mlops.adapters.db.repository import (
    SqlPredictionRepository,
    make_session_factory,
)
from final_project_mlops.domain.models import Embedding, Model, Prediction, Shap

SBA = Model("sba-default", "2", type="BINARY_CLASSIFICATION", threshold=0.5,
            labels=["paid_in_full", "charged_off"])


def test_save_and_get_round_trip():
    factory = make_session_factory("sqlite://")
    original = Prediction(model=SBA, features={"no_emp": 4.0, "urban_rural": None})
    original.apply_score(0.31)
    original.shap_values = [Shap(label="charged_off", shap_values={"no_emp": -0.2, "urban_rural": 0.05})]
    original.embedding_values = Embedding(embeddings=[1.25, -0.5, 3.0])

    SqlPredictionRepository(factory()).save(original)
    loaded = SqlPredictionRepository(factory()).get(original.id)   # new session: read from the DB

    assert loaded is not None
    assert loaded.model is not None
    assert (loaded.model.id, loaded.model.name, loaded.model.version) == (SBA.id, "sba-default", "2")
    for name in ["id", "features", "score", "threshold", "label_str", "label_numeric",
                 "actual_str", "actual_numeric", "shap_values", "embedding_values", "created", "updated"]:
        assert getattr(loaded, name) == getattr(original, name), name   # UTC kept


def test_get_unknown_returns_none():
    assert SqlPredictionRepository(make_session_factory("sqlite://")()).get("nope") is None


def test_prediction_without_model_is_not_saved():
    with pytest.raises(ValueError):
        SqlPredictionRepository(make_session_factory("sqlite://")()).save(Prediction())


def test_same_model_gets_one_models_row():
    from sqlalchemy import func, select

    from final_project_mlops.adapters.db.orm import ModelSQL

    factory = make_session_factory("sqlite://")
    model = Model("sba-default", "2", type="BINARY_CLASSIFICATION", threshold=0.5,
                  labels=["paid_in_full", "charged_off"], id="sba-default:2")
    for score in (0.1, 0.7, 0.4):
        p = Prediction(model=model, features={"no_emp": 1.0})
        p.apply_score(score)
        SqlPredictionRepository(factory()).save(p)

    with factory() as session:
        assert session.scalar(select(func.count()).select_from(ModelSQL)) == 1
        row = session.get(ModelSQL, "sba-default:2")
        assert row is not None and len(row.predictions) == 3


def test_deleting_a_prediction_deletes_its_shaps():
    from sqlalchemy import func, select

    from final_project_mlops.adapters.db.orm import PredictionSQL, ShapSQL

    factory = make_session_factory("sqlite://")
    p = Prediction(model=SBA, features={"no_emp": 1.0}, shap_values=[Shap(shap_values={"no_emp": 0.1})])
    p.apply_score(0.2)
    SqlPredictionRepository(factory()).save(p)
    with factory() as session:
        session.delete(session.get(PredictionSQL, p.id))
        session.commit()
        assert session.scalar(select(func.count()).select_from(ShapSQL)) == 0   # cascade


def test_prediction_without_embedding_reads_back_as_none():
    factory = make_session_factory("sqlite://")
    p = Prediction(model=SBA, features={"no_emp": 1.0})
    p.apply_score(0.2)
    SqlPredictionRepository(factory()).save(p)
    loaded = SqlPredictionRepository(factory()).get(p.id)
    assert loaded is not None and loaded.embedding_values is None


def test_deleting_a_prediction_deletes_its_embedding():
    from sqlalchemy import func, select

    from final_project_mlops.adapters.db.orm import EmbeddingSQL, PredictionSQL

    factory = make_session_factory("sqlite://")
    p = Prediction(model=SBA, features={"no_emp": 1.0}, embedding_values=Embedding(embeddings=[0.1, 0.2]))
    p.apply_score(0.2)
    SqlPredictionRepository(factory()).save(p)
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(EmbeddingSQL)) == 1
        session.delete(session.get(PredictionSQL, p.id))
        session.commit()
        assert session.scalar(select(func.count()).select_from(EmbeddingSQL)) == 0   # cascade


# ---------- targeted writes for background tasks ----------
def _stored(factory, **kwargs):
    p = Prediction(model=SBA, features={"no_emp": 1.0}, **kwargs)
    p.apply_score(0.2)
    SqlPredictionRepository(factory()).save(p)
    return p


def test_add_shap_and_embedding_to_a_stored_prediction():
    factory = make_session_factory("sqlite://")
    p = _stored(factory)
    p.shap_values = [Shap(label="charged_off", shap_values={"no_emp": 0.3})]
    p.embedding_values = Embedding(embeddings=[1.0, 2.0, 3.0])
    assert SqlPredictionRepository(factory()).add_shap(p) is True
    assert SqlPredictionRepository(factory()).add_embedding(p) is True

    loaded = SqlPredictionRepository(factory()).get(p.id)
    assert loaded.shap_values == p.shap_values
    assert loaded.embedding_values == p.embedding_values


def test_tasks_on_the_same_prediction_do_not_overwrite_each_other():
    """The SHAP task and the embedding task each hold their own, partly empty copy
    of the prediction. Neither write may erase what the other stored."""
    factory = make_session_factory("sqlite://")
    p = _stored(factory)
    shap_copy = SqlPredictionRepository(factory()).get(p.id)
    embed_copy = SqlPredictionRepository(factory()).get(p.id)

    shap_copy.shap_values = [Shap(label="charged_off", shap_values={"no_emp": 0.3})]
    SqlPredictionRepository(factory()).add_shap(shap_copy)
    embed_copy.embedding_values = Embedding(embeddings=[1.0, 2.0])   # embed_copy has no SHAP
    SqlPredictionRepository(factory()).add_embedding(embed_copy)

    loaded = SqlPredictionRepository(factory()).get(p.id)
    assert loaded.shap_values and loaded.embedding_values is not None


def test_second_delivery_of_a_task_is_ignored():
    factory = make_session_factory("sqlite://")
    p = _stored(factory)
    p.shap_values = [Shap(label="charged_off", shap_values={"no_emp": 0.3})]
    p.embedding_values = Embedding(embeddings=[1.0, 2.0])
    repo = SqlPredictionRepository(factory())
    assert repo.add_shap(p) and repo.add_embedding(p)
    again = Prediction(id=p.id, model=SBA, shap_values=[Shap(shap_values={"no_emp": 9.9})],
                       embedding_values=Embedding(embeddings=[9.0, 9.0]))
    assert repo.add_shap(again) is False                       # already stored: skipped
    assert repo.add_embedding(again) is False                  # unique prediction_id: ignored
    loaded = SqlPredictionRepository(factory()).get(p.id)
    assert loaded.shap_values[0].shap_values == {"no_emp": 0.3}
    assert loaded.embedding_values.embeddings == [1.0, 2.0]


def test_nothing_to_add_returns_false():
    factory = make_session_factory("sqlite://")
    p = _stored(factory)
    repo = SqlPredictionRepository(factory())
    assert repo.add_shap(p) is False and repo.add_embedding(p) is False


def test_update_actual_keeps_shap_and_embedding():
    factory = make_session_factory("sqlite://")
    p = _stored(factory, shap_values=[Shap(shap_values={"no_emp": 0.3})],
                embedding_values=Embedding(embeddings=[1.0, 2.0]))
    copy = Prediction(id=p.id, model=SBA)                      # no SHAP, no embedding loaded
    copy.apply_actual("charged_off")
    SqlPredictionRepository(factory()).update_actual(copy)

    loaded = SqlPredictionRepository(factory()).get(p.id)
    assert (loaded.actual_str, loaded.actual_numeric) == ("charged_off", 1)
    assert loaded.shap_values and loaded.embedding_values is not None


def test_update_actual_of_unknown_prediction():
    with pytest.raises(ValueError):
        SqlPredictionRepository(make_session_factory("sqlite://")()).update_actual(Prediction(id="nope"))
