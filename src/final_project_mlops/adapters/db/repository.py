"""Gateway to the database (outbound adapter), in the Repository pattern.

Implements the PredictionRepository port in domain/ports.py with SQLAlchemy.
dataclass <-> SQLAlchemy conversion lives here and nowhere else.
"""
from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from final_project_mlops.adapters.db.orm import Base, PredictionRow
from final_project_mlops.domain.models import Model, Prediction


def make_session_factory(database_url: str) -> sessionmaker[Session]:
    kwargs: dict = {}
    if database_url.startswith("sqlite"):
        # FastAPI runs sync endpoints in a thread pool; SQLite must allow that.
        kwargs["connect_args"] = {"check_same_thread": False}
        if database_url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool    # one shared in-memory DB (tests)
    engine: Engine = create_engine(database_url, **kwargs)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)


def _as_utc(value: datetime | None) -> datetime | None:
    """SQLite stores datetimes without a timezone; they were written as UTC."""
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


class SqlPredictionRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def save(self, prediction: Prediction) -> None:
        if prediction.model is None:
            raise ValueError("cannot save a prediction without a model")
        model = prediction.model
        self.session.merge(PredictionRow(                       # dataclass -> row
            id=prediction.id,
            model_id=model.id,
            model_name=model.name,
            model_version=model.version,
            model_type=model.type,
            features=prediction.features,
            score=prediction.score,
            threshold=prediction.threshold,
            label_str=prediction.label_str,
            label_numeric=prediction.label_numeric,
            actual_str=prediction.actual_str,
            actual_numeric=prediction.actual_numeric,
            updated=prediction.updated,
            created=prediction.created,
        ))
        self.session.commit()

    def get(self, prediction_id: str) -> Prediction | None:
        row = self.session.get(PredictionRow, prediction_id)
        if row is None:
            return None
        model = Model(                                          # row -> dataclass
            id=row.model_id,
            name=row.model_name,
            version=row.model_version,
            type=row.model_type,
            threshold=row.threshold,
        )
        return Prediction(
            id=row.id,
            model=model,
            features=row.features,
            score=row.score,
            threshold=row.threshold,
            label_str=row.label_str,
            label_numeric=row.label_numeric,
            actual_str=row.actual_str,
            actual_numeric=row.actual_numeric,
            updated=_as_utc(row.updated),
            created=_as_utc(row.created),
        )
