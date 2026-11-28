"""Gateway to the database (outbound adapter), in the Repository pattern.

Implements the PredictionRepository port in domain/ports.py with SQLAlchemy.
dataclass <-> SQLAlchemy conversion (the course's to_sql / from_sql) lives here
and nowhere else.
"""
from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from final_project_mlops.adapters.db.orm import (
    Base,
    EmbeddingSQL,
    ModelSQL,
    PredictionSQL,
    ShapSQL,
)
from final_project_mlops.domain.models import Embedding, Model, Prediction, Shap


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
        model_sql = self._model_row(prediction.model)
        self.session.merge(PredictionSQL(                       # dataclass -> row
            id=prediction.id,
            features=prediction.features,
            score=prediction.score,
            threshold=prediction.threshold,
            label_str=prediction.label_str,
            label_numeric=prediction.label_numeric,
            actual_str=prediction.actual_str,
            actual_numeric=prediction.actual_numeric,
            updated=prediction.updated,
            created=prediction.created,
            model_id=model_sql.id,
            shaps=[
                ShapSQL(id=shap.id, label=shap.label, shap_values=shap.shap_values)
                for shap in prediction.shap_values
            ],
            embedding=self._embedding_row(prediction),
        ))
        self.session.commit()

    def get(self, prediction_id: str) -> Prediction | None:
        row = self.session.get(PredictionSQL, prediction_id)
        return None if row is None else _to_domain(row)

    def with_embeddings(self, model_name: str, model_version: str, exclude_id: str) -> list[Prediction]:
        """Candidates for nearest neighbours: same model version, embedding stored.
        Filtered in SQL so other models' predictions are never loaded. (At scale this
        becomes a vector index, e.g. pgvector; for this project a scan is enough.)"""
        rows = self.session.scalars(
            select(PredictionSQL)
            .join(ModelSQL, PredictionSQL.model_id == ModelSQL.id)
            .join(EmbeddingSQL, EmbeddingSQL.prediction_id == PredictionSQL.id)
            .where(ModelSQL.model_name == model_name, ModelSQL.model_version == model_version,
                   PredictionSQL.id != exclude_id)
        ).all()
        return [_to_domain(row) for row in rows]

    def add_shap(self, prediction: Prediction) -> bool:
        """Insert only the SHAP rows (never rewrites the prediction), so a concurrent
        embedding task cannot be overwritten. Skips if SHAP is already stored."""
        exists = self.session.scalar(
            select(ShapSQL.id).where(ShapSQL.prediction_id == prediction.id).limit(1))
        if exists is not None or not prediction.shap_values:
            return False
        self.session.add_all(
            ShapSQL(id=shap.id, prediction_id=prediction.id, label=shap.label, shap_values=shap.shap_values)
            for shap in prediction.shap_values
        )
        self.session.commit()
        return True

    def add_embedding(self, prediction: Prediction) -> bool:
        """Insert only the embedding row. embeddings.prediction_id is unique, so if
        two deliveries of the same task race, the second insert fails and is ignored."""
        row = self._embedding_row(prediction)
        if row is None:
            return False
        row.prediction_id = prediction.id
        self.session.add(row)
        try:
            self.session.commit()
        except IntegrityError:
            self.session.rollback()
            return False
        return True

    def update_actual(self, prediction: Prediction) -> None:
        """Update the ground-truth columns only."""
        row = self.session.get(PredictionSQL, prediction.id)
        if row is None:
            raise ValueError(f"prediction {prediction.id} is not stored")
        row.actual_str = prediction.actual_str
        row.actual_numeric = prediction.actual_numeric
        row.updated = prediction.updated
        self.session.commit()

    @staticmethod
    def _embedding_row(prediction: Prediction) -> EmbeddingSQL | None:
        if prediction.embedding_values is None:
            return None
        return EmbeddingSQL(
            id=prediction.embedding_values.id,
            embedding=prediction.embedding_values.embeddings,
            updated=prediction.updated,
            created=prediction.created,
        )

    def _model_row(self, model: Model) -> ModelSQL:
        """The model's row, inserted on its first prediction and reused afterwards
        (unlike the course code, which added a new models row for every prediction)."""
        existing = self.session.get(ModelSQL, model.id)
        if existing is not None:
            return existing
        row = ModelSQL(
            id=model.id,
            model_type=model.type,
            model_name=model.name,
            model_version=model.version,
            updated=model.updated,
            created=model.created,
        )
        self.session.add(row)
        return row


def _to_domain(row: PredictionSQL) -> Prediction:                     # row -> dataclass
    return Prediction(
        id=row.id,
        model=Model(
            id=row.model.id,
            name=row.model.model_name,
            version=row.model.model_version,
            type=row.model.model_type,
            threshold=row.threshold,
            updated=_as_utc(row.model.updated),
            created=_as_utc(row.model.created),
        ),
        features=row.features,
        score=row.score,
        threshold=row.threshold,
        label_str=row.label_str,
        label_numeric=row.label_numeric,
        actual_str=row.actual_str,
        actual_numeric=row.actual_numeric,
        shap_values=[Shap(id=s.id, label=s.label, shap_values=s.shap_values) for s in row.shaps],
        embedding_values=(
            Embedding(id=row.embedding.id, embeddings=row.embedding.embedding)
            if row.embedding is not None else None
        ),
        updated=_as_utc(row.updated),
        created=_as_utc(row.created),
    )
