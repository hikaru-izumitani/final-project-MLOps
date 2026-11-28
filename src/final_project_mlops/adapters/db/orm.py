"""SQLAlchemy tables (the course's prediction_sql.py). Only the DB gateway knows these exist.

Same tables and relationships as the course:
    models 1-* predictions 1-* shaps
                predictions 1-1 embeddings
Differences on purpose:
- JSON columns instead of CLOB: SQLAlchemy converts dict <-> JSON, no json.dumps/loads
- Float instead of Numeric: reads back as float, not Decimal (no conversion in to_dict)
- timezone-aware DateTime: the domain writes UTC
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class ModelSQL(Base):
    """One row per registered model version. id is "<name>:<version>", so the same
    model keeps one row across API restarts."""

    __tablename__ = "models"

    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    model_type: Mapped[str | None] = mapped_column(String(120))
    model_name: Mapped[str] = mapped_column(String(120))
    model_version: Mapped[str] = mapped_column(String(120))
    updated: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    predictions: Mapped[list[PredictionSQL]] = relationship(back_populates="model")


class PredictionSQL(Base):
    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    features: Mapped[dict] = mapped_column(JSON)
    score: Mapped[float | None] = mapped_column(Float)
    threshold: Mapped[float | None] = mapped_column(Float)     # threshold used for this prediction
    label_str: Mapped[str | None] = mapped_column(String(120))
    label_numeric: Mapped[float | None] = mapped_column(Float)
    actual_str: Mapped[str | None] = mapped_column(String(120))
    actual_numeric: Mapped[float | None] = mapped_column(Float)
    updated: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    model_id: Mapped[str] = mapped_column(ForeignKey("models.id"))
    model: Mapped[ModelSQL] = relationship(back_populates="predictions")
    shaps: Mapped[list[ShapSQL]] = relationship(
        back_populates="prediction",
        cascade="all, delete-orphan",
        order_by="ShapSQL.id",
    )
    embedding: Mapped[EmbeddingSQL | None] = relationship(
        back_populates="prediction",
        uselist=False,                  # one embedding per prediction
        cascade="all, delete-orphan",
    )


class ShapSQL(Base):
    """SHAP values of one prediction. One row per explained class."""

    __tablename__ = "shaps"

    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    prediction_id: Mapped[str] = mapped_column(ForeignKey("predictions.id"), index=True)
    label: Mapped[str | None] = mapped_column(String(120))
    shap_values: Mapped[dict] = mapped_column(JSON)

    prediction: Mapped[PredictionSQL] = relationship(back_populates="shaps")


class EmbeddingSQL(Base):
    """UMAP coordinates of one prediction, stored as a JSON list [x, y(, z)]."""

    __tablename__ = "embeddings"

    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    prediction_id: Mapped[str] = mapped_column(ForeignKey("predictions.id"), unique=True)
    embedding: Mapped[list | None] = mapped_column(JSON)
    updated: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    prediction: Mapped[PredictionSQL] = relationship(back_populates="embedding")
