"""SQLAlchemy tables. Only the DB gateway knows these exist."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class PredictionRow(Base):
    """One prediction. The model's identity and settings at prediction time are
    stored on the row (no separate models table yet)."""

    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    model_id: Mapped[str] = mapped_column(String(32))
    model_name: Mapped[str] = mapped_column(String(100))
    model_version: Mapped[str] = mapped_column(String(20))
    model_type: Mapped[str | None] = mapped_column(String(40))
    features: Mapped[dict] = mapped_column(JSON)
    score: Mapped[float | None] = mapped_column(Float)
    threshold: Mapped[float | None] = mapped_column(Float)
    label_str: Mapped[str | None] = mapped_column(String(100))
    label_numeric: Mapped[float | None] = mapped_column(Float)
    actual_str: Mapped[str | None] = mapped_column(String(100))
    actual_numeric: Mapped[float | None] = mapped_column(Float)
    updated: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
