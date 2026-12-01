from datetime import datetime

from sqlalchemy import JSON, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base, new_id, utcnow


class ModelVersion(Base):
    """A trained loss model.  Baseline is created from the seed dataset;
    every later candidate is trained on a newly imported historical dataset."""

    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("source", "dataset_id", "label", name="one_model_per_source_dataset_label"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"), index=True)
    label: Mapped[str] = mapped_column(String(120))
    source: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20), default="candidate", index=True)
    training_batches: Mapped[list] = mapped_column(JSON)
    calibration_batches: Mapped[list] = mapped_column(JSON)
    blind_batches: Mapped[list] = mapped_column(JSON, default=list)
    margin: Mapped[float] = mapped_column(Float)
    metrics: Mapped[dict] = mapped_column(JSON)
    artifact: Mapped[str] = mapped_column(String(200))
    activation_evaluation_id: Mapped[str | None] = mapped_column(String(36))
    activated_at: Mapped[datetime | None]
    retired_at: Mapped[datetime | None]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class ModelPointer(Base):
    """Singleton row that names the model new runs must pin."""

    __tablename__ = "model_pointer"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    active_model_id: Mapped[str | None] = mapped_column(ForeignKey("model_versions.id"))
    blind_batches: Mapped[list | None] = mapped_column(JSON, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow)


class ModelEvaluation(Base):
    """One candidate-versus-incumbent comparison on designated blind batches."""

    __tablename__ = "model_evaluations"
    __table_args__ = (
        UniqueConstraint("candidate_id", "incumbent_id", "signature", name="one_evaluation_per_pair"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    candidate_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"), index=True)
    incumbent_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"))
    blind_batches: Mapped[list] = mapped_column(JSON)
    signature: Mapped[str] = mapped_column(String(64))
    overlap: Mapped[list] = mapped_column(JSON)
    details: Mapped[list] = mapped_column(JSON)
    decision: Mapped[str] = mapped_column(String(20))
    reason: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
