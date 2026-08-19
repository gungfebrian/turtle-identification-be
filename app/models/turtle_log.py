import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.meta import MetaTimestampsMixin


class TurtleLog(Base, MetaTimestampsMixin):
    __tablename__ = "turtle_log"
    __table_args__ = (
        CheckConstraint(
            "("
            "status_kind = 'sighting' AND total_eggs IS NULL AND is_injured IS NULL "
            "AND suspected_cause IS NULL"
            ") OR ("
            "status_kind = 'nesting' AND is_injured IS NULL AND suspected_cause IS NULL"
            ") OR ("
            "status_kind = 'stranded' AND total_eggs IS NULL AND suspected_cause IS NULL"
            ") OR ("
            "status_kind = 'deceased' AND total_eggs IS NULL AND is_injured IS NULL"
            ") OR ("
            "status_kind IN ('false_crawl', 'other')"
            ")",
            name="status_payload_valid",
        ),
        Index("ix_turtle_log_turtle_timestamp", "turtle_id", "timestamp"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    turtle_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("sea_turtle_profile.id", ondelete="SET NULL"),
        nullable=True,
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    place_name: Mapped[str] = mapped_column(String, nullable=False)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    status_kind: Mapped[str] = mapped_column(String, nullable=False)
    total_eggs: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_injured: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    suspected_cause: Mapped[str | None] = mapped_column(Text, nullable=True)
    status_other: Mapped[str | None] = mapped_column(Text, nullable=True)
    body_condition: Mapped[str | None] = mapped_column(String, nullable=True)
    body_condition_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    behavior: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    curved_carapace_length: Mapped[float | None] = mapped_column(Float, nullable=True)
    curved_carapace_width: Mapped[float | None] = mapped_column(Float, nullable=True)
    weight: Mapped[float | None] = mapped_column(Float, nullable=True)
    identification_method: Mapped[str | None] = mapped_column(String, nullable=True)
    match_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    turtle: Mapped["SeaTurtleProfile | None"] = relationship(
        "SeaTurtleProfile",
        back_populates="logs",
    )
    photos: Mapped[list["LogPhoto"]] = relationship(
        "LogPhoto",
        back_populates="log",
        cascade="all, delete-orphan",
    )
    markings: Mapped[list["BodyMarking"]] = relationship(
        "BodyMarking",
        back_populates="log",
        cascade="all, delete-orphan",
    )
