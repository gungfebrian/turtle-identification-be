import uuid
from datetime import datetime

from sqlalchemy import DateTime, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.meta import MetaTimestampsMixin


class SeaTurtleProfile(Base, MetaTimestampsMixin):
    __tablename__ = "sea_turtle_profile"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    species: Mapped[str] = mapped_column(String, nullable=False)
    sex: Mapped[str] = mapped_column(String, nullable=False, default="unknown")
    first_seen_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    profile_code: Mapped[str] = mapped_column(String(6), nullable=False, unique=True)
    current_health_status: Mapped[str] = mapped_column(
        String,
        nullable=False,
        default="unknown",
    )

    photos: Mapped[list["TurtlePhoto"]] = relationship(
        "TurtlePhoto",
        back_populates="turtle",
        cascade="all, delete-orphan",
    )
    logs: Mapped[list["TurtleLog"]] = relationship(
        "TurtleLog",
        back_populates="turtle",
    )
