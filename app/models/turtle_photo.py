import uuid
from datetime import datetime

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, String, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.meta import MetaTimestampsMixin
EMBEDDING_DIM = 2152


class TurtlePhoto(Base, MetaTimestampsMixin):
    __tablename__ = "turtle_photo"
    __table_args__ = (UniqueConstraint("turtle_id", "side", name="uq_turtle_photo_turtle_side"),)

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    turtle_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("sea_turtle_profile.id", ondelete="CASCADE"),
        nullable=False,
    )
    side: Mapped[str] = mapped_column(String, nullable=False)
    storage_key: Mapped[str] = mapped_column(String, nullable=False)
    capture_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    embedding: Mapped[np.ndarray | None] = mapped_column(
        Vector(EMBEDDING_DIM),
        nullable=True,
    )

    turtle: Mapped["SeaTurtleProfile"] = relationship("SeaTurtleProfile", back_populates="photos")
