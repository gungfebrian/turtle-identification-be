import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.meta import MetaTimestampsMixin


class LogPhoto(Base, MetaTimestampsMixin):
    __tablename__ = "log_photo"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    log_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("turtle_log.id", ondelete="CASCADE"),
        nullable=False,
    )
    marking_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("body_marking.id", ondelete="SET NULL"),
        nullable=True,
    )
    storage_key: Mapped[str] = mapped_column(String, nullable=False)
    capture_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    log: Mapped["TurtleLog"] = relationship("TurtleLog", back_populates="photos")
    marking: Mapped["BodyMarking | None"] = relationship("BodyMarking", back_populates="photos")
