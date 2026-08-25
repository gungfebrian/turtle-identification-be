from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.models.body_marking import BodyMarking
from app.models.log_photo import LogPhoto
from app.models.turtle_log import TurtleLog


class LogRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def _active_log_stmt(self):
        return select(TurtleLog).options(
            selectinload(TurtleLog.photos),
            selectinload(TurtleLog.markings),
        )

    def get_by_id(self, log_id: UUID) -> TurtleLog | None:
        stmt = self._active_log_stmt().where(
            TurtleLog.id == log_id,
            TurtleLog.meta_deleted_at.is_(None),
        )
        return self.db.scalar(stmt)

    def get_by_id_include_deleted(self, log_id: UUID) -> TurtleLog | None:
        stmt = self._active_log_stmt().where(TurtleLog.id == log_id)
        return self.db.scalar(stmt)

    def list_for_turtle(
        self,
        turtle_id: UUID,
        *,
        limit: int,
        offset: int,
    ) -> tuple[list[TurtleLog], int]:
        filters = [
            TurtleLog.turtle_id == turtle_id,
            TurtleLog.meta_deleted_at.is_(None),
        ]
        total = self.db.scalar(
            select(func.count()).select_from(TurtleLog).where(*filters)
        ) or 0
        stmt = (
            self._active_log_stmt()
            .where(*filters)
            .order_by(TurtleLog.timestamp.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.db.scalars(stmt).all()), total

    def list_all(
        self,
        *,
        since: datetime | None,
        until: datetime | None,
        identified_only: bool,
        has_coordinates: bool,
        limit: int,
        offset: int,
    ) -> tuple[list[TurtleLog], int]:
        filters = [TurtleLog.meta_deleted_at.is_(None)]
        if identified_only:
            filters.append(TurtleLog.turtle_id.is_not(None))
        if since is not None:
            filters.append(TurtleLog.timestamp >= since)
        if until is not None:
            filters.append(TurtleLog.timestamp <= until)
        if has_coordinates:
            filters.append(TurtleLog.latitude.is_not(None))
            filters.append(TurtleLog.longitude.is_not(None))
        total = self.db.scalar(
            select(func.count()).select_from(TurtleLog).where(*filters)
        ) or 0
        stmt = (
            self._active_log_stmt()
            .where(*filters)
            .order_by(TurtleLog.timestamp.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.db.scalars(stmt).all()), total

    def create(self, log: TurtleLog) -> TurtleLog:
        self.db.add(log)
        self.db.commit()
        self.db.refresh(log)
        return log

    def update(self, log: TurtleLog) -> TurtleLog:
        log.meta_edited_at = datetime.now(UTC)
        self.db.commit()
        self.db.refresh(log)
        return log

    def soft_delete(self, log: TurtleLog) -> None:
        now = datetime.now(UTC)
        log.meta_deleted_at = now
        log.meta_edited_at = now
        self.db.commit()

    def count_for_turtle(self, turtle_id: UUID) -> int:
        return self.db.scalar(
            select(func.count()).select_from(TurtleLog).where(
                TurtleLog.turtle_id == turtle_id,
                TurtleLog.meta_deleted_at.is_(None),
            )
        ) or 0

    def latest_for_turtle(self, turtle_id: UUID) -> TurtleLog | None:
        stmt = (
            select(TurtleLog)
            .where(
                TurtleLog.turtle_id == turtle_id,
                TurtleLog.meta_deleted_at.is_(None),
            )
            .order_by(TurtleLog.timestamp.desc())
            .limit(1)
        )
        return self.db.scalar(stmt)

    def latest_with_measurements(self, turtle_id: UUID) -> TurtleLog | None:
        stmt = (
            select(TurtleLog)
            .where(
                TurtleLog.turtle_id == turtle_id,
                TurtleLog.meta_deleted_at.is_(None),
                or_(
                    TurtleLog.curved_carapace_length.is_not(None),
                    TurtleLog.curved_carapace_width.is_not(None),
                    TurtleLog.weight.is_not(None),
                ),
            )
            .order_by(TurtleLog.timestamp.desc())
            .limit(1)
        )
        return self.db.scalar(stmt)

    def latest_with_condition(self, turtle_id: UUID) -> TurtleLog | None:
        stmt = (
            select(TurtleLog)
            .where(
                TurtleLog.turtle_id == turtle_id,
                TurtleLog.meta_deleted_at.is_(None),
                TurtleLog.body_condition.is_not(None),
            )
            .order_by(TurtleLog.timestamp.desc(), TurtleLog.meta_edited_at.desc())
            .limit(1)
        )
        return self.db.scalar(stmt)

    def latest_for_turtles(self, turtle_ids: list[UUID]) -> dict[UUID, TurtleLog]:
        if not turtle_ids:
            return {}
        stmt = (
            select(TurtleLog)
            .where(
                TurtleLog.turtle_id.in_(turtle_ids),
                TurtleLog.meta_deleted_at.is_(None),
            )
            .order_by(TurtleLog.turtle_id, TurtleLog.timestamp.desc())
        )
        latest: dict[UUID, TurtleLog] = {}
        for log in self.db.scalars(stmt).all():
            if log.turtle_id is not None and log.turtle_id not in latest:
                latest[log.turtle_id] = log
        return latest

    def summaries_for_turtles(
        self, turtle_ids: list[UUID]
    ) -> dict[UUID, tuple[TurtleLog | None, TurtleLog | None, int]]:
        """Load list-screen derived fields with one query instead of 3N queries."""
        if not turtle_ids:
            return {}
        stmt = (
            select(TurtleLog)
            .where(
                TurtleLog.turtle_id.in_(turtle_ids),
                TurtleLog.meta_deleted_at.is_(None),
            )
            .order_by(TurtleLog.turtle_id, TurtleLog.timestamp.desc())
        )
        result = {
            turtle_id: (None, None, 0)
            for turtle_id in turtle_ids
        }
        for log in self.db.scalars(stmt).all():
            if log.turtle_id is None:
                continue
            latest, measured, count = result[log.turtle_id]
            latest = latest or log
            if measured is None and any(
                value is not None
                for value in (
                    log.curved_carapace_length,
                    log.curved_carapace_width,
                    log.weight,
                )
            ):
                measured = log
            result[log.turtle_id] = (latest, measured, count + 1)
        return result

    def get_photo(self, photo_id: UUID) -> LogPhoto | None:
        stmt = select(LogPhoto).where(
            LogPhoto.id == photo_id,
            LogPhoto.meta_deleted_at.is_(None),
        )
        return self.db.scalar(stmt)

    def save_photo(self, photo: LogPhoto) -> LogPhoto:
        self.db.add(photo)
        self.db.commit()
        self.db.refresh(photo)
        return photo

    def update_photo(self, photo: LogPhoto) -> LogPhoto:
        photo.meta_edited_at = datetime.now(UTC)
        self.db.commit()
        self.db.refresh(photo)
        return photo

    def hard_delete_photo_row(self, photo: LogPhoto) -> None:
        self.db.delete(photo)
        self.db.commit()

    def get_marking(self, marking_id: UUID) -> BodyMarking | None:
        stmt = select(BodyMarking).where(
            BodyMarking.id == marking_id,
            BodyMarking.meta_deleted_at.is_(None),
        )
        return self.db.scalar(stmt)

    def create_marking(self, marking: BodyMarking) -> BodyMarking:
        self.db.add(marking)
        self.db.commit()
        self.db.refresh(marking)
        return marking

    def update_marking(self, marking: BodyMarking) -> BodyMarking:
        marking.meta_edited_at = datetime.now(UTC)
        self.db.commit()
        self.db.refresh(marking)
        return marking

    def soft_delete_marking(self, marking: BodyMarking) -> None:
        now = datetime.now(UTC)
        marking.meta_deleted_at = now
        marking.meta_edited_at = now
        self.db.commit()
