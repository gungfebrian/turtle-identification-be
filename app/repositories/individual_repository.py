from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.models.sea_turtle_profile import SeaTurtleProfile
from app.models.turtle_log import TurtleLog
from app.models.turtle_photo import TurtlePhoto
from app.schemas.enums import HealthStatus, TurtleSpecies


class IndividualRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_id(self, individual_id: UUID) -> SeaTurtleProfile | None:
        stmt = (
            select(SeaTurtleProfile)
            .options(selectinload(SeaTurtleProfile.photos))
            .where(
                SeaTurtleProfile.id == individual_id,
                SeaTurtleProfile.meta_deleted_at.is_(None),
            )
        )
        return self.db.scalar(stmt)

    def get_by_id_include_deleted(self, individual_id: UUID) -> SeaTurtleProfile | None:
        stmt = (
            select(SeaTurtleProfile)
            .options(selectinload(SeaTurtleProfile.photos))
            .where(SeaTurtleProfile.id == individual_id)
        )
        return self.db.scalar(stmt)

    def get_by_profile_code(self, profile_code: str) -> SeaTurtleProfile | None:
        stmt = (
            select(SeaTurtleProfile)
            .options(selectinload(SeaTurtleProfile.photos))
            .where(
                SeaTurtleProfile.profile_code == profile_code,
                SeaTurtleProfile.meta_deleted_at.is_(None),
            )
        )
        return self.db.scalar(stmt)

    def list_by_ids(self, individual_ids: list[UUID]) -> list[SeaTurtleProfile]:
        if not individual_ids:
            return []
        stmt = (
            select(SeaTurtleProfile)
            .options(selectinload(SeaTurtleProfile.photos))
            .where(
                SeaTurtleProfile.id.in_(individual_ids),
                SeaTurtleProfile.meta_deleted_at.is_(None),
            )
        )
        return list(self.db.scalars(stmt).all())

    def list_individuals(
        self,
        *,
        q: str | None,
        species: list[TurtleSpecies] | None,
        condition: HealthStatus | None,
        sort: str,
        limit: int,
        offset: int,
    ) -> tuple[list[SeaTurtleProfile], int]:
        filters = [SeaTurtleProfile.meta_deleted_at.is_(None)]
        if q:
            term = f"%{q}%"
            filters.append(or_(
                SeaTurtleProfile.name.ilike(term),
                SeaTurtleProfile.profile_code.ilike(term),
            ))
        if species:
            filters.append(SeaTurtleProfile.species.in_([item.value for item in species]))
        if condition is not None:
            filters.append(SeaTurtleProfile.current_health_status == condition.value)

        count_stmt = select(func.count()).select_from(SeaTurtleProfile).where(*filters)
        total = self.db.scalar(count_stmt) or 0

        order = SeaTurtleProfile.name.asc()
        if sort == "last_seen_desc":
            latest_seen = (
                select(func.max(TurtleLog.timestamp))
                .where(
                    TurtleLog.turtle_id == SeaTurtleProfile.id,
                    TurtleLog.meta_deleted_at.is_(None),
                )
                .correlate(SeaTurtleProfile)
                .scalar_subquery()
            )
            order = latest_seen.desc().nullslast()
        stmt = (
            select(SeaTurtleProfile)
            .options(selectinload(SeaTurtleProfile.photos))
            .where(*filters)
            .order_by(order, SeaTurtleProfile.id.asc())
            .limit(limit)
            .offset(offset)
        )
        items = list(self.db.scalars(stmt).all())
        return items, total

    def create(self, profile: SeaTurtleProfile) -> SeaTurtleProfile:
        self.db.add(profile)
        self.db.commit()
        self.db.refresh(profile)
        return profile

    def update(self, profile: SeaTurtleProfile) -> SeaTurtleProfile:
        profile.meta_edited_at = datetime.now(UTC)
        self.db.commit()
        self.db.refresh(profile)
        return profile

    def soft_delete(self, profile: SeaTurtleProfile) -> None:
        profile.meta_deleted_at = datetime.now(UTC)
        profile.meta_edited_at = datetime.now(UTC)
        self.db.commit()

    def get_photo(self, turtle_id: UUID, side: str) -> TurtlePhoto | None:
        stmt = select(TurtlePhoto).where(
            TurtlePhoto.turtle_id == turtle_id,
            TurtlePhoto.side == side,
            TurtlePhoto.meta_deleted_at.is_(None),
        )
        return self.db.scalar(stmt)

    def save_photo(
        self,
        *,
        turtle_id: UUID,
        side: str,
        storage_key: str,
        capture_date: datetime,
        existing: TurtlePhoto | None,
    ) -> TurtlePhoto:
        now = datetime.now(UTC)
        if existing is not None:
            existing.storage_key = storage_key
            existing.capture_date = capture_date
            existing.meta_edited_at = now
            self.db.commit()
            self.db.refresh(existing)
            return existing
        photo = TurtlePhoto(
            id=uuid4(),
            turtle_id=turtle_id,
            side=side,
            storage_key=storage_key,
            capture_date=capture_date,
            meta_created_at=now,
            meta_edited_at=now,
        )
        self.db.add(photo)
        self.db.commit()
        self.db.refresh(photo)
        return photo

    def soft_delete_photo(self, photo: TurtlePhoto) -> None:
        photo.meta_deleted_at = datetime.now(UTC)
        photo.meta_edited_at = datetime.now(UTC)
        self.db.commit()

    def hard_delete_photo_row(self, photo: TurtlePhoto) -> None:
        self.db.delete(photo)
        self.db.commit()
