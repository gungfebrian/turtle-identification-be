from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import (
    DomainError,
    DuplicateLogError,
    IndividualNotFoundError,
    LogNotFoundError,
    MarkingNotFoundError,
    PhotoNotFoundError,
)
from app.models.body_marking import BodyMarking
from app.models.log_photo import LogPhoto
from app.models.turtle_log import TurtleLog
from app.repositories.individual_repository import IndividualRepository
from app.repositories.log_repository import LogRepository
from app.schemas.enums import BodyCondition, IdentificationMethod, MarkingKind, TurtleStatus
from app.schemas.logs import (
    LogCreate,
    LogListOut,
    LogOut,
    LogPhotoRefOut,
    LogUpdate,
    MarkingCreate,
    MarkingOut,
    MarkingUpdate,
)
from app.services.photo_storage import PhotoStorage


def validate_status_payload(
    status_kind: TurtleStatus,
    *,
    total_eggs: int | None,
    is_injured: bool | None,
    suspected_cause: str | None,
    status_other: str | None,
) -> None:
    if status_kind == TurtleStatus.NESTING:
        if is_injured is not None or suspected_cause is not None:
            raise DomainError("Nesting logs cannot include stranding or deceased fields")
        return
    if status_kind == TurtleStatus.STRANDED:
        if total_eggs is not None or suspected_cause is not None:
            raise DomainError("Stranded logs cannot include nesting or deceased fields")
        return
    if status_kind == TurtleStatus.DECEASED:
        if total_eggs is not None or is_injured is not None:
            raise DomainError("Deceased logs cannot include nesting or stranded fields")
        return
    if status_kind == TurtleStatus.OTHER:
        return
    if total_eggs is not None or is_injured is not None or suspected_cause is not None:
        raise DomainError(f"{status_kind.value} logs cannot include status payload fields")


class LogService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self._db = db
        self._repo = LogRepository(db)
        self._individuals = IndividualRepository(db)
        self._storage = PhotoStorage(settings)

    def create(self, payload: LogCreate) -> LogOut:
        if self._repo.get_by_id_include_deleted(payload.id) is not None:
            raise DuplicateLogError()
        if payload.turtle_id is not None and self._individuals.get_by_id(payload.turtle_id) is None:
            raise IndividualNotFoundError()
        validate_status_payload(
            payload.status_kind,
            total_eggs=payload.total_eggs,
            is_injured=payload.is_injured,
            suspected_cause=payload.suspected_cause,
            status_other=payload.status_other,
        )
        now = datetime.now(UTC)
        log = TurtleLog(
            id=payload.id,
            turtle_id=payload.turtle_id,
            timestamp=payload.timestamp,
            place_name=payload.place_name,
            latitude=payload.latitude,
            longitude=payload.longitude,
            status_kind=payload.status_kind.value,
            total_eggs=payload.total_eggs,
            is_injured=payload.is_injured,
            suspected_cause=payload.suspected_cause,
            status_other=payload.status_other,
            body_condition=None if payload.body_condition is None else payload.body_condition.value,
            body_condition_notes=payload.body_condition_notes,
            behavior=payload.behavior,
            notes=payload.notes,
            curved_carapace_length=payload.curved_carapace_length,
            curved_carapace_width=payload.curved_carapace_width,
            weight=payload.weight,
            identification_method=(
                None if payload.identification_method is None else payload.identification_method.value
            ),
            match_confidence=payload.match_confidence,
            meta_created_at=now,
            meta_edited_at=now,
        )
        self._require_both_identity_photos(log)
        created = self._repo.create(log)
        self._sync_profile_health_for_turtle(created.turtle_id)
        return self._to_out(created)

    def get(self, log_id: UUID) -> LogOut:
        return self._to_out(self._require_log(log_id))

    def list_for_turtle(self, turtle_id: UUID, *, limit: int, offset: int) -> LogListOut:
        if self._individuals.get_by_id(turtle_id) is None:
            raise IndividualNotFoundError()
        items, total = self._repo.list_for_turtle(turtle_id, limit=limit, offset=offset)
        return LogListOut(
            items=[self._to_out(item) for item in items],
            total=total,
            limit=limit,
            offset=offset,
        )

    def list_all(
        self,
        *,
        since: datetime | None,
        until: datetime | None,
        identified_only: bool,
        has_coordinates: bool,
        limit: int,
        offset: int,
    ) -> LogListOut:
        items, total = self._repo.list_all(
            since=since,
            until=until,
            identified_only=identified_only,
            has_coordinates=has_coordinates,
            limit=limit,
            offset=offset,
        )
        return LogListOut(
            items=[self._to_out(item) for item in items],
            total=total,
            limit=limit,
            offset=offset,
        )

    def update(self, log_id: UUID, payload: LogUpdate) -> LogOut:
        log = self._require_log(log_id)
        previous_turtle_id = log.turtle_id
        if "turtle_id" in payload.model_fields_set:
            if payload.turtle_id is not None and self._individuals.get_by_id(payload.turtle_id) is None:
                raise IndividualNotFoundError()
            log.turtle_id = payload.turtle_id
        if payload.timestamp is not None:
            log.timestamp = payload.timestamp
        if payload.place_name is not None:
            log.place_name = payload.place_name
        if "latitude" in payload.model_fields_set:
            log.latitude = payload.latitude
        if "longitude" in payload.model_fields_set:
            log.longitude = payload.longitude
        if payload.status_kind is not None:
            log.status_kind = payload.status_kind.value
        if "total_eggs" in payload.model_fields_set:
            log.total_eggs = payload.total_eggs
        if "is_injured" in payload.model_fields_set:
            log.is_injured = payload.is_injured
        if "suspected_cause" in payload.model_fields_set:
            log.suspected_cause = payload.suspected_cause
        if "status_other" in payload.model_fields_set:
            log.status_other = payload.status_other
        if "body_condition" in payload.model_fields_set:
            log.body_condition = (
                None if payload.body_condition is None else payload.body_condition.value
            )
        if "body_condition_notes" in payload.model_fields_set:
            log.body_condition_notes = payload.body_condition_notes
        if "behavior" in payload.model_fields_set:
            log.behavior = payload.behavior
        if "notes" in payload.model_fields_set:
            log.notes = payload.notes
        if "curved_carapace_length" in payload.model_fields_set:
            log.curved_carapace_length = payload.curved_carapace_length
        if "curved_carapace_width" in payload.model_fields_set:
            log.curved_carapace_width = payload.curved_carapace_width
        if "weight" in payload.model_fields_set:
            log.weight = payload.weight
        if "identification_method" in payload.model_fields_set:
            log.identification_method = (
                None if payload.identification_method is None else payload.identification_method.value
            )
        if "match_confidence" in payload.model_fields_set:
            log.match_confidence = payload.match_confidence
        validate_status_payload(
            TurtleStatus(log.status_kind),
            total_eggs=log.total_eggs,
            is_injured=log.is_injured,
            suspected_cause=log.suspected_cause,
            status_other=log.status_other,
        )
        self._require_both_identity_photos(log)
        updated = self._repo.update(log)
        self._sync_profile_health_for_turtle(previous_turtle_id)
        self._sync_profile_health_for_turtle(updated.turtle_id)
        return self._to_out(updated)

    def delete(self, log_id: UUID) -> None:
        log = self._require_log(log_id)
        turtle_id = log.turtle_id
        self._repo.soft_delete(log)
        self._sync_profile_health_for_turtle(turtle_id)

    def create_marking(self, log_id: UUID, payload: MarkingCreate) -> MarkingOut:
        log = self._require_log(log_id)
        if self._repo.get_marking(payload.id) is not None:
            raise DomainError("Marking already exists")
        is_permanent = payload.is_permanent
        if payload.kind == MarkingKind.MISSING_LIMB:
            is_permanent = True
        if log.body_condition == BodyCondition.SCARRED.value:
            is_permanent = True
        now = datetime.now(UTC)
        marking = BodyMarking(
            id=payload.id,
            log_id=log.id,
            region=payload.region.value,
            kind=payload.kind.value,
            severity=payload.severity.value,
            notes=payload.notes,
            is_permanent=is_permanent,
            meta_created_at=now,
            meta_edited_at=now,
        )
        created = self._repo.create_marking(marking)
        return MarkingOut.model_validate(created)

    def update_marking(self, log_id: UUID, marking_id: UUID, payload: MarkingUpdate) -> MarkingOut:
        self._require_log(log_id)
        marking = self._require_marking(marking_id)
        if marking.log_id != log_id:
            raise MarkingNotFoundError()
        if payload.region is not None:
            marking.region = payload.region.value
        if payload.kind is not None:
            marking.kind = payload.kind.value
        if payload.severity is not None:
            marking.severity = payload.severity.value
        if "notes" in payload.model_fields_set:
            marking.notes = payload.notes
        if payload.is_permanent is not None:
            marking.is_permanent = payload.is_permanent
        return MarkingOut.model_validate(self._repo.update_marking(marking))

    def delete_marking(self, log_id: UUID, marking_id: UUID) -> None:
        self._require_log(log_id)
        marking = self._require_marking(marking_id)
        if marking.log_id != log_id:
            raise MarkingNotFoundError()
        self._repo.soft_delete_marking(marking)

    def upload_photo(
        self,
        log_id: UUID,
        photo_id: UUID,
        *,
        content_type: str | None,
        data: bytes,
        marking_id: UUID | None = None,
    ) -> LogPhotoRefOut:
        log = self._require_log(log_id)
        if marking_id is not None:
            marking = self._require_marking(marking_id)
            if marking.log_id != log_id:
                raise MarkingNotFoundError()
        ext = self._storage.validate_upload(content_type, len(data))
        storage_key = self._storage.log_storage_key(log_id, photo_id, ext)
        existing = self._repo.get_photo(photo_id)
        if existing is not None and existing.log_id != log_id:
            raise DomainError("Photo already exists")
        if existing is not None:
            self._storage.delete(existing.storage_key)
            self._storage.save(storage_key, data)
            existing.storage_key = storage_key
            existing.capture_date = datetime.now(UTC)
            existing.marking_id = marking_id
            saved = self._repo.update_photo(existing)
        else:
            self._storage.save(storage_key, data)
            now = datetime.now(UTC)
            saved = self._repo.save_photo(
                LogPhoto(
                    id=photo_id,
                    log_id=log.id,
                    marking_id=marking_id,
                    storage_key=storage_key,
                    capture_date=now,
                    meta_created_at=now,
                    meta_edited_at=now,
                )
            )
        return LogPhotoRefOut(
            id=saved.id,
            url=f"/api/v1/logs/{log_id}/photos/{saved.id}",
            capture_date=saved.capture_date,
            marking_id=saved.marking_id,
        )

    def get_photo_file(self, log_id: UUID, photo_id: UUID) -> tuple[bytes, str]:
        self._require_log(log_id)
        photo = self._repo.get_photo(photo_id)
        if photo is None or photo.log_id != log_id:
            raise PhotoNotFoundError()
        return self._storage.read(photo.storage_key)

    def delete_photo(self, log_id: UUID, photo_id: UUID) -> None:
        self._require_log(log_id)
        photo = self._repo.get_photo(photo_id)
        if photo is None or photo.log_id != log_id:
            raise PhotoNotFoundError()
        self._storage.delete(photo.storage_key)
        self._repo.hard_delete_photo_row(photo)

    def _require_log(self, log_id: UUID) -> TurtleLog:
        log = self._repo.get_by_id(log_id)
        if log is None:
            raise LogNotFoundError()
        return log

    def _require_marking(self, marking_id: UUID) -> BodyMarking:
        marking = self._repo.get_marking(marking_id)
        if marking is None:
            raise MarkingNotFoundError()
        return marking

    def _require_both_identity_photos(self, log: TurtleLog) -> None:
        if log.identification_method != IdentificationMethod.NEW_INDIVIDUAL.value:
            return
        if log.turtle_id is None:
            raise DomainError("New individuals must be assigned a turtle before confirmation")
        profile = self._individuals.get_by_id(log.turtle_id)
        if profile is None:
            raise IndividualNotFoundError()
        sides = {
            photo.side
            for photo in profile.photos
            if photo.meta_deleted_at is None
        }
        if "left" not in sides or "right" not in sides:
            raise DomainError("New individuals require both left and right identity photos")

    def _sync_profile_health_for_turtle(self, turtle_id: UUID | None) -> None:
        if turtle_id is None:
            return
        profile = self._individuals.get_by_id(turtle_id)
        if profile is None:
            return
        latest = self._repo.latest_with_condition(turtle_id)
        profile.current_health_status = "unknown" if latest is None else latest.body_condition
        self._individuals.update(profile)

    def _to_out(self, log: TurtleLog) -> LogOut:
        photos = [
            LogPhotoRefOut(
                id=photo.id,
                url=f"/api/v1/logs/{log.id}/photos/{photo.id}",
                capture_date=photo.capture_date,
                marking_id=photo.marking_id,
            )
            for photo in log.photos
            if photo.meta_deleted_at is None
        ]
        markings = [
            MarkingOut.model_validate(marking)
            for marking in log.markings
            if marking.meta_deleted_at is None
        ]
        return LogOut(
            id=log.id,
            turtle_id=log.turtle_id,
            timestamp=log.timestamp,
            place_name=log.place_name,
            latitude=log.latitude,
            longitude=log.longitude,
            status_kind=log.status_kind,
            total_eggs=log.total_eggs,
            is_injured=log.is_injured,
            suspected_cause=log.suspected_cause,
            status_other=log.status_other,
            body_condition=log.body_condition,
            body_condition_notes=log.body_condition_notes,
            behavior=log.behavior,
            notes=log.notes,
            curved_carapace_length=log.curved_carapace_length,
            curved_carapace_width=log.curved_carapace_width,
            weight=log.weight,
            identification_method=log.identification_method,
            match_confidence=log.match_confidence,
            meta_created_at=log.meta_created_at,
            meta_edited_at=log.meta_edited_at,
            photos=photos,
            markings=markings,
        )
