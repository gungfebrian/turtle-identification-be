from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import (
    DuplicateIndividualError,
    DuplicateProfileCodeError,
    IndividualNotFoundError,
    PhotoNotFoundError,
)
from app.core.ml_state import ModelRegistry
from app.models.sea_turtle_profile import SeaTurtleProfile
from app.repositories.individual_repository import IndividualRepository
from app.repositories.log_repository import LogRepository
from app.schemas.enums import HealthStatus, TurtleSide, TurtleSpecies
from app.schemas.individuals import (
    IndividualCreate,
    IndividualOut,
    IndividualUpdate,
    LatestMeasurementsOut,
    PhotoRefOut,
)
from app.services.ml.embedding_indexer import EmbeddingIndexer
from app.services.ml.xfeat_cache import XFeatCache
from app.services.photo_storage import PhotoStorage


class IndividualService:
    def __init__(
        self,
        db: Session,
        settings: Settings,
        registry: ModelRegistry | None = None,
    ) -> None:
        self._db = db
        self._repo = IndividualRepository(db)
        self._logs = LogRepository(db)
        self._storage = PhotoStorage(settings)
        self._settings = settings
        self._registry = registry
        self._indexer = (
            EmbeddingIndexer(registry, XFeatCache(Path(settings.xfeat_cache_root), registry.xfeat))
            if registry is not None
            else None
        )

    def create(self, payload: IndividualCreate) -> IndividualOut:
        if self._repo.get_by_id_include_deleted(payload.id) is not None:
            raise DuplicateIndividualError()
        if self._repo.get_by_profile_code(payload.profile_code) is not None:
            raise DuplicateProfileCodeError()
        now = datetime.now(UTC)
        profile = SeaTurtleProfile(
            id=payload.id,
            name=payload.name,
            species=payload.species.value,
            sex=payload.sex.value,
            first_seen_date=payload.first_seen_date or now,
            profile_code=payload.profile_code,
            current_health_status=payload.current_health_status.value,
            meta_created_at=now,
            meta_edited_at=now,
        )
        created = self._repo.create(profile)
        return self._to_out(created)

    def get(self, individual_id: UUID) -> IndividualOut:
        profile = self._require_profile(individual_id)
        return self._to_out(profile)

    def list_individuals(
        self,
        *,
        q: str | None,
        species: TurtleSpecies | None,
        limit: int,
        offset: int,
    ) -> tuple[list[IndividualOut], int]:
        profiles, total = self._repo.list_individuals(
            q=q,
            species=species,
            limit=limit,
            offset=offset,
        )
        return [self._to_out(p) for p in profiles], total

    def update(self, individual_id: UUID, payload: IndividualUpdate) -> IndividualOut:
        profile = self._require_profile(individual_id)
        if payload.name is not None:
            profile.name = payload.name
        if payload.species is not None:
            profile.species = payload.species.value
        if payload.sex is not None:
            profile.sex = payload.sex.value
        if payload.profile_code is not None:
            existing = self._repo.get_by_profile_code(payload.profile_code)
            if existing is not None and existing.id != profile.id:
                raise DuplicateProfileCodeError()
            profile.profile_code = payload.profile_code
        if payload.current_health_status is not None:
            profile.current_health_status = payload.current_health_status.value
        if payload.first_seen_date is not None:
            profile.first_seen_date = payload.first_seen_date
        updated = self._repo.update(profile)
        return self._to_out(updated)

    def delete(self, individual_id: UUID) -> None:
        profile = self._require_profile(individual_id)
        self._repo.soft_delete(profile)

    def upload_photo(
        self,
        individual_id: UUID,
        side: TurtleSide,
        *,
        content_type: str | None,
        data: bytes,
    ) -> PhotoRefOut:
        profile = self._require_profile(individual_id)
        ext = self._storage.validate_upload(content_type, len(data))
        storage_key = self._storage.storage_key(individual_id, side, ext)
        existing = self._repo.get_photo(individual_id, side.value)
        if existing is not None:
            self._storage.delete(existing.storage_key)
        self._storage.save(storage_key, data)
        now = datetime.now(UTC)
        saved = self._repo.save_photo(
            turtle_id=profile.id,
            side=side.value,
            storage_key=storage_key,
            capture_date=now,
            existing=existing,
        )
        if (
            self._indexer is not None
            and self._settings.ml_index_on_upload
        ):
            image_path = self._storage.absolute_path(storage_key)
            self._indexer.index_photo(self._db, saved, image_path)
        return PhotoRefOut(
            url=f"/api/v1/individuals/{individual_id}/photos/{side.value}",
            capture_date=saved.capture_date,
        )

    def get_photo_file(self, individual_id: UUID, side: TurtleSide) -> tuple[bytes, str]:
        self._require_profile(individual_id)
        photo = self._repo.get_photo(individual_id, side.value)
        if photo is None:
            raise PhotoNotFoundError()
        return self._storage.read(photo.storage_key)

    def delete_photo(self, individual_id: UUID, side: TurtleSide) -> None:
        self._require_profile(individual_id)
        photo = self._repo.get_photo(individual_id, side.value)
        if photo is None:
            raise PhotoNotFoundError()
        self._storage.delete(photo.storage_key)
        self._repo.hard_delete_photo_row(photo)

    def _require_profile(self, individual_id: UUID) -> SeaTurtleProfile:
        profile = self._repo.get_by_id(individual_id)
        if profile is None:
            raise IndividualNotFoundError()
        return profile

    def _to_out(self, profile: SeaTurtleProfile) -> IndividualOut:
        photos: dict[str, PhotoRefOut | None] = {"left": None, "right": None}
        for photo in profile.photos:
            if photo.meta_deleted_at is not None:
                continue
            photos[photo.side] = PhotoRefOut(
                url=f"/api/v1/individuals/{profile.id}/photos/{photo.side}",
                capture_date=photo.capture_date,
            )
        latest = self._logs.latest_for_turtle(profile.id)
        measured = self._logs.latest_with_measurements(profile.id)
        measurements = None
        if measured is not None:
            measurements = LatestMeasurementsOut(
                curved_carapace_length=measured.curved_carapace_length,
                curved_carapace_width=measured.curved_carapace_width,
                weight=measured.weight,
                log_id=measured.id,
                timestamp=measured.timestamp,
            )
        return IndividualOut(
            id=profile.id,
            name=profile.name,
            species=profile.species,
            sex=profile.sex,
            profile_code=profile.profile_code,
            current_health_status=HealthStatus(profile.current_health_status),
            first_seen_date=profile.first_seen_date,
            last_seen_date=None if latest is None else latest.timestamp,
            last_seen_location=None if latest is None else latest.place_name,
            total_sightings=self._logs.count_for_turtle(profile.id),
            latest_measurements=measurements,
            meta_created_at=profile.meta_created_at,
            meta_edited_at=profile.meta_edited_at,
            photos=photos,
        )
