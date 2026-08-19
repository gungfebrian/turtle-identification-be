from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.enums import (
    BodyCondition,
    BodyRegion,
    IdentificationMethod,
    MarkingKind,
    Severity,
    TurtleStatus,
)


class LogCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    turtle_id: UUID | None = None
    timestamp: datetime
    place_name: str = Field(min_length=1)
    latitude: float | None = None
    longitude: float | None = None
    status_kind: TurtleStatus = TurtleStatus.SIGHTING
    total_eggs: int | None = Field(default=None, ge=0)
    is_injured: bool | None = None
    suspected_cause: str | None = None
    status_other: str | None = None
    body_condition: BodyCondition | None = None
    body_condition_notes: str | None = None
    behavior: str | None = None
    notes: str | None = None
    curved_carapace_length: float | None = Field(default=None, gt=0)
    curved_carapace_width: float | None = Field(default=None, gt=0)
    weight: float | None = Field(default=None, gt=0)
    identification_method: IdentificationMethod | None = None
    match_confidence: float | None = Field(default=None, ge=0, le=1)


class LogUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turtle_id: UUID | None = None
    timestamp: datetime | None = None
    place_name: str | None = Field(default=None, min_length=1)
    latitude: float | None = None
    longitude: float | None = None
    status_kind: TurtleStatus | None = None
    total_eggs: int | None = Field(default=None, ge=0)
    is_injured: bool | None = None
    suspected_cause: str | None = None
    status_other: str | None = None
    body_condition: BodyCondition | None = None
    body_condition_notes: str | None = None
    behavior: str | None = None
    notes: str | None = None
    curved_carapace_length: float | None = Field(default=None, gt=0)
    curved_carapace_width: float | None = Field(default=None, gt=0)
    weight: float | None = Field(default=None, gt=0)
    identification_method: IdentificationMethod | None = None
    match_confidence: float | None = Field(default=None, ge=0, le=1)


class LogPhotoRefOut(BaseModel):
    id: UUID
    url: str
    capture_date: datetime
    marking_id: UUID | None = None


class MarkingCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    region: BodyRegion
    kind: MarkingKind
    severity: Severity
    notes: str | None = None
    is_permanent: bool = False


class MarkingUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region: BodyRegion | None = None
    kind: MarkingKind | None = None
    severity: Severity | None = None
    notes: str | None = None
    is_permanent: bool | None = None


class MarkingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    log_id: UUID
    region: BodyRegion
    kind: MarkingKind
    severity: Severity
    notes: str | None
    is_permanent: bool
    meta_created_at: datetime
    meta_edited_at: datetime


class LogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    turtle_id: UUID | None
    timestamp: datetime
    place_name: str
    latitude: float | None
    longitude: float | None
    status_kind: TurtleStatus
    total_eggs: int | None
    is_injured: bool | None
    suspected_cause: str | None
    status_other: str | None
    body_condition: BodyCondition | None
    body_condition_notes: str | None
    behavior: str | None
    notes: str | None
    curved_carapace_length: float | None
    curved_carapace_width: float | None
    weight: float | None
    identification_method: IdentificationMethod | None = None
    match_confidence: float | None = None
    meta_created_at: datetime
    meta_edited_at: datetime
    photos: list[LogPhotoRefOut]
    markings: list[MarkingOut]


class LogListOut(BaseModel):
    items: list[LogOut]
    total: int
    limit: int
    offset: int
