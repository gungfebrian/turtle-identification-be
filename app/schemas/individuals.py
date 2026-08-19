from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.enums import HealthStatus, TurtleSex, TurtleSpecies


class IndividualCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    name: str = Field(min_length=1)
    species: TurtleSpecies
    sex: TurtleSex = TurtleSex.UNKNOWN
    profile_code: str
    current_health_status: HealthStatus = HealthStatus.UNKNOWN
    first_seen_date: datetime | None = None

    @field_validator("profile_code")
    @classmethod
    def six_digits(cls, value: str) -> str:
        if not value.isdigit() or len(value) != 6:
            raise ValueError("profile_code must be exactly six digits")
        return value


class IndividualUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1)
    species: TurtleSpecies | None = None
    sex: TurtleSex | None = None
    profile_code: str | None = None
    current_health_status: HealthStatus | None = None
    first_seen_date: datetime | None = None

    @field_validator("profile_code")
    @classmethod
    def six_digits(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not value.isdigit() or len(value) != 6:
            raise ValueError("profile_code must be exactly six digits")
        return value


class PhotoRefOut(BaseModel):
    url: str
    capture_date: datetime


class LatestMeasurementsOut(BaseModel):
    curved_carapace_length: float | None
    curved_carapace_width: float | None
    weight: float | None
    log_id: UUID
    timestamp: datetime


class IndividualOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    species: TurtleSpecies
    sex: TurtleSex
    profile_code: str
    current_health_status: HealthStatus
    first_seen_date: datetime
    last_seen_date: datetime | None = None
    last_seen_location: str | None = None
    total_sightings: int = 0
    latest_measurements: LatestMeasurementsOut | None = None
    meta_created_at: datetime
    meta_edited_at: datetime
    photos: dict[str, PhotoRefOut | None]


class IndividualListOut(BaseModel):
    items: list[IndividualOut]
    total: int
    limit: int
    offset: int


class PhotoOut(BaseModel):
    side: str
    url: str
    capture_date: datetime
