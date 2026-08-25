from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from app.schemas.enums import HealthStatus, TurtleSpecies


class DashboardMonth(BaseModel):
    month: str
    sightings: int
    new_individuals: int


class DashboardSpeciesCount(BaseModel):
    species: TurtleSpecies
    individuals: int
    sightings: int


class DashboardSummaryOut(BaseModel):
    since: datetime
    until: datetime
    months: list[DashboardMonth]
    species: list[DashboardSpeciesCount]


class MapSightingOut(BaseModel):
    log_id: UUID
    turtle_id: UUID | None
    name: str | None
    species: TurtleSpecies | None
    condition: HealthStatus | None
    timestamp: datetime
    place_name: str
    latitude: float
    longitude: float


class MapSightingListOut(BaseModel):
    items: list[MapSightingOut]
    total: int
    limit: int
    offset: int
