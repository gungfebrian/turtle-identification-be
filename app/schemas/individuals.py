from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.enums import TurtleSex, TurtleSpecies


class IndividualCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    name: str = Field(min_length=1)
    species: TurtleSpecies
    sex: TurtleSex = TurtleSex.UNKNOWN


class IndividualUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1)
    species: TurtleSpecies | None = None
    sex: TurtleSex | None = None


class PhotoRefOut(BaseModel):
    url: str
    capture_date: datetime


class IndividualOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    species: TurtleSpecies
    sex: TurtleSex
    first_seen_date: datetime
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
