from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_optional_ml_models, get_settings_dep
from app.core.config import Settings
from app.core.ml_state import ModelRegistry
from app.schemas.enums import HealthStatus, TurtleSide, TurtleSpecies
from app.schemas.individuals import (
    IndividualCreate,
    IndividualListOut,
    IndividualOut,
    IndividualUpdate,
    PhotoRefOut,
)
from app.schemas.logs import LogListOut
from app.api.v1.routers.logs import get_log_service
from app.services.individual_service import IndividualService
from app.services.log_service import LogService

router = APIRouter(prefix="/individuals", tags=["individuals"])


def get_individual_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
    registry: ModelRegistry | None = Depends(get_optional_ml_models),
) -> IndividualService:
    return IndividualService(db, settings, registry)


@router.post("", response_model=IndividualOut, status_code=201)
def create_individual(
    payload: IndividualCreate,
    service: IndividualService = Depends(get_individual_service),
) -> IndividualOut:
    return service.create(payload)


@router.get("", response_model=IndividualListOut)
def list_individuals(
    q: str | None = Query(default=None),
    species: list[TurtleSpecies] | None = Query(default=None),
    condition: HealthStatus | None = Query(default=None),
    sort: str = Query(default="name", pattern="^(name|last_seen_desc)$"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: IndividualService = Depends(get_individual_service),
) -> IndividualListOut:
    items, total = service.list_individuals(
        q=q, species=species, condition=condition, sort=sort, limit=limit, offset=offset
    )
    return IndividualListOut(items=items, total=total, limit=limit, offset=offset)


@router.get("/{individual_id}", response_model=IndividualOut)
def get_individual(
    individual_id: UUID,
    service: IndividualService = Depends(get_individual_service),
) -> IndividualOut:
    return service.get(individual_id)


@router.get("/{individual_id}/logs", response_model=LogListOut)
def list_individual_logs(
    individual_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: LogService = Depends(get_log_service),
) -> LogListOut:
    return service.list_for_turtle(individual_id, limit=limit, offset=offset)


@router.patch("/{individual_id}", response_model=IndividualOut)
def update_individual(
    individual_id: UUID,
    payload: IndividualUpdate,
    service: IndividualService = Depends(get_individual_service),
) -> IndividualOut:
    return service.update(individual_id, payload)


@router.delete("/{individual_id}", status_code=204)
def delete_individual(
    individual_id: UUID,
    service: IndividualService = Depends(get_individual_service),
) -> Response:
    service.delete(individual_id)
    return Response(status_code=204)


@router.put("/{individual_id}/photos/{side}", response_model=PhotoRefOut)
async def upload_photo(
    individual_id: UUID,
    side: TurtleSide,
    file: UploadFile = File(...),
    service: IndividualService = Depends(get_individual_service),
) -> PhotoRefOut:
    data = await file.read()
    return service.upload_photo(
        individual_id,
        side,
        content_type=file.content_type,
        data=data,
    )


@router.get("/{individual_id}/photos/{side}")
def get_photo(
    individual_id: UUID,
    side: TurtleSide,
    service: IndividualService = Depends(get_individual_service),
) -> Response:
    data, content_type = service.get_photo_file(individual_id, side)
    return Response(content=data, media_type=content_type)


@router.delete("/{individual_id}/photos/{side}", status_code=204)
def delete_photo(
    individual_id: UUID,
    side: TurtleSide,
    service: IndividualService = Depends(get_individual_service),
) -> Response:
    service.delete_photo(individual_id, side)
    return Response(status_code=204)
