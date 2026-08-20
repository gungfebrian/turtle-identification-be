from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_settings_dep
from app.core.config import Settings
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
from app.services.log_service import LogService

router = APIRouter(prefix="/logs", tags=["logs"])


def get_log_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> LogService:
    return LogService(db, settings)


@router.post("", response_model=LogOut, status_code=201)
def create_log(
    payload: LogCreate,
    service: LogService = Depends(get_log_service),
) -> LogOut:
    return service.create(payload)


@router.get("", response_model=LogListOut)
def list_logs(
    since: datetime | None = Query(default=None),
    until: datetime | None = Query(default=None),
    identified_only: bool = Query(default=True),
    has_coordinates: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: LogService = Depends(get_log_service),
) -> LogListOut:
    return service.list_all(
        since=since,
        until=until,
        identified_only=identified_only,
        has_coordinates=has_coordinates,
        limit=limit,
        offset=offset,
    )


@router.get("/{log_id}", response_model=LogOut)
def get_log(
    log_id: UUID,
    service: LogService = Depends(get_log_service),
) -> LogOut:
    return service.get(log_id)


@router.patch("/{log_id}", response_model=LogOut)
def update_log(
    log_id: UUID,
    payload: LogUpdate,
    service: LogService = Depends(get_log_service),
) -> LogOut:
    return service.update(log_id, payload)


@router.delete("/{log_id}", status_code=204)
def delete_log(
    log_id: UUID,
    service: LogService = Depends(get_log_service),
) -> Response:
    service.delete(log_id)
    return Response(status_code=204)


@router.post("/{log_id}/markings", response_model=MarkingOut, status_code=201)
def create_marking(
    log_id: UUID,
    payload: MarkingCreate,
    service: LogService = Depends(get_log_service),
) -> MarkingOut:
    return service.create_marking(log_id, payload)


@router.patch("/{log_id}/markings/{marking_id}", response_model=MarkingOut)
def update_marking(
    log_id: UUID,
    marking_id: UUID,
    payload: MarkingUpdate,
    service: LogService = Depends(get_log_service),
) -> MarkingOut:
    return service.update_marking(log_id, marking_id, payload)


@router.delete("/{log_id}/markings/{marking_id}", status_code=204)
def delete_marking(
    log_id: UUID,
    marking_id: UUID,
    service: LogService = Depends(get_log_service),
) -> Response:
    service.delete_marking(log_id, marking_id)
    return Response(status_code=204)


@router.put("/{log_id}/photos/{photo_id}", response_model=LogPhotoRefOut)
async def upload_log_photo(
    log_id: UUID,
    photo_id: UUID,
    file: UploadFile = File(...),
    marking_id: UUID | None = Query(default=None),
    service: LogService = Depends(get_log_service),
) -> LogPhotoRefOut:
    data = await file.read()
    return service.upload_photo(
        log_id,
        photo_id,
        content_type=file.content_type,
        data=data,
        marking_id=marking_id,
    )


@router.get("/{log_id}/photos/{photo_id}")
def get_log_photo(
    log_id: UUID,
    photo_id: UUID,
    service: LogService = Depends(get_log_service),
) -> Response:
    data, content_type = service.get_photo_file(log_id, photo_id)
    return Response(content=data, media_type=content_type)


@router.delete("/{log_id}/photos/{photo_id}", status_code=204)
def delete_log_photo(
    log_id: UUID,
    photo_id: UUID,
    service: LogService = Depends(get_log_service),
) -> Response:
    service.delete_photo(log_id, photo_id)
    return Response(status_code=204)
