from pathlib import Path
from uuid import UUID

import numpy as np
from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_ml_models, get_settings_dep
from app.core.config import Settings
from app.core.ml_state import ModelRegistry
from app.schemas.enums import TurtleSide
from app.schemas.match import MatchResultOut
from app.services.matching.match_service import MatchService
from app.services.photo_storage import PhotoStorage

router = APIRouter(prefix="/match", tags=["match"])


def get_match_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
    registry: ModelRegistry = Depends(get_ml_models),
) -> MatchService:
    return MatchService(db, settings, registry)


@router.post("", response_model=MatchResultOut)
async def match_photo(
    side: TurtleSide = Query(..., description="Side of the query photo (left or right)"),
    limit: int | None = Query(default=None, ge=1, le=50),
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings_dep),
    service: MatchService = Depends(get_match_service),
) -> MatchResultOut:
    storage = PhotoStorage(settings)
    data = await file.read()
    ext = storage.validate_upload(file.content_type, len(data))
    temp_key = f"queries/tmp{ext}"
    storage.save(temp_key, data)
    query_path = storage.absolute_path(temp_key)
    try:
        return service.match_query_photo(
            query_path=query_path,
            query_side=side,
            limit=limit or settings.match_default_limit,
        )
    finally:
        storage.delete(temp_key)
