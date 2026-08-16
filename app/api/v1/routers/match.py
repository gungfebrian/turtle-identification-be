from pathlib import Path
from uuid import UUID

import numpy as np
from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_ml_models, get_settings_dep
from app.core.config import Settings
from app.core.ml_state import ModelRegistry
from app.schemas.enums import TurtleSide
from app.schemas.match import CompareMatchIn, CompareMatchOut, DualMatchResultOut, MatchResultOut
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


def _store_query(storage: PhotoStorage, data: bytes, content_type: str | None, name: str) -> tuple[str, Path]:
    ext = storage.validate_upload(content_type, len(data))
    temp_key = f"queries/{name}{ext}"
    storage.save(temp_key, data)
    return temp_key, storage.absolute_path(temp_key)


@router.post("/pair", response_model=DualMatchResultOut)
async def match_photo_pair(
    side_a: TurtleSide = Query(..., description="Side of the first query photo"),
    side_b: TurtleSide = Query(..., description="Side of the second query photo"),
    limit: int | None = Query(default=None, ge=1, le=50),
    file_a: UploadFile = File(...),
    file_b: UploadFile = File(...),
    settings: Settings = Depends(get_settings_dep),
    service: MatchService = Depends(get_match_service),
) -> DualMatchResultOut:
    """Match two query photos independently. Same rank-1 → combined confidence; else the stronger rank-1."""
    storage = PhotoStorage(settings)
    data_a = await file_a.read()
    data_b = await file_b.read()
    key_a, path_a = _store_query(storage, data_a, file_a.content_type, "pair_a")
    key_b = ""
    try:
        key_b, path_b = _store_query(storage, data_b, file_b.content_type, "pair_b")
        return service.match_query_photo_pair(
            query_path_a=path_a,
            query_side_a=side_a,
            query_path_b=path_b,
            query_side_b=side_b,
            limit=limit or settings.match_default_limit,
        )
    finally:
        storage.delete(key_a)
        if key_b:
            storage.delete(key_b)


@router.post("/compare", response_model=CompareMatchOut)
def compare_photos(
    payload: CompareMatchIn,
    service: MatchService = Depends(get_match_service),
) -> CompareMatchOut:
    """Compare stored embeddings for two indexed gallery photos (MiewID + XFeat LighterGlue + fusion)."""
    return service.compare_indexed_photos(
        query_individual_id=payload.query_individual_id,
        query_side=payload.query_side,
        candidate_individual_id=payload.candidate_individual_id,
        candidate_side=payload.candidate_side,
    )


@router.post("/overlay")
async def match_overlay(
    side: TurtleSide = Query(..., description="Side of the query photo (left or right)"),
    candidate_individual_id: UUID = Query(...),
    candidate_side: TurtleSide = Query(...),
    max_threads: int = Query(default=80, ge=1, le=400),
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings_dep),
    service: MatchService = Depends(get_match_service),
) -> Response:
    """PNG: query (left) and gallery (right) with XFeat LighterGlue match threads."""
    storage = PhotoStorage(settings)
    data = await file.read()
    ext = storage.validate_upload(file.content_type, len(data))
    temp_key = f"queries/overlay{ext}"
    storage.save(temp_key, data)
    query_path = storage.absolute_path(temp_key)
    try:
        png = service.overlay_query_candidate(
            query_path=query_path,
            query_side=side,
            candidate_individual_id=candidate_individual_id,
            candidate_side=candidate_side,
            max_threads=max_threads,
        )
    finally:
        storage.delete(temp_key)
    return Response(content=png, media_type="image/png")
