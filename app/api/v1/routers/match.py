from io import BytesIO
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_ml_models, get_settings_dep
from app.core.config import Settings
from app.core.exceptions import InvalidImageError
from app.core.ml_state import ModelRegistry
from app.schemas.enums import TurtleSide
from app.schemas.match import (
    CompareMatchIn,
    CompareMatchOut,
    DualMatchResultOut,
    MatchResultOut,
    OverlayAnnotationsOut,
)
from app.services.matching.match_service import MatchService
from app.services.photo_storage import PhotoStorage

router = APIRouter(prefix="/match", tags=["match"])

_OVERLAY_MAX_DIMENSION = 2048
_OVERLAY_SQUARE_TOLERANCE = 0.05


def _validate_overlay_jpeg(data: bytes, content_type: str | None) -> None:
    """Validate the actual upload, not only the multipart MIME declaration."""
    if content_type != "image/jpeg":
        raise InvalidImageError("Overlay input must be a JPEG image")
    if not data:
        raise InvalidImageError("Overlay input is empty")

    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
        with Image.open(BytesIO(data)) as image:
            if image.format != "JPEG":
                raise InvalidImageError("Overlay input must be a JPEG image")
            oriented = ImageOps.exif_transpose(image)
            width, height = oriented.size
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        raise InvalidImageError("Overlay input is not a readable JPEG image") from exc

    if width < 1 or height < 1 or max(width, height) > _OVERLAY_MAX_DIMENSION:
        raise InvalidImageError("Overlay image dimensions must not exceed 2048 pixels")
    if abs(width - height) / max(width, height) > _OVERLAY_SQUARE_TOLERANCE:
        raise InvalidImageError("Overlay image must be square")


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
    max_threads: int = Query(..., ge=1, le=256),
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings_dep),
    service: MatchService = Depends(get_match_service),
) -> Response:
    """PNG: query (left) and gallery (right) with XFeat LighterGlue match threads."""
    storage = PhotoStorage(settings)
    data = await file.read()
    if len(data) > settings.max_image_bytes:
        # Keep the established upload-size error and status for consistency with
        # the other matching endpoints.
        storage.validate_upload(file.content_type, len(data))
    _validate_overlay_jpeg(data, file.content_type)
    ext = ".jpg"
    temp_key = f"queries/overlay-{uuid4()}{ext}"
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


@router.post("/overlay/annotations", response_model=OverlayAnnotationsOut)
async def match_overlay_annotations(
    side: TurtleSide = Query(..., description="Side of the query photo (left or right)"),
    candidate_individual_id: UUID = Query(...),
    candidate_side: TurtleSide = Query(...),
    max_threads: int = Query(..., ge=1, le=256),
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings_dep),
    service: MatchService = Depends(get_match_service),
) -> OverlayAnnotationsOut:
    """JSON keypoint annotations for an interactive overlay viewer."""
    storage = PhotoStorage(settings)
    data = await file.read()
    if len(data) > settings.max_image_bytes:
        storage.validate_upload(file.content_type, len(data))
    _validate_overlay_jpeg(data, file.content_type)
    temp_key = f"queries/overlay-annotations-{uuid4()}.jpg"
    storage.save(temp_key, data)
    query_path = storage.absolute_path(temp_key)
    try:
        return service.overlay_annotations_query_candidate(
            query_path=query_path,
            query_side=side,
            candidate_individual_id=candidate_individual_id,
            candidate_side=candidate_side,
            max_threads=max_threads,
        )
    finally:
        storage.delete(temp_key)
