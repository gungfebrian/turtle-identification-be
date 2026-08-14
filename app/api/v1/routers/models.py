from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_ml_models
from app.core.ml_state import ModelRegistry
from app.schemas.models import ModelCheckOut, ModelComponentOut
from app.services.ml.diagnostics import ModelCheckResult, check_models

router = APIRouter(prefix="/models", tags=["models"])


def _to_schema(result: ModelCheckResult) -> ModelCheckOut:
    return ModelCheckOut(
        status=result.status,
        device=result.device,
        mega_descriptor=ModelComponentOut(
            status=result.mega_descriptor.status,
            detail=result.mega_descriptor.detail,
            embedding_dim=result.mega_descriptor.embedding_dim,
            keypoints_detected=result.mega_descriptor.keypoints_detected,
        ),
        xfeat=ModelComponentOut(
            status=result.xfeat.status,
            detail=result.xfeat.detail,
            embedding_dim=result.xfeat.embedding_dim,
            keypoints_detected=result.xfeat.keypoints_detected,
        ),
    )


@router.get("/status", response_model=ModelCheckOut)
def model_status(registry: ModelRegistry = Depends(get_ml_models)) -> ModelCheckOut:
    result = check_models(registry)
    response = _to_schema(result)
    if result.status != "ok":
        raise HTTPException(status_code=503, detail=response.model_dump())
    return response
