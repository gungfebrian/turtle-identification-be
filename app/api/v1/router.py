from fastapi import APIRouter

from app.api.v1.routers.models import router as models_router

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(models_router)
