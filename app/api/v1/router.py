from fastapi import APIRouter

from app.api.v1.routers.individuals import router as individuals_router
from app.api.v1.routers.logs import router as logs_router
from app.api.v1.routers.match import router as match_router
from app.api.v1.routers.models import router as models_router
from app.api.v1.routers.dashboard import router as dashboard_router
from app.api.v1.routers.exports import router as exports_router
from app.api.v1.routers.favorites import router as favorites_router

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(individuals_router)
api_v1_router.include_router(logs_router)
api_v1_router.include_router(match_router)
api_v1_router.include_router(models_router)
api_v1_router.include_router(dashboard_router)
api_v1_router.include_router(exports_router)
api_v1_router.include_router(favorites_router)
