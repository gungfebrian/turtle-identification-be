from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_v1_router
from app.api.v1.routers.health import router as health_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.services.ml.loader import load_models


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.ml_models_enabled:
        app.state.ml = load_models(settings)
    else:
        app.state.ml = None
    yield
    app.state.ml = None


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Turtle Identification API", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(api_v1_router)

    return app


app = create_app()
