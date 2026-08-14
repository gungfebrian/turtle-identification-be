from collections.abc import Generator

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.ml_state import ModelRegistry
from app.db.session import SessionLocal


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_settings_dep() -> Settings:
    return get_settings()


def get_ml_models(request: Request) -> ModelRegistry:
    registry = getattr(request.app.state, "ml", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="ML models not loaded")
    return registry


def get_optional_ml_models(request: Request) -> ModelRegistry | None:
    return getattr(request.app.state, "ml", None)
