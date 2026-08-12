from unittest.mock import patch

import torch
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.api.deps import get_ml_models
from app.core.config import get_settings
from app.core.ml_state import ModelRegistry
from app.main import create_app, lifespan


def test_lifespan_skips_models_when_disabled():
    app = FastAPI(lifespan=lifespan)

    with TestClient(app) as client:
        assert client.app.state.ml is None


def test_get_ml_models_raises_503_when_disabled():
    app = FastAPI()

    @app.get("/ml-check")
    def ml_check(models=Depends(get_ml_models)):
        return {"loaded": True}

    app.state.ml = None
    client = TestClient(app)
    response = client.get("/ml-check")

    assert response.status_code == 503
    assert response.json()["detail"] == "ML models not loaded"


def test_lifespan_loads_models_when_enabled(monkeypatch):
    monkeypatch.setenv("ML_MODELS_ENABLED", "true")
    get_settings.cache_clear()

    fake_registry = ModelRegistry(
        mega_descriptor=object(),
        xfeat=object(),
        device=torch.device("cpu"),
    )

    try:
        with patch("app.main.load_models", return_value=fake_registry):
            app = create_app()
            with TestClient(app) as client:
                assert client.app.state.ml is fake_registry
    finally:
        get_settings.cache_clear()
