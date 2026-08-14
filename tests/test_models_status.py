from unittest.mock import MagicMock, patch

import torch
from fastapi.testclient import TestClient

from app.api.deps import get_ml_models
from app.core.ml_state import ModelRegistry
from app.main import app
from app.services.ml.diagnostics import ModelCheckResult, ModelComponentCheck


def test_model_status_returns_503_when_models_not_loaded():
    client = TestClient(app)
    response = client.get("/api/v1/models/status")

    assert response.status_code == 503
    assert response.json()["detail"] == "ML models not loaded"


def test_model_status_returns_ok_when_checks_pass():
    fake_registry = ModelRegistry(
        mega_descriptor=MagicMock(),
        xfeat=MagicMock(),
        device=torch.device("cpu"),
    )
    fake_result = ModelCheckResult(
        status="ok",
        device="cpu",
        mega_descriptor=ModelComponentCheck(
            status="ok",
            detail="hf-hub:BVRA/MegaDescriptor-L-384",
            embedding_dim=1536,
        ),
        xfeat=ModelComponentCheck(
            status="ok",
            detail="square_size=512",
            keypoints_detected=12,
        ),
    )

    app.dependency_overrides[get_ml_models] = lambda: fake_registry
    try:
        with patch("app.api.v1.routers.models.check_models", return_value=fake_result):
            client = TestClient(app)
            response = client.get("/api/v1/models/status")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["device"] == "cpu"
    assert body["mega_descriptor"]["embedding_dim"] == 1536
    assert body["xfeat"]["keypoints_detected"] == 12


def test_model_status_returns_503_when_checks_fail():
    fake_registry = ModelRegistry(
        mega_descriptor=MagicMock(),
        xfeat=MagicMock(),
        device=torch.device("cpu"),
    )
    fake_result = ModelCheckResult(
        status="error",
        device="cpu",
        mega_descriptor=ModelComponentCheck(status="error", detail="encode failed"),
        xfeat=ModelComponentCheck(status="ok", detail="square_size=512", keypoints_detected=0),
    )

    app.dependency_overrides[get_ml_models] = lambda: fake_registry
    try:
        with patch("app.api.v1.routers.models.check_models", return_value=fake_result):
            client = TestClient(app)
            response = client.get("/api/v1/models/status")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["status"] == "error"
    assert detail["mega_descriptor"]["detail"] == "encode failed"
