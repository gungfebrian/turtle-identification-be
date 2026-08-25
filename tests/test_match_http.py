from datetime import UTC, datetime
from unittest.mock import MagicMock
from uuid import uuid4

from app.api.v1.routers.match import get_match_service
from app.core.exceptions import CalibratorNotConfiguredError, EmptyGalleryError
from app.main import app
from app.schemas.enums import HealthStatus, MatchState, TurtleSide
from app.schemas.individuals import PhotoRefOut
from app.schemas.match import (
    DualMatchResultOut,
    MatchCandidateOut,
    MatchQueryOut,
    MatchResultOut,
    OverlayAnnotationsOut,
    PairedCandidateOut,
    SideEvidenceOut,
)
from tests.conftest import make_jpeg_bytes


def _candidate(individual_id=None) -> MatchCandidateOut:
    turtle_id = individual_id or uuid4()
    return MatchCandidateOut(
        individual_id=turtle_id,
        name="Song",
        species="green",
        profile_code="000001",
        rank=1,
        fused_score=0.044,
        confidence=0.80,
        confidence_percent=80,
        global_score=0.82,
        global_calibrated=0.11,
        local_match=210,
        local_calibrated=0.045,
        matched_photo_id=uuid4(),
        matched_photo_side="left",
        photo_url=f"/api/v1/individuals/{turtle_id}/photos/left",
        last_seen_date=datetime(2026, 8, 10, 7, 0, tzinfo=UTC),
        last_seen_location="Kuta beach",
        current_health_status=HealthStatus.SCARRED,
        above_threshold=True,
    )


def _match_result(candidates: list[MatchCandidateOut] | None = None) -> MatchResultOut:
    return MatchResultOut(
        method="cal_shortlist",
        query=MatchQueryOut(side=TurtleSide.LEFT, flipped=False),
        candidates=candidates if candidates is not None else [_candidate()],
        gallery_size=120,
        shortlist_size=48,
        match_state=MatchState.LIKELY_MATCH,
        has_match=True,
    )


def test_match_returns_503_when_ml_models_not_loaded(client):
    jpeg = make_jpeg_bytes()
    response = client.post(
        "/api/v1/match",
        params={"side": "left"},
        files={"file": ("query.jpg", jpeg, "image/jpeg")},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "ML models not loaded"


def test_match_pair_returns_503_when_ml_models_not_loaded(client):
    jpeg = make_jpeg_bytes()
    response = client.post(
        "/api/v1/match/pair",
        params={"side_a": "left", "side_b": "right"},
        files={
            "file_a": ("left.jpg", jpeg, "image/jpeg"),
            "file_b": ("right.jpg", jpeg, "image/jpeg"),
        },
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "ML models not loaded"


def test_match_rejects_invalid_image(client):
    app.dependency_overrides[get_match_service] = lambda: MagicMock()
    try:
        response = client.post(
            "/api/v1/match",
            params={"side": "left"},
            files={"file": ("query.txt", b"not-an-image", "text/plain")},
        )
    finally:
        app.dependency_overrides.pop(get_match_service, None)
    assert response.status_code == 422
    assert "Unsupported image type" in response.json()["detail"]


def test_match_returns_relative_photo_urls(client):
    result = _match_result()
    service = MagicMock()
    service.match_query_photo.return_value = result
    app.dependency_overrides[get_match_service] = lambda: service
    try:
        response = client.post(
            "/api/v1/match",
            params={"side": "left", "limit": 3},
            files={"file": ("query.jpg", make_jpeg_bytes(), "image/jpeg")},
        )
    finally:
        app.dependency_overrides.pop(get_match_service, None)

    assert response.status_code == 200
    body = response.json()
    photo_url = body["candidates"][0]["photo_url"]
    assert photo_url.startswith("/api/v1/individuals/")
    assert photo_url.endswith("/photos/left")
    assert body["match_state"] == "likely_match"
    assert body["has_match"] is True
    service.match_query_photo.assert_called_once()


def test_match_empty_gallery_returns_409(client):
    service = MagicMock()
    service.match_query_photo.side_effect = EmptyGalleryError()
    app.dependency_overrides[get_match_service] = lambda: service
    try:
        response = client.post(
            "/api/v1/match",
            params={"side": "left"},
            files={"file": ("query.jpg", make_jpeg_bytes(), "image/jpeg")},
        )
    finally:
        app.dependency_overrides.pop(get_match_service, None)

    assert response.status_code == 409
    assert response.json()["detail"] == "Gallery is empty; index photos first"


def test_match_missing_calibrators_returns_503(client):
    service = MagicMock()
    service.match_query_photo.side_effect = CalibratorNotConfiguredError(
        "Calibrators missing in .data/models/calibrators/miewid"
    )
    app.dependency_overrides[get_match_service] = lambda: service
    try:
        response = client.post(
            "/api/v1/match",
            params={"side": "left"},
            files={"file": ("query.jpg", make_jpeg_bytes(), "image/jpeg")},
        )
    finally:
        app.dependency_overrides.pop(get_match_service, None)

    assert response.status_code == 503
    assert "Calibrators missing" in response.json()["detail"]


def test_match_pair_returns_merged_candidates_with_relative_photo_urls(client):
    turtle_id = uuid4()
    photo_a = _match_result([_candidate(turtle_id)])
    photo_b = photo_a.model_copy(
        update={"query": MatchQueryOut(side=TurtleSide.RIGHT, flipped=False)}
    )
    pair = DualMatchResultOut(
        method="cal_shortlist_pair",
        photo_a=photo_a,
        photo_b=photo_b,
        agreed=True,
        individual_id=turtle_id,
        name="Song",
        species="green",
        confidence=0.95,
        confidence_percent=95,
        match_state=MatchState.LIKELY_MATCH,
        has_match=True,
        candidates=[
            PairedCandidateOut(
                individual_id=turtle_id,
                name="Song",
                species="green",
                profile_code="000001",
                rank=1,
                merge_rank_score=1.0,
                confidence=0.80,
                confidence_percent=80,
                agreed=True,
                left=SideEvidenceOut(rank=1, fused_score=0.044, confidence=0.80, confidence_percent=80),
                right=SideEvidenceOut(rank=1, fused_score=0.041, confidence=0.75, confidence_percent=75),
                photos={
                    "left": PhotoRefOut(
                        url=f"/api/v1/individuals/{turtle_id}/photos/left",
                        capture_date=datetime(2026, 8, 1, tzinfo=UTC),
                    ),
                    "right": PhotoRefOut(
                        url=f"/api/v1/individuals/{turtle_id}/photos/right",
                        capture_date=datetime(2026, 8, 1, tzinfo=UTC),
                    ),
                },
                last_seen_date=datetime(2026, 8, 10, 7, 0, tzinfo=UTC),
                last_seen_location="Kuta beach",
                current_health_status=HealthStatus.SCARRED,
            )
        ],
    )
    service = MagicMock()
    service.match_query_photo_pair.return_value = pair
    app.dependency_overrides[get_match_service] = lambda: service
    try:
        response = client.post(
            "/api/v1/match/pair",
            params={"side_a": "left", "side_b": "right", "limit": 3},
            files={
                "file_a": ("left.jpg", make_jpeg_bytes(), "image/jpeg"),
                "file_b": ("right.jpg", make_jpeg_bytes(), "image/jpeg"),
            },
        )
    finally:
        app.dependency_overrides.pop(get_match_service, None)

    assert response.status_code == 200
    body = response.json()
    assert body["match_state"] == "likely_match"
    left_url = body["candidates"][0]["photos"]["left"]["url"]
    assert left_url.startswith("/api/v1/individuals/")
    assert left_url.endswith("/photos/left")
    service.match_query_photo_pair.assert_called_once()


def test_overlay_annotations_returns_normalized_json(client):
    candidate_id = uuid4()
    service = MagicMock()
    service.overlay_annotations_query_candidate.return_value = OverlayAnnotationsOut(
        side=TurtleSide.LEFT,
        candidate_individual_id=candidate_id,
        candidate_side=TurtleSide.LEFT,
        annotations=[],
    )
    app.dependency_overrides[get_match_service] = lambda: service
    try:
        response = client.post(
            "/api/v1/match/overlay/annotations",
            params={
                "side": "left",
                "candidate_individual_id": str(candidate_id),
                "candidate_side": "left",
                "max_threads": 80,
            },
            files={"file": ("query.jpg", make_jpeg_bytes(), "image/jpeg")},
        )
    finally:
        app.dependency_overrides.pop(get_match_service, None)

    assert response.status_code == 200
    assert response.json()["version"] == 1
    assert response.json()["annotations"] == []
    service.overlay_annotations_query_candidate.assert_called_once()
