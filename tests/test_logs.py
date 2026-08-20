from uuid import uuid4

from tests.conftest import make_jpeg_bytes, sample_individual_payload


def sample_log_payload(**overrides):
    payload = {
        "id": str(uuid4()),
        "turtle_id": None,
        "timestamp": "2026-08-17T09:00:00+00:00",
        "place_name": "Kuta beach",
        "status_kind": "sighting",
    }
    payload.update(overrides)
    return payload


def create_turtle(client, **overrides):
    payload = sample_individual_payload(**overrides)
    response = client.post("/api/v1/individuals", json=payload)
    assert response.status_code == 201, response.text
    return payload, response.json()


def test_create_unidentified_log(client):
    payload = sample_log_payload()
    response = client.post("/api/v1/logs", json=payload)
    assert response.status_code == 201
    body = response.json()
    assert body["id"] == payload["id"]
    assert body["turtle_id"] is None
    assert body["place_name"] == "Kuta beach"
    assert body["status_kind"] == "sighting"
    assert body["timestamp"].startswith("2026-08-17")
    assert "meta_created_at" in body
    assert "meta_edited_at" in body


def test_create_log_for_existing_turtle(client):
    turtle, _ = create_turtle(client)
    payload = sample_log_payload(turtle_id=turtle["id"], curved_carapace_length=70, weight=60)
    response = client.post("/api/v1/logs", json=payload)
    assert response.status_code == 201
    assert response.json()["turtle_id"] == turtle["id"]
    assert response.json()["curved_carapace_length"] == 70


def test_create_log_unknown_turtle_returns_404(client):
    payload = sample_log_payload(turtle_id=str(uuid4()))
    response = client.post("/api/v1/logs", json=payload)
    assert response.status_code == 404


def test_duplicate_log_id_returns_409(client):
    payload = sample_log_payload()
    assert client.post("/api/v1/logs", json=payload).status_code == 201
    assert client.post("/api/v1/logs", json=payload).status_code == 409


def test_create_rejects_negative_measurements(client):
    payload = sample_log_payload(weight=-1)
    assert client.post("/api/v1/logs", json=payload).status_code == 422


def test_create_rejects_nesting_payload_on_sighting(client):
    payload = sample_log_payload(status_kind="sighting", total_eggs=80)
    response = client.post("/api/v1/logs", json=payload)
    assert response.status_code == 422


def test_get_and_patch_assign_turtle(client):
    turtle, _ = create_turtle(client)
    payload = sample_log_payload()
    created = client.post("/api/v1/logs", json=payload).json()
    patched = client.patch(
        f"/api/v1/logs/{created['id']}",
        json={"turtle_id": turtle["id"], "notes": "confirmed"},
    )
    assert patched.status_code == 200
    assert patched.json()["turtle_id"] == turtle["id"]
    assert patched.json()["notes"] == "confirmed"
    fetched = client.get(f"/api/v1/logs/{created['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["turtle_id"] == turtle["id"]


def test_patch_confirm_records_identification_method(client):
    turtle, _ = create_turtle(client)
    created = client.post("/api/v1/logs", json=sample_log_payload()).json()
    assert created["identification_method"] is None
    assert created["match_confidence"] is None
    patched = client.patch(
        f"/api/v1/logs/{created['id']}",
        json={
            "turtle_id": turtle["id"],
            "identification_method": "photo_match",
            "match_confidence": 0.8,
        },
    )
    assert patched.status_code == 200
    body = patched.json()
    assert body["identification_method"] == "photo_match"
    assert body["match_confidence"] == 0.8


def test_new_individual_confirm_requires_both_identity_photos(client):
    turtle, _ = create_turtle(client)
    created = client.post("/api/v1/logs", json=sample_log_payload()).json()
    patched = client.patch(
        f"/api/v1/logs/{created['id']}",
        json={"turtle_id": turtle["id"], "identification_method": "new_individual"},
    )
    assert patched.status_code == 422
    assert "both left and right" in patched.json()["detail"]


def test_new_individual_confirm_uses_new_individual_method(client):
    turtle, _ = create_turtle(client)
    jpeg = make_jpeg_bytes()
    assert client.put(
        f"/api/v1/individuals/{turtle['id']}/photos/left",
        files={"file": ("left.jpg", jpeg, "image/jpeg")},
    ).status_code == 200
    assert client.put(
        f"/api/v1/individuals/{turtle['id']}/photos/right",
        files={"file": ("right.jpg", jpeg, "image/jpeg")},
    ).status_code == 200
    created = client.post("/api/v1/logs", json=sample_log_payload()).json()
    patched = client.patch(
        f"/api/v1/logs/{created['id']}",
        json={"turtle_id": turtle["id"], "identification_method": "new_individual"},
    )
    assert patched.status_code == 200
    assert patched.json()["identification_method"] == "new_individual"
    assert patched.json()["match_confidence"] is None


def test_identification_method_rejects_unknown_value(client):
    created = client.post("/api/v1/logs", json=sample_log_payload()).json()
    patched = client.patch(
        f"/api/v1/logs/{created['id']}",
        json={"identification_method": "auto_assign"},
    )
    assert patched.status_code == 422


def test_soft_delete_hides_log(client):
    payload = sample_log_payload()
    created = client.post("/api/v1/logs", json=payload).json()
    assert client.delete(f"/api/v1/logs/{created['id']}").status_code == 204
    assert client.get(f"/api/v1/logs/{created['id']}").status_code == 404


def test_timeline_is_newest_first_and_paginated(client):
    turtle, _ = create_turtle(client)
    older = sample_log_payload(
        turtle_id=turtle["id"],
        timestamp="2025-01-01T00:00:00+00:00",
        place_name="Old beach",
    )
    newer = sample_log_payload(
        turtle_id=turtle["id"],
        timestamp="2026-08-17T00:00:00+00:00",
        place_name="Kuta beach",
    )
    client.post("/api/v1/logs", json=older)
    client.post("/api/v1/logs", json=newer)
    response = client.get(f"/api/v1/individuals/{turtle['id']}/logs", params={"limit": 1, "offset": 0})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert body["items"][0]["place_name"] == "Kuta beach"
    page_two = client.get(
        f"/api/v1/individuals/{turtle['id']}/logs",
        params={"limit": 1, "offset": 1},
    )
    assert page_two.json()["items"][0]["place_name"] == "Old beach"


def test_global_log_list_excludes_pending_and_filters_coordinates(client):
    turtle, _ = create_turtle(client)
    client.post("/api/v1/logs", json=sample_log_payload())
    mapped = sample_log_payload(
        turtle_id=turtle["id"],
        latitude=-8.718,
        longitude=115.169,
        place_name="Kuta beach",
    )
    unnamed = sample_log_payload(
        turtle_id=turtle["id"],
        place_name="Sanur",
    )
    client.post("/api/v1/logs", json=mapped)
    client.post("/api/v1/logs", json=unnamed)

    identified = client.get("/api/v1/logs", params={"identified_only": True, "limit": 50})
    assert identified.status_code == 200
    body = identified.json()
    assert body["total"] == 2
    assert all(item["turtle_id"] == turtle["id"] for item in body["items"])

    with_coords = client.get(
        "/api/v1/logs",
        params={"identified_only": True, "has_coordinates": True},
    )
    assert with_coords.status_code == 200
    assert with_coords.json()["total"] == 1
    assert with_coords.json()["items"][0]["place_name"] == "Kuta beach"

    pending_included = client.get("/api/v1/logs", params={"identified_only": False})
    assert pending_included.json()["total"] == 3


def test_profile_summary_derives_last_seen_and_measurements(client):
    turtle, created = create_turtle(client)
    assert created["total_sightings"] == 0
    assert created["last_seen_date"] is None
    assert created["latest_measurements"] is None
    client.post(
        "/api/v1/logs",
        json=sample_log_payload(
            turtle_id=turtle["id"],
            timestamp="2026-08-01T00:00:00+00:00",
            place_name="Sanur",
            curved_carapace_length=68,
        ),
    )
    client.post(
        "/api/v1/logs",
        json=sample_log_payload(
            turtle_id=turtle["id"],
            timestamp="2026-08-17T00:00:00+00:00",
            place_name="Kuta beach",
            weight=60,
        ),
    )
    body = client.get(f"/api/v1/individuals/{turtle['id']}").json()
    assert body["total_sightings"] == 2
    assert body["last_seen_location"] == "Kuta beach"
    assert body["last_seen_date"].startswith("2026-08-17")
    assert body["latest_measurements"]["weight"] == 60
    assert body["latest_measurements"]["curved_carapace_length"] is None


def test_log_photo_upload_links_marking_id(client):
    turtle, _ = create_turtle(client)
    log = client.post(
        "/api/v1/logs",
        json=sample_log_payload(turtle_id=turtle["id"], body_condition="injured"),
    ).json()
    marking_id = str(uuid4())
    created = client.post(
        f"/api/v1/logs/{log['id']}/markings",
        json={
            "id": marking_id,
            "region": "front_flipper_left",
            "kind": "wound",
            "severity": "moderate",
        },
    )
    assert created.status_code == 201
    photo_id = str(uuid4())
    upload = client.put(
        f"/api/v1/logs/{log['id']}/photos/{photo_id}",
        params={"marking_id": marking_id},
        files={"file": ("wound.jpg", make_jpeg_bytes(), "image/jpeg")},
    )
    assert upload.status_code == 200
    body = upload.json()
    assert body["id"] == photo_id
    assert body["marking_id"] == marking_id
    assert body["url"] == f"/api/v1/logs/{log['id']}/photos/{photo_id}"
    detail = client.get(f"/api/v1/logs/{log['id']}").json()
    assert detail["photos"][0]["marking_id"] == marking_id


def test_log_photo_upload_get_delete(client):
    payload = sample_log_payload()
    log = client.post("/api/v1/logs", json=payload).json()
    photo_id = str(uuid4())
    jpeg = make_jpeg_bytes()
    upload = client.put(
        f"/api/v1/logs/{log['id']}/photos/{photo_id}",
        files={"file": ("note.jpg", jpeg, "image/jpeg")},
    )
    assert upload.status_code == 200
    assert upload.json()["id"] == photo_id
    fetched = client.get(f"/api/v1/logs/{log['id']}/photos/{photo_id}")
    assert fetched.status_code == 200
    assert fetched.content == jpeg
    assert client.delete(f"/api/v1/logs/{log['id']}/photos/{photo_id}").status_code == 204
    assert client.get(f"/api/v1/logs/{log['id']}/photos/{photo_id}").status_code == 404


def test_body_marking_crud_and_health_snapshot(client):
    turtle, _ = create_turtle(client)
    log = client.post(
        "/api/v1/logs",
        json=sample_log_payload(
            turtle_id=turtle["id"],
            body_condition="injured",
            body_condition_notes="the flipper kepotong",
        ),
    ).json()
    profile = client.get(f"/api/v1/individuals/{turtle['id']}").json()
    assert profile["current_health_status"] == "injured"
    marking_id = str(uuid4())
    created = client.post(
        f"/api/v1/logs/{log['id']}/markings",
        json={
            "id": marking_id,
            "region": "front_flipper_left",
            "kind": "missing_limb",
            "severity": "severe",
            "notes": "the flipper kepotong",
        },
    )
    assert created.status_code == 201
    assert created.json()["is_permanent"] is True
    patched = client.patch(
        f"/api/v1/logs/{log['id']}/markings/{marking_id}",
        json={"severity": "moderate"},
    )
    assert patched.json()["severity"] == "moderate"
    assert client.delete(f"/api/v1/logs/{log['id']}/markings/{marking_id}").status_code == 204
    detail = client.get(f"/api/v1/logs/{log['id']}").json()
    assert detail["markings"] == []


def test_create_individual_accepts_first_seen_date_and_rejects_bad_code(client):
    payload = sample_individual_payload(first_seen_date="2025-03-01T00:00:00+00:00")
    body = client.post("/api/v1/individuals", json=payload).json()
    assert body["first_seen_date"].startswith("2025-03-01")
    bad = sample_individual_payload(profile_code="12ab")
    assert client.post("/api/v1/individuals", json=bad).status_code == 422


def test_duplicate_profile_code_returns_409(client):
    first = sample_individual_payload(profile_code="543321")
    second = sample_individual_payload(profile_code="543321")
    assert client.post("/api/v1/individuals", json=first).status_code == 201
    assert client.post("/api/v1/individuals", json=second).status_code == 409
