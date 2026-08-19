from uuid import uuid4

from tests.conftest import make_jpeg_bytes, sample_individual_payload


def test_create_individual(client):
    payload = sample_individual_payload()
    response = client.post("/api/v1/individuals", json=payload)
    assert response.status_code == 201
    body = response.json()
    assert body["id"] == payload["id"]
    assert body["name"] == "Turtle #001"
    assert body["species"] == "green"
    assert body["sex"] == "unknown"
    assert body["photos"]["left"] is None
    assert body["photos"]["right"] is None
    assert "meta_created_at" in body
    assert "meta_edited_at" in body
    assert "first_seen_date" in body


def test_create_rejects_log_fields(client):
    payload = sample_individual_payload(behavior="resting", notes="note")
    response = client.post("/api/v1/individuals", json=payload)
    assert response.status_code == 422


def test_create_rejects_location_fields(client):
    payload = sample_individual_payload(
        place_name="Kuta beach",
        latitude=-8.7,
        longitude=115.17,
    )
    response = client.post("/api/v1/individuals", json=payload)
    assert response.status_code == 422


def test_duplicate_id_returns_409(client):
    payload = sample_individual_payload()
    assert client.post("/api/v1/individuals", json=payload).status_code == 201
    response = client.post("/api/v1/individuals", json=payload)
    assert response.status_code == 409


def test_get_individual(client):
    payload = sample_individual_payload()
    client.post("/api/v1/individuals", json=payload)
    response = client.get(f"/api/v1/individuals/{payload['id']}")
    assert response.status_code == 200
    assert response.json()["name"] == "Turtle #001"


def test_get_missing_returns_404(client):
    response = client.get(f"/api/v1/individuals/{uuid4()}")
    assert response.status_code == 404


def test_list_individuals_with_species_filter(client):
    green = sample_individual_payload(name="Green One", species="green")
    hawksbill = sample_individual_payload(name="Hawks One", species="hawksbill")
    client.post("/api/v1/individuals", json=green)
    client.post("/api/v1/individuals", json=hawksbill)

    response = client.get("/api/v1/individuals", params={"species": "green"})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["items"][0]["species"] == "green"


def test_list_rejects_invalid_species(client):
    response = client.get("/api/v1/individuals", params={"species": "Green"})
    assert response.status_code == 422


def test_list_search_q_matches_name_substring_only(client):
    named = sample_individual_payload(name="Song")
    other = sample_individual_payload(name="Idefix")
    client.post("/api/v1/individuals", json=named)
    client.post("/api/v1/individuals", json=other)

    by_name = client.get("/api/v1/individuals", params={"q": "son"})
    assert by_name.status_code == 200
    names = [item["name"] for item in by_name.json()["items"]]
    assert names == ["Song"]

    by_place = client.get("/api/v1/individuals", params={"q": "Kuta"})
    assert by_place.status_code == 200
    assert by_place.json()["total"] == 0
    assert by_place.json()["items"] == []


def test_patch_individual(client):
    payload = sample_individual_payload()
    client.post("/api/v1/individuals", json=payload)
    response = client.patch(
        f"/api/v1/individuals/{payload['id']}",
        json={"name": "Turtle #002", "species": "hawksbill"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "Turtle #002"
    assert body["species"] == "hawksbill"


def test_delete_individual(client):
    payload = sample_individual_payload()
    client.post("/api/v1/individuals", json=payload)
    delete_response = client.delete(f"/api/v1/individuals/{payload['id']}")
    assert delete_response.status_code == 204
    assert client.get(f"/api/v1/individuals/{payload['id']}").status_code == 404


def test_upload_and_get_photo(client):
    payload = sample_individual_payload()
    client.post("/api/v1/individuals", json=payload)
    jpeg = make_jpeg_bytes()
    upload = client.put(
        f"/api/v1/individuals/{payload['id']}/photos/left",
        files={"file": ("left.jpg", jpeg, "image/jpeg")},
    )
    assert upload.status_code == 200
    assert upload.json()["url"].endswith("/photos/left")

    get_photo = client.get(f"/api/v1/individuals/{payload['id']}/photos/left")
    assert get_photo.status_code == 200
    assert get_photo.headers["content-type"] == "image/jpeg"
    assert get_photo.content == jpeg


def test_replace_photo(client):
    payload = sample_individual_payload()
    client.post("/api/v1/individuals", json=payload)
    first = make_jpeg_bytes()
    second = make_jpeg_bytes()
    client.put(
        f"/api/v1/individuals/{payload['id']}/photos/right",
        files={"file": ("right.jpg", first, "image/jpeg")},
    )
    client.put(
        f"/api/v1/individuals/{payload['id']}/photos/right",
        files={"file": ("right.jpg", second, "image/jpeg")},
    )
    response = client.get(f"/api/v1/individuals/{payload['id']}/photos/right")
    assert response.status_code == 200
    assert len(response.content) == len(second)


def test_delete_photo(client):
    payload = sample_individual_payload()
    client.post("/api/v1/individuals", json=payload)
    jpeg = make_jpeg_bytes()
    client.put(
        f"/api/v1/individuals/{payload['id']}/photos/left",
        files={"file": ("left.jpg", jpeg, "image/jpeg")},
    )
    delete_response = client.delete(f"/api/v1/individuals/{payload['id']}/photos/left")
    assert delete_response.status_code == 204
    assert client.get(f"/api/v1/individuals/{payload['id']}/photos/left").status_code == 404


def test_upload_rejects_non_image(client):
    payload = sample_individual_payload()
    client.post("/api/v1/individuals", json=payload)
    response = client.put(
        f"/api/v1/individuals/{payload['id']}/photos/left",
        files={"file": ("left.txt", b"not-an-image", "text/plain")},
    )
    assert response.status_code == 422
