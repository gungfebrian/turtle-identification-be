from tests.conftest import sample_individual_payload
from tests.test_logs import sample_log_payload


def test_dashboard_summary_and_map_join(client):
    turtle = sample_individual_payload(name="Map Turtle", species="green")
    assert client.post("/api/v1/individuals", json=turtle).status_code == 201
    log = sample_log_payload(
        turtle_id=turtle["id"],
        timestamp="2026-08-17T09:00:00+00:00",
        latitude=-8.7,
        longitude=115.1,
    )
    assert client.post("/api/v1/logs", json=log).status_code == 201

    summary = client.get(
        "/api/v1/dashboard/summary",
        params={"since": "2026-08-01T00:00:00+00:00", "until": "2026-08-31T00:00:00+00:00"},
    )
    assert summary.status_code == 200
    assert summary.json()["months"][0]["sightings"] == 1
    assert summary.json()["species"][0]["species"] == "green"

    mapped = client.get(
        "/api/v1/dashboard/map/sightings",
        params={"species": "green", "condition": "unknown"},
    )
    assert mapped.status_code == 200
    assert mapped.json()["items"][0]["name"] == "Map Turtle"


def test_individual_export_uses_filters(client):
    payload = sample_individual_payload(name="Export Turtle", species="green")
    assert client.post("/api/v1/individuals", json=payload).status_code == 201
    response = client.get("/api/v1/exports/individuals.csv", params={"species": "green"})
    assert response.status_code == 200
    assert "Export Turtle" in response.text
    assert "text/csv" in response.headers["content-type"]


def test_individual_export_supports_modal_formats_and_fields(client):
    payload = sample_individual_payload(name="Format Turtle", species="green")
    assert client.post("/api/v1/individuals", json=payload).status_code == 201
    log = sample_log_payload(
        turtle_id=payload["id"],
        timestamp="2026-08-17T09:00:00+00:00",
        latitude=-8.7,
        longitude=115.1,
        curved_carapace_length=70,
    )
    assert client.post("/api/v1/logs", json=log).status_code == 201
    params = {
        "scope": "all",
        "range": "30d",
        "fields": "profile,measurements,coordinates",
    }
    xlsx = client.get("/api/v1/exports/individuals", params={**params, "format": "xlsx"})
    assert xlsx.status_code == 200
    assert xlsx.headers["content-type"].startswith("application/vnd.openxmlformats")
    assert xlsx.content[:2] == b"PK"

    pdf = client.get("/api/v1/exports/individuals", params={**params, "format": "pdf"})
    assert pdf.status_code == 200
    assert pdf.headers["content-type"].startswith("application/pdf")
    assert pdf.content.startswith(b"%PDF-")


def test_favorites_are_scoped_by_caller(client):
    payload = sample_individual_payload(name="Favorite Turtle")
    assert client.post("/api/v1/individuals", json=payload).status_code == 201
    user = "11111111-1111-1111-1111-111111111111"
    other = "22222222-2222-2222-2222-222222222222"
    added = client.put(
        f"/api/v1/favorites/{payload['id']}", headers={"X-User-Id": user}
    )
    assert added.status_code == 204
    assert client.get("/api/v1/favorites", headers={"X-User-Id": user}).json()["total"] == 1
    assert client.get("/api/v1/favorites", headers={"X-User-Id": other}).json()["total"] == 0
