"""HTTP client helpers for the local test UI."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import httpx


SPECIES = [
    "hawksbill",
    "green",
    "loggerhead",
    "leatherback",
    "olive_ridley",
    "unknown",
]
SEX = ["female", "male", "unknown"]
SIDES = ["left", "right"]


class ApiClient:
    def __init__(self, base_url: str, *, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def health(self) -> dict[str, Any]:
        r = self._client.get("/health")
        r.raise_for_status()
        return r.json()

    def models_status(self) -> dict[str, Any]:
        r = self._client.get("/api/v1/models/status")
        if r.status_code == 503:
            return r.json()
        r.raise_for_status()
        return r.json()

    def list_individuals(self, *, species: str | None = None, q: str | None = None) -> dict[str, Any]:
        params: dict[str, str] = {}
        if species:
            params["species"] = species
        if q:
            params["q"] = q
        r = self._client.get("/api/v1/individuals", params=params)
        r.raise_for_status()
        return r.json()

    def get_individual(self, individual_id: UUID) -> dict[str, Any]:
        r = self._client.get(f"/api/v1/individuals/{individual_id}")
        r.raise_for_status()
        return r.json()

    def create_individual(
        self,
        *,
        name: str,
        species: str,
        sex: str,
        individual_id: UUID | None = None,
    ) -> dict[str, Any]:
        payload = {
            "id": str(individual_id or uuid4()),
            "name": name,
            "species": species,
            "sex": sex,
        }
        r = self._client.post("/api/v1/individuals", json=payload)
        r.raise_for_status()
        return r.json()

    def upload_photo(
        self,
        individual_id: UUID,
        side: str,
        *,
        filename: str,
        content: bytes,
        content_type: str,
    ) -> dict[str, Any]:
        r = self._client.put(
            f"/api/v1/individuals/{individual_id}/photos/{side}",
            files={"file": (filename, content, content_type)},
        )
        r.raise_for_status()
        return r.json()

    def fetch_photo(self, individual_id: UUID, side: str) -> tuple[bytes, str] | None:
        r = self._client.get(f"/api/v1/individuals/{individual_id}/photos/{side}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.content, r.headers.get("content-type", "image/jpeg")

    def delete_individual(self, individual_id: UUID) -> None:
        r = self._client.delete(f"/api/v1/individuals/{individual_id}")
        r.raise_for_status()

    def match_photo(
        self,
        *,
        side: str,
        content: bytes,
        filename: str,
        content_type: str,
        limit: int,
    ) -> dict[str, Any]:
        r = self._client.post(
            "/api/v1/match",
            params={"side": side, "limit": limit},
            files={"file": (filename, content, content_type)},
        )
        if r.status_code >= 400:
            detail = r.json().get("detail", r.text)
            raise httpx.HTTPStatusError(
                f"{r.status_code}: {detail}",
                request=r.request,
                response=r,
            )
        return r.json()

    def match_overlay(
        self,
        *,
        side: str,
        candidate_individual_id: UUID,
        candidate_side: str,
        content: bytes,
        filename: str,
        content_type: str,
        max_threads: int = 80,
    ) -> bytes:
        r = self._client.post(
            "/api/v1/match/overlay",
            params={
                "side": side,
                "candidate_individual_id": str(candidate_individual_id),
                "candidate_side": candidate_side,
                "max_threads": str(max_threads),
            },
            files={"file": (filename, content, content_type)},
        )
        r.raise_for_status()
        return r.content

    def match_photo_pair(
        self,
        *,
        side_a: str,
        side_b: str,
        content_a: bytes,
        filename_a: str,
        content_type_a: str,
        content_b: bytes,
        filename_b: str,
        content_type_b: str,
        limit: int,
    ) -> dict[str, Any]:
        r = self._client.post(
            "/api/v1/match/pair",
            params={"side_a": side_a, "side_b": side_b, "limit": limit},
            files={
                "file_a": (filename_a, content_a, content_type_a),
                "file_b": (filename_b, content_b, content_type_b),
            },
        )
        if r.status_code >= 400:
            detail = r.json().get("detail", r.text)
            raise httpx.HTTPStatusError(
                f"{r.status_code}: {detail}",
                request=r.request,
                response=r,
            )
        return r.json()

    def compare_photos(
        self,
        *,
        query_individual_id: UUID,
        query_side: str,
        candidate_individual_id: UUID,
        candidate_side: str,
    ) -> dict[str, Any]:
        payload = {
            "query_individual_id": str(query_individual_id),
            "query_side": query_side,
            "candidate_individual_id": str(candidate_individual_id),
            "candidate_side": candidate_side,
        }
        r = self._client.post("/api/v1/match/compare", json=payload)
        r.raise_for_status()
        return r.json()

    def create_log(self, payload: dict[str, Any]) -> dict[str, Any]:
        r = self._client.post("/api/v1/logs", json=payload)
        r.raise_for_status()
        return r.json()

    def patch_log(self, log_id: UUID, payload: dict[str, Any]) -> dict[str, Any]:
        r = self._client.patch(f"/api/v1/logs/{log_id}", json=payload)
        r.raise_for_status()
        return r.json()
