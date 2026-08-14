# Individuals API

Turtle identity records (`sea_turtle_profile`) and left/right identity photos
(`turtle_photo`). Per-encounter fields — **behavior**, **notes**, **timestamp**,
**location** — belong on logs (`turtle_log`), not on individuals. See
[data-model.md](./data-model.md).

**Save flow (New Individual screen):**

1. `POST /api/v1/individuals` — create profile (name, species, sex only).
2. `PUT /api/v1/individuals/{id}/photos/left` — upload left identity photo.
3. `PUT /api/v1/individuals/{id}/photos/right` — upload right identity photo.

Photo uploads are idempotent; safe to retry. Behavior and notes will be sent on log
create in a later slice.

---

## POST /api/v1/individuals

**Summary:** Create a new turtle individual with a client-generated UUID.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|

**Request body** (`IndividualCreate`)

| Field | Type | Required | Constraints | Notes |
|-------|------|----------|-------------|-------|
| `id` | UUID | yes | | Client-generated offline |
| `name` | string | yes | min length 1 | e.g. `Turtle #001` |
| `species` | string | yes | See `TurtleSpecies` | Canonical lowercase string |
| `sex` | string | no | See `TurtleSex` | Defaults to `unknown` |

Extra fields (`behavior`, `notes`, `place_name`, `latitude`, `longitude`, `meta_*`)
are rejected with `422`.

Example request:

```json
{
  "id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "name": "Turtle #001",
  "species": "green",
  "sex": "unknown"
}
```

**Response — success** (`201`, schema `IndividualOut`)

Example response:

```json
{
  "id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "name": "Turtle #001",
  "species": "green",
  "sex": "unknown",
  "first_seen_date": "2026-08-14T08:30:00Z",
  "meta_created_at": "2026-08-14T08:30:00Z",
  "meta_edited_at": "2026-08-14T08:30:00Z",
  "photos": {
    "left": null,
    "right": null
  }
}
```

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 409 | Duplicate `id` | `{"detail": "Individual already exists"}` |
| 422 | Validation error (invalid species, extra fields) | `{"detail": [...]}` |

**Idempotency & side effects:** Not idempotent on `id` — duplicate UUID returns 409.
Does not compute embeddings yet.

**Frontend integration notes:** Map the Species dropdown to canonical `TurtleSpecies`
values (`green`, not `"Green turtle"`). Do not send Behavior or Notes on this endpoint.

---

## GET /api/v1/individuals

**Summary:** List individuals with optional name search and species filter.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `q` | string | no | Case-insensitive substring match on `name` |
| `species` | string | no | One of `TurtleSpecies` values |
| `limit` | int | no | Default 50, max 200 |
| `offset` | int | no | Default 0 |

**Request body:** none

**Response — success** (`200`, schema `IndividualListOut`)

Example response:

```json
{
  "items": [
    {
      "id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
      "name": "Turtle #001",
      "species": "green",
      "sex": "unknown",
      "first_seen_date": "2026-08-14T08:30:00Z",
      "meta_created_at": "2026-08-14T08:30:00Z",
      "meta_edited_at": "2026-08-14T08:30:00Z",
      "photos": {
        "left": {
          "url": "/api/v1/individuals/a1b2c3d4-e5f6-7890-abcd-ef1234567890/photos/left",
          "capture_date": "2026-08-14T08:31:00Z"
        },
        "right": null
      }
    }
  ],
  "total": 1,
  "limit": 50,
  "offset": 0
}
```

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 422 | Invalid `species` query value | `{"detail": [...]}` |

Soft-deleted individuals are excluded.

---

## GET /api/v1/individuals/{id}

**Summary:** Get one individual by UUID.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `id` | UUID | yes | Path parameter |

**Request body:** none

**Response — success** (`200`, schema `IndividualOut`)

Same shape as create response.

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown or soft-deleted id | `{"detail": "Individual not found"}` |

---

## PATCH /api/v1/individuals/{id}

**Summary:** Partially update profile metadata (name, species, sex).

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `id` | UUID | yes | Path parameter; immutable |

**Request body** (`IndividualUpdate`)

| Field | Type | Required | Constraints | Notes |
|-------|------|----------|-------------|-------|
| `name` | string | no | min length 1 | |
| `species` | string | no | `TurtleSpecies` | |
| `sex` | string | no | `TurtleSex` | |

Example request:

```json
{
  "name": "Turtle #002",
  "species": "hawksbill"
}
```

**Response — success** (`200`, schema `IndividualOut`)

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown or soft-deleted id | `{"detail": "Individual not found"}` |
| 422 | Validation error | `{"detail": [...]}` |

---

## DELETE /api/v1/individuals/{id}

**Summary:** Soft-delete an individual (`meta_deleted_at` set).

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `id` | UUID | yes | Path parameter |

**Request body:** none

**Response — success** (`204`, no body)

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown or already deleted | `{"detail": "Individual not found"}` |

**Idempotency & side effects:** Does not delete photo files on disk.

---

## PUT /api/v1/individuals/{id}/photos/{side}

**Summary:** Upload or replace the left or right identity photo.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `id` | UUID | yes | Individual id |
| `side` | string | yes | `left` or `right` |

**Request body:** `multipart/form-data` with field `file` (JPEG, PNG, or WebP; max 10 MB)

**Response — success** (`200`, schema `PhotoRefOut`)

Example response:

```json
{
  "url": "/api/v1/individuals/a1b2c3d4-e5f6-7890-abcd-ef1234567890/photos/left",
  "capture_date": "2026-08-14T08:31:00Z"
}
```

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown individual | `{"detail": "Individual not found"}` |
| 413 | File too large | `{"detail": "Image exceeds maximum size"}` |
| 422 | Unsupported content type | `{"detail": "Unsupported image type; use JPEG, PNG, or WebP"}` |

**Idempotency & side effects:** Idempotent per side — retries overwrite the same side.
Replacing a photo deletes the previous file on disk.

---

## GET /api/v1/individuals/{id}/photos/{side}

**Summary:** Download the identity photo bytes for one side.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `id` | UUID | yes | Individual id |
| `side` | string | yes | `left` or `right` |

**Request body:** none

**Response — success** (`200`, raw image bytes with `Content-Type: image/jpeg` etc.)

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Individual or photo not found | `{"detail": "Photo not found"}` |

---

## DELETE /api/v1/individuals/{id}/photos/{side}

**Summary:** Remove one side's photo (DB row and file).

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `id` | UUID | yes | Individual id |
| `side` | string | yes | `left` or `right` |

**Request body:** none

**Response — success** (`204`, no body)

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Individual or photo not found | `{"detail": "Photo not found"}` |

---

## Enumerations

**`TurtleSpecies`:** `hawksbill`, `green`, `loggerhead`, `leatherback`, `olive_ridley`, `unknown`

**`TurtleSex`:** `male`, `female`, `unknown`

**`TurtleSide`:** `left`, `right`
