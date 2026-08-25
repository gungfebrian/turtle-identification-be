# Individuals API

Turtle identity records (`sea_turtle_profile`) and left/right identity photos
(`turtle_photo`). Per-encounter fields — **behavior**, **notes**, **timestamp**,
**location**, **measurements**, **body condition** — belong on logs (`turtle_log`),
not on individuals. See [data-model.md](./data-model.md) and [logs.md](./logs.md).

**Save flow (New Individual screen):** several JSON + photo PUT calls, not one
multipart mega-endpoint. Full sequence: [logs.md — New Individual client transaction](./logs.md#new-individual-client-transaction).

1. `POST /api/v1/individuals` — name, species, sex, six-digit `profile_code`, optional `first_seen_date` and `current_health_status`.
2. `PUT /api/v1/individuals/{id}/photos/left` and/or `.../right` — identity fingerprints (matching gallery).
3. First `turtle_log` via `POST /api/v1/logs` (cold start) or `PATCH /api/v1/logs/{pending_id}` (from matching).
4. Markings and extra photos on that log.

Photo uploads are idempotent; safe to retry. `Turtle #001` is `name`, not `profile_code`.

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
| `name` | string | yes | min length 1 | e.g. `Turtle #001` — display name, not the code |
| `species` | string | yes | See `TurtleSpecies` | Canonical lowercase string |
| `sex` | string | no | See `TurtleSex` | Defaults to `unknown` |
| `profile_code` | string | yes | exactly six digits | Client-generated; duplicate → `409` |
| `current_health_status` | string | no | `unknown`, `healthy`, `scarred`, `injured` | Snapshot for list/match badges; default `unknown` |
| `first_seen_date` | datetime | no | | Form “First Recorded”. Default server `now` when omitted. The first log `timestamp` must use the same value. |

Extra fields (`behavior`, `notes`, `place_name`, `latitude`, `longitude`, `meta_*`)
are rejected with `422`.

Example request:

```json
{
  "id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "name": "Turtle #001",
  "species": "green",
  "sex": "unknown",
  "profile_code": "000001",
  "current_health_status": "unknown",
  "first_seen_date": "2026-08-14T08:30:00Z"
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
  "profile_code": "000001",
  "current_health_status": "unknown",
  "first_seen_date": "2026-08-14T08:30:00Z",
  "last_seen_date": null,
  "last_seen_location": null,
  "total_sightings": 0,
  "latest_measurements": null,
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
| 409 | Duplicate `profile_code` | `{"detail": "Profile code already exists"}` |
| 422 | Validation error (invalid species, `profile_code` not six digits, extra fields) | `{"detail": [...]}` |

**Idempotency & side effects:** Not idempotent on `id` — duplicate UUID returns 409.
Does not compute embeddings yet.

**Frontend integration notes:** Map the Species dropdown to canonical `TurtleSpecies`
values (`green`, not `"Green turtle"`). Do not send Behavior, Notes, or measurements
on this endpoint. Health badges on cards use `current_health_status` (a profile
snapshot), not historical log `body_condition`. After the first log with
`body_condition` is saved, GET this profile again to see the updated snapshot.
A turtle with no logs returns `last_seen_date: null`, `total_sightings: 0`,
`latest_measurements: null`. Photo `url` values are relative paths — prefix the
API origin.

---

## GET /api/v1/individuals

**Summary:** List individuals with optional search, species/condition filters, and sort.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `q` | string | no | Case-insensitive substring match on `name` or `profile_code`. |
| `species` | string | no | One or more repeated `TurtleSpecies` values |
| `condition` | string | no | Profile snapshot: `unknown`, `healthy`, `scarred`, `injured` |
| `sort` | string | no | `name` (default) or `last_seen_desc` |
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
      "profile_code": "000001",
      "current_health_status": "unknown",
      "first_seen_date": "2026-08-14T08:30:00Z",
      "last_seen_date": null,
      "last_seen_location": null,
      "total_sightings": 0,
      "latest_measurements": null,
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

Soft-deleted individuals are excluded. `q` matches `name` only; location search is not implemented.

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

Same shape as create. Derived fields:

| Field | Meaning |
|-------|---------|
| `last_seen_date` / `last_seen_location` | Newest non-deleted log `timestamp` / `place_name`, or `null` |
| `total_sightings` | Count of non-deleted logs |
| `latest_measurements` | Newest log that has at least one of CCL / CCW / weight; includes `log_id` and `timestamp`. Nullables are preserved. |

```json
{
  "id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "name": "Turtle #001",
  "species": "green",
  "sex": "unknown",
  "profile_code": "000001",
  "current_health_status": "scarred",
  "first_seen_date": "2026-08-14T08:30:00Z",
  "last_seen_date": "2026-08-17T09:00:00Z",
  "last_seen_location": "Kuta beach",
  "total_sightings": 2,
  "latest_measurements": {
    "curved_carapace_length": 72.5,
    "curved_carapace_width": null,
    "weight": 61.0,
    "log_id": "c0a1b2d3-e4f5-6789-abcd-ef1234567890",
    "timestamp": "2026-08-17T09:00:00Z"
  },
  "meta_created_at": "2026-08-14T08:30:00Z",
  "meta_edited_at": "2026-08-17T09:01:00Z",
  "photos": {
    "left": {
      "url": "/api/v1/individuals/a1b2c3d4-e5f6-7890-abcd-ef1234567890/photos/left",
      "capture_date": "2026-08-14T08:31:00Z"
    },
    "right": null
  }
}
```

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown or soft-deleted id | `{"detail": "Individual not found"}` |

---

## PATCH /api/v1/individuals/{id}

**Summary:** Partially update profile metadata (name, species, sex, code, health, first seen).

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
| `profile_code` | string | no | exactly six digits | Duplicate → `409` |
| `current_health_status` | string | no | `HealthStatus` | Snapshot; logs remain historical |
| `first_seen_date` | datetime | no | | |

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
| 409 | Duplicate `profile_code` | `{"detail": "Profile code already exists"}` |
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

## GET /api/v1/individuals/{id}/logs

Paginated encounter timeline. Documented in [logs.md](./logs.md#get-apiv1individualsindividual_idlogs).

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

**`HealthStatus`:** `unknown`, `healthy`, `scarred`, `injured` — profile snapshot for badges, not a match score and not historical body-condition assessments.
