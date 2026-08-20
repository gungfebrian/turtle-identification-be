# Logs API

Encounter records (`turtle_log`), nested body markings (`body_marking`), and
encounter photos (`log_photo`). Identity fingerprints stay on
[`individuals.md`](./individuals.md) (`PUT /individuals/{id}/photos/{side}`).

A log with `turtle_id: null` is an **unidentified / pending** encounter. Matching
confirmation PATCHes that pending log with the chosen `turtle_id`. “Make a new
individual” creates the profile, uploads identity photos, then PATCHes the **same**
`log_id` so the sighting is not duplicated.

---

## POST /api/v1/logs

**Summary:** Create an encounter log. `turtle_id` may be omitted (pending unidentified).

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|

**Request body** (`LogCreate`)

| Field | Type | Required | Constraints | Notes |
|-------|------|----------|-------------|-------|
| `id` | UUID | yes | Client-generated | Duplicate id → `409` |
| `turtle_id` | UUID \| null | no | Must exist if set | `null` = pending unidentified |
| `timestamp` | datetime | yes | Encounter time, not sync time | New Individual: same instant as `first_seen_date` |
| `place_name` | string | yes | min length 1 | e.g. `Kuta beach` |
| `latitude` | float \| null | no | | GPS optional |
| `longitude` | float \| null | no | | |
| `status_kind` | string | no | See `TurtleStatus` | Default `sighting` |
| `total_eggs` | int \| null | no | ≥ 0 | Only when `status_kind=nesting` |
| `is_injured` | bool \| null | no | | Only when `status_kind=stranded` |
| `suspected_cause` | string \| null | no | | Only when `status_kind=deceased` |
| `status_other` | string \| null | no | | Only when `status_kind=other` |
| `body_condition` | string \| null | no | `healthy`, `scarred`, `injured` | Also updates the profile snapshot when the log has a `turtle_id` |
| `body_condition_notes` | string \| null | no | | |
| `behavior` | string \| null | no | | |
| `notes` | string \| null | no | | |
| `curved_carapace_length` | float \| null | no | `> 0`, cm | Shell length on the form |
| `curved_carapace_width` | float \| null | no | `> 0`, cm | |
| `weight` | float \| null | no | `> 0`, kg | |
| `identification_method` | string \| null | no | See `IdentificationMethod` | How the log was attached; omit on pending logs |
| `match_confidence` | float \| null | no | `0..1` | Rival-margin at confirm time; not P(correct ID) |

`meta_*` fields are rejected (`422`). Measurements of `0` or negative → `422`.

Example request (pending sighting from matching):

```json
{
  "id": "c0a1b2d3-e4f5-6789-abcd-ef1234567890",
  "turtle_id": null,
  "timestamp": "2026-08-17T09:00:00Z",
  "place_name": "Kuta beach",
  "status_kind": "sighting",
  "notes": "First in-water sighting"
}
```

Example request (first log on New Individual):

```json
{
  "id": "c0a1b2d3-e4f5-6789-abcd-ef1234567890",
  "turtle_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "timestamp": "2026-08-14T08:30:00Z",
  "place_name": "Kuta beach",
  "status_kind": "sighting",
  "body_condition": "scarred",
  "body_condition_notes": "Healed notch on left rear flipper",
  "curved_carapace_length": 72.5,
  "weight": 61.0,
  "notes": "Basking at low tide"
}
```

**Response — success** (`201`, schema `LogOut`)

```json
{
  "id": "c0a1b2d3-e4f5-6789-abcd-ef1234567890",
  "turtle_id": null,
  "timestamp": "2026-08-17T09:00:00Z",
  "place_name": "Kuta beach",
  "latitude": null,
  "longitude": null,
  "status_kind": "sighting",
  "total_eggs": null,
  "is_injured": null,
  "suspected_cause": null,
  "status_other": null,
  "body_condition": null,
  "body_condition_notes": null,
  "behavior": null,
  "notes": "First in-water sighting",
  "curved_carapace_length": null,
  "curved_carapace_width": null,
  "weight": null,
  "identification_method": null,
  "match_confidence": null,
  "meta_created_at": "2026-08-17T09:01:00Z",
  "meta_edited_at": "2026-08-17T09:01:00Z",
  "photos": [],
  "markings": []
}
```

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | `turtle_id` not found | `{"detail": "Individual not found"}` |
| 409 | Duplicate `id` | `{"detail": "Log already exists"}` |
| 422 | Invalid measurements, extra `meta_*`, or status payload mismatch | `{"detail": [...]}` |

**Idempotency & side effects:** Not idempotent on `id`. Creating/patching a log that
has both `turtle_id` and `body_condition` updates `sea_turtle_profile.current_health_status`.

**Frontend integration notes:**

- Matching: create the pending log **before or after** `POST /match` (no match-session id). Keep `log_id` and PATCH it on confirm with `turtle_id` plus `identification_method` / `match_confidence`.
- New Individual with no pending log: upload **both** identity photos, then `POST /logs` **after** `POST /individuals`, with the new `turtle_id`, `identification_method: "new_individual"`, and the form’s First Recorded timestamp.
- New Individual from matching: do **not** POST a second log. PATCH the pending one (`identification_method: "new_individual"`) after both identity photos exist.
- Status payload: only send `total_eggs` on `nesting`, `is_injured` on `stranded`, `suspected_cause` on `deceased`. Sighting/false_crawl must omit those fields.

---

## GET /api/v1/logs

**Summary:** Paginated global encounter list, **newest first**. Powers the Dashboard map without N+1 per-turtle timeline fetches.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `since` | datetime | no | Inclusive lower bound on `timestamp` |
| `until` | datetime | no | Inclusive upper bound on `timestamp` |
| `identified_only` | bool | no | Default `true`. Pending logs (`turtle_id` null) are excluded |
| `has_coordinates` | bool | no | Default `false`. When `true`, require both `latitude` and `longitude` |
| `limit` | int | no | Default 50, max 200 |
| `offset` | int | no | Default 0 |

**Response — success** (`200`, schema `LogListOut`) — same item shape as `GET /individuals/{id}/logs`.

Dashboard: page this with `identified_only=true` and merge items onto listed individuals by `turtle_id`. Date-range pins still filter client-side so changing Last 7/30/90 Days does not refetch.

---

## GET /api/v1/logs/{log_id}

**Summary:** Fetch one non-deleted log, including markings and encounter-photo refs.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `log_id` | UUID | yes | |

**Request body:** none

**Response — success** (`200`, schema `LogOut`) — same shape as create.

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown or soft-deleted | `{"detail": "Log not found"}` |

Markings are nested here. There is no separate `GET /logs/{id}/markings` list route.

---

## PATCH /api/v1/logs/{log_id}

**Summary:** Partial update. Use this to **assign a pending log** to a turtle after match confirm.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `log_id` | UUID | yes | |

**Request body** (`LogUpdate`) — all fields optional; same constraints as create.

Example (confirm match):

```json
{
  "turtle_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "identification_method": "photo_match",
  "match_confidence": 0.8
}
```

Example (manual pick from the list, not the pre-selected rank-1):

```json
{
  "turtle_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "identification_method": "manual",
  "match_confidence": 0.55
}
```

Example (New Individual submit onto a pending log):

```json
{
  "turtle_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "identification_method": "new_individual",
  "timestamp": "2026-08-14T08:30:00Z",
  "place_name": "Kuta beach",
  "body_condition": "healthy",
  "curved_carapace_length": 72.5,
  "weight": 61.0,
  "notes": "Basking at low tide"
}
```

**Response — success** (`200`, schema `LogOut`)

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown log or unknown `turtle_id` | `{"detail": "Log not found"}` / `{"detail": "Individual not found"}` |
| 422 | Validation / status payload / new individual missing a side | `{"detail": "New individuals require both left and right identity photos"}` |

**Frontend integration notes:** Confirming a candidate is this PATCH, not a match-session API. Send `identification_method` (`photo_match` if the user accepted the pre-highlighted rank-1, `manual` if they picked another card, `new_individual` after creating a profile) and `match_confidence` (the chosen card’s rival-margin `confidence`, 0–1 — not a probability). If a later New Individual step fails, leave the log pending (`turtle_id` still null) and retry that step.

---

## DELETE /api/v1/logs/{log_id}

**Summary:** Soft-delete (`meta_deleted_at`). Hidden from GET and the timeline.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `log_id` | UUID | yes | |

**Response — success** (`204`, no body)

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown or already deleted | `{"detail": "Log not found"}` |

---

## GET /api/v1/individuals/{individual_id}/logs

**Summary:** Paginated timeline for one turtle, **newest encounter first**.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `individual_id` | UUID | yes | |
| `limit` | int | no | Default 50, max 200 |
| `offset` | int | no | Default 0 |

**Response — success** (`200`, schema `LogListOut`)

```json
{
  "items": [
    {
      "id": "c0a1b2d3-e4f5-6789-abcd-ef1234567890",
      "turtle_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
      "timestamp": "2026-08-17T09:00:00Z",
      "place_name": "Kuta beach",
      "latitude": null,
      "longitude": null,
      "status_kind": "sighting",
      "total_eggs": null,
      "is_injured": null,
      "suspected_cause": null,
      "status_other": null,
      "body_condition": "scarred",
      "body_condition_notes": "Healed notch",
      "behavior": null,
      "notes": null,
      "curved_carapace_length": 72.5,
      "curved_carapace_width": null,
      "weight": 61.0,
      "identification_method": "photo_match",
      "match_confidence": 0.8,
      "meta_created_at": "2026-08-17T09:01:00Z",
      "meta_edited_at": "2026-08-17T09:01:00Z",
      "photos": [
        {
          "id": "d1e2f3a4-b5c6-7890-abcd-ef1234567890",
          "url": "/api/v1/logs/c0a1b2d3-e4f5-6789-abcd-ef1234567890/photos/d1e2f3a4-b5c6-7890-abcd-ef1234567890",
          "capture_date": "2026-08-17T09:00:00Z",
          "marking_id": null
        }
      ],
      "markings": []
    }
  ],
  "total": 2,
  "limit": 50,
  "offset": 0
}
```

**Pagination:** `total` is the full count of non-deleted logs. Order is `timestamp DESC`.

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown individual | `{"detail": "Individual not found"}` |

Use `photos[0].url` (or the first photo) as the timeline thumbnail. Identity hero images remain `GET /individuals/{id}/photos/{side}`.

---

## POST /api/v1/logs/{log_id}/markings

**Summary:** Add a body-marking row for a diagram region on this encounter.

**Auth:** none

**Request body** (`MarkingCreate`)

| Field | Type | Required | Constraints | Notes |
|-------|------|----------|-------------|-------|
| `id` | UUID | yes | Client-generated | |
| `region` | string | yes | `BodyRegion` | One row per selected diagram region |
| `kind` | string | yes | `MarkingKind` | Client sends `scratch`, `wound`, `missing_limb`, … |
| `severity` | string | yes | `minor`, `moderate`, `severe` | Form “mild” maps to `minor` |
| `notes` | string \| null | no | | |
| `is_permanent` | bool | no | Default `false` | Forced `true` when `kind=missing_limb` or the parent log `body_condition=scarred` |

Example:

```json
{
  "id": "e2f3a4b5-c6d7-8901-abcd-ef1234567890",
  "region": "rear_flipper_left",
  "kind": "missing_limb",
  "severity": "severe",
  "notes": "Healed amputation",
  "is_permanent": true
}
```

**Response — success** (`201`, schema `MarkingOut`)

```json
{
  "id": "e2f3a4b5-c6d7-8901-abcd-ef1234567890",
  "log_id": "c0a1b2d3-e4f5-6789-abcd-ef1234567890",
  "region": "rear_flipper_left",
  "kind": "missing_limb",
  "severity": "severe",
  "notes": "Healed amputation",
  "is_permanent": true,
  "meta_created_at": "2026-08-17T09:02:00Z",
  "meta_edited_at": "2026-08-17T09:02:00Z"
}
```

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown log | `{"detail": "Log not found"}` |
| 422 | Invalid enum | `{"detail": [...]}` |

**Frontend integration notes:** Healthy → no marking rows required. Scarred/Injured → one row per selected region. Condition notes live on the log (`body_condition_notes`), not on each marking.

---

## PATCH /api/v1/logs/{log_id}/markings/{marking_id}

**Summary:** Partial update of one marking.

**Auth:** none

**Request body** (`MarkingUpdate`) — all fields optional.

**Response — success** (`200`, schema `MarkingOut`)

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown log or marking | `{"detail": "Log not found"}` / `{"detail": "Marking not found"}` |

---

## DELETE /api/v1/logs/{log_id}/markings/{marking_id}

**Summary:** Soft-delete a marking.

**Auth:** none

**Response — success** (`204`, no body)

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown log or marking | `{"detail": "Marking not found"}` |

---

## PUT /api/v1/logs/{log_id}/photos/{photo_id}

**Summary:** Upload or replace an encounter photo (timeline thumbnail or marking evidence). Client-generated `photo_id`.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `log_id` | UUID | yes | |
| `photo_id` | UUID | yes | Client-generated; retries overwrite |
| `marking_id` | UUID | no | Query param; attach as evidence for that marking |

**Request body:** `multipart/form-data` with field `file` (JPEG, PNG, or WebP; max 10 MB)

**Response — success** (`200`, schema `LogPhotoRefOut`)

```json
{
  "id": "d1e2f3a4-b5c6-7890-abcd-ef1234567890",
  "url": "/api/v1/logs/c0a1b2d3-e4f5-6789-abcd-ef1234567890/photos/d1e2f3a4-b5c6-7890-abcd-ef1234567890",
  "capture_date": "2026-08-17T09:00:00Z",
  "marking_id": "b0a1c2d3-e4f5-6789-abcd-ef1234567890"
}
```

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown log | `{"detail": "Log not found"}` |
| 413 | File too large | `{"detail": "Image exceeds maximum size"}` |
| 422 | Unsupported type | `{"detail": "Unsupported image type; use JPEG, PNG, or WebP"}` |

Do not put image bytes in JSON create/patch. Extra New Individual photo slots use this endpoint. `url` is a relative path — prefix the API origin. When `marking_id` is passed as a query param, the response echoes that UUID.

---

## GET /api/v1/logs/{log_id}/photos/{photo_id}

**Summary:** Download encounter photo bytes.

**Auth:** none

**Response — success** (`200`, raw image, `Content-Type` of the stored file)

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown log or photo | `{"detail": "Photo not found"}` |

---

## DELETE /api/v1/logs/{log_id}/photos/{photo_id}

**Summary:** Remove an encounter photo (DB row and file).

**Auth:** none

**Response — success** (`204`, no body)

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Unknown log or photo | `{"detail": "Photo not found"}` |

---

## New Individual client transaction

Several calls, one client transaction — **not** one multipart mega-endpoint.

1. `POST /api/v1/individuals` — name, species, sex, six-digit `profile_code`, optional `first_seen_date` / `current_health_status`.
2. `PUT /api/v1/individuals/{id}/photos/{side}` — **both** `left` and `right` identity photos are required before confirming a new individual. One side is not enough.
3. First encounter:
   - From matching: `PATCH /api/v1/logs/{pending_log_id}` with `turtle_id`, `identification_method: "new_individual"`, plus form fields. Returns **422** if either identity photo is missing.
   - Cold start: `POST /logs` with the new `turtle_id` and `identification_method: "new_individual"` after both identity uploads.
4. `POST /api/v1/logs/{log_id}/markings` — one per selected diagram region when Scarred/Injured.
5. `PUT /api/v1/logs/{log_id}/photos/{photo_id}` — extra photo slots; pass `marking_id` when the shot evidences a marking.

Treat the add as successful only after the profile, **both** identity photos, and the first log persist. If a later step fails and a pending log already exists, keep it pending and retry that step — do not create a second unidentified log.

---

## Enumerations

**`TurtleStatus`:** `sighting`, `nesting`, `false_crawl`, `stranded`, `deceased`, `other`

**`BodyCondition`:** `healthy`, `scarred`, `injured`

**`BodyRegion`:** `head`, `carapace`, `front_flipper_left`, `front_flipper_right`, `rear_flipper_left`, `rear_flipper_right`, `tail`

**`MarkingKind`:** `scratch`, `wound`, `missing_limb`, `deformity`, `barnacles`, `fibropapilloma`, `tag_scar`, `other`

**`Severity`:** `minor`, `moderate`, `severe`

**`IdentificationMethod`:** `photo_match`, `manual`, `flipper_tag`, `new_individual`
