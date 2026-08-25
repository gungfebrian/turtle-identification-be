# Frontend API integration plan

This document is the implementation contract for any client application—web, mobile,
desktop, or service integration—against the current Turtle Identification API.

## 1. Environment and client setup

Use one configurable API origin. Local development configuration:

```env
API_BASE_URL=http://10.64.51.25:8000
```

All versioned routes use `/api/v1`. The health route is not versioned:
`GET /health`.

For JSON requests, send `Content-Type: application/json` and parse the JSON response.
For multipart uploads, construct a multipart request and allow the HTTP client to set
the boundary. For `204 No Content`, do not attempt to parse a response body. For any
non-2xx response, capture both the HTTP status and the server's `detail` field.

For `multipart/form-data` requests, do not hard-code the boundary; let the HTTP client
construct it.

Start the backend with:

```bash
./scripts/run.sh --skip-db
```

The backend currently has no bearer-token authentication. Favorites temporarily
require an `X-User-Id` UUID header. Treat this as an integration placeholder, not a
security mechanism.

## 2. Shared enums and conventions

Use the API values in UI labels:

- Species: `hawksbill`, `green`, `loggerhead`, `leatherback`, `olive_ridley`, `unknown`
- Health: `unknown`, `healthy`, `scarred`, `injured`
- Sides: `left`, `right`
- Log status: `sighting`, `nesting`, `false_crawl`, `stranded`, `deceased`, `other`
- Dates: ISO-8601 timestamps with timezone; localize only at presentation time
- IDs: UUID strings; generate client IDs for create flows

Relative photo URLs returned by the API must be resolved against `API_BASE_URL`.

## 3. Screen integration map

### Dashboard

Call:

```text
GET /api/v1/dashboard/summary?since=2026-01-01T00:00:00Z&until=2026-12-31T23:59:59Z
```

Optional species filters are repeated query parameters:
`?species=green&species=hawksbill`.

Response fields:

- `months[]`: `{ month: "2026-08", sightings, new_individuals }`
- `species[]`: `{ species, individuals, sightings }`
- `since`, `until`: the effective range used by the server

Use `months` for the sightings/new-individual chart and `species` for the species
table. For recent sightings, call `GET /api/v1/logs` with `identified_only=true`,
then render the newest page.

### Map

Call:

```text
GET /api/v1/dashboard/map/sightings?since=...&until=...&condition=healthy&species=green
```

The response is already joined for the map:

Each map item contains `log_id`, nullable `turtle_id`, nullable `name`, nullable
`species`, nullable `condition`, `timestamp`, `place_name`, `latitude`, and `longitude`.

Use `limit` and `offset` for paging. Results are newest first. Logs without both
coordinates are excluded by this endpoint.

### Individuals

List/search/filter:

```text
GET /api/v1/individuals?q=001&species=green&condition=healthy&sort=last_seen_desc&limit=50&offset=0
```

Supported query parameters:

- `q`: searches name and profile code
- repeated `species`
- `condition`
- `sort=name` or `sort=last_seen_desc`
- `limit` 1–200, default 50
- `offset`, default 0

The response is `{ items, total, limit, offset }`. Each item includes `photos.left`,
`photos.right`, `last_seen_date`, `last_seen_location`, `total_sightings`, and the
latest measurements. Empty photo refs are `null`.

Detail/timeline:

```text
GET /api/v1/individuals/{individualId}
GET /api/v1/individuals/{individualId}/logs?limit=50&offset=0
```

Create an individual with `POST /api/v1/individuals`. The required fields are `id`,
`name`, `species`, and a six-digit `profile_code`; `sex`, `first_seen_date`, and
`current_health_status` are optional.

### Favorites

Send the current caller UUID on every favorites request:

```text
GET    /api/v1/favorites?limit=50&offset=0     X-User-Id: <uuid>
PUT    /api/v1/favorites/{individualId}        X-User-Id: <uuid>
DELETE /api/v1/favorites/{individualId}        X-User-Id: <uuid>
```

`PUT` is idempotent. A missing header returns `401`. Keep favorite state optimistic in
the UI, but roll it back if the request fails.

### Export

Map the export modal to the format-aware export endpoint:

```text
GET /api/v1/exports/individuals
```

Supported parameters:

- `scope`: `current_view` or `all`. `current_view` applies the active search, species,
  condition, and sort filters; `all` ignores those list filters.
- `range`: `7d`, `30d`, `this_year`, or `all`.
- `fields`: repeated or comma-separated values: `profile`, `measurements`,
  `sighting_log`, `condition_history`, `coordinates`, and `photo`.
- `format`: `csv`, `xlsx`, or `pdf` (defaults to `csv`).
- `q`, repeated `species`, `condition`, and `sort`: active Individuals filters.
- `since` and `until`: ISO-8601 datetime bounds that override `range` when supplied.

Examples:

```text
GET /api/v1/exports/individuals?scope=current_view&range=7d&fields=profile,coordinates&format=csv
GET /api/v1/exports/individuals?scope=all&range=this_year&fields=profile,measurements,sighting_log&format=xlsx
GET /api/v1/exports/individuals?scope=all&range=all&fields=profile,condition_history,photo&format=pdf
```

`fields` may also be sent as repeated parameters, for example
`fields=profile&fields=measurements&fields=coordinates`. The response is a file
attachment; save or stream it using the client platform's file-handling facilities and
do not parse XLSX or PDF responses as JSON. CSV output includes a UTF-8 BOM for
spreadsheet compatibility.

The legacy profile-only CSV route remains available:

```text
GET /api/v1/exports/individuals.csv?q=&species=green&condition=healthy&sort=name
```

## 4. Sighting and identification flows

### New sighting

1. `POST /api/v1/logs` with a client UUID, timestamp, place, optional coordinates,
   body condition, notes, behavior, and measurements.
2. If identity is unresolved, leave `turtle_id: null`.
3. Upload encounter photos with
   `PUT /api/v1/logs/{logId}/photos/{photoId}`.
4. Add markings with `POST /api/v1/logs/{logId}/markings`.

### Match and confirm

1. Upload one photo to `POST /api/v1/match?side=left&limit=3`.
2. For two photos use `POST /api/v1/match/pair?side_a=left&side_b=right`.
3. Show `candidates`, `match_state`, `confidence_percent`, and health/location fields.
4. On confirmation, `PATCH /api/v1/logs/{logId}` with `turtle_id`,
   `identification_method` (`photo_match` or `manual`), and optional `match_confidence`.

### New individual transaction

1. `POST /api/v1/individuals`.
2. Upload both identity photos:
   `PUT /api/v1/individuals/{id}/photos/left` and `/right`.
3. Assign the pending log with `PATCH /api/v1/logs/{logId}` and
   `identification_method: "new_individual"`.

The backend requires both identity photos when confirming `new_individual`.

## 5. Error and loading behavior

Handle these statuses consistently:

- `401`: missing/invalid temporary favorites identity header
- `404`: individual, log, photo, or marking no longer exists
- `409`: duplicate client UUID, profile code, or log UUID
- `413`: uploaded image is too large
- `422`: validation/domain error; show `detail` near the relevant form field
- `503`: ML matcher/calibrator unavailable; keep manual identification available

Use request cancellation/debouncing for search, disable submit buttons while a mutation
is active, and invalidate the affected list/detail query after create/update/delete.

## 6. Frontend delivery checklist

- [ ] Configure `API_BASE_URL` per environment.
- [ ] Add one API client with JSON, multipart, CSV, XLSX, PDF, and error handling.
- [ ] Map export modal scope, date range, fields, and format controls to
      `/api/v1/exports/individuals`.
- [ ] Implement Individuals pagination, filters, search, and last-seen sort.
- [ ] Implement Dashboard summary and recent-log loading states.
- [ ] Implement Map filters and coordinate-only rendering.
- [ ] Implement favorite header injection and optimistic toggle rollback.
- [ ] Implement image URL prefixing and broken-image fallback.
- [ ] Implement match confirmation and pending-log assignment.
- [ ] Add tests for `401`, `404`, `409`, `422`, empty results, and pagination.
- [ ] Verify against `GET /health` before marking the API unavailable.

Backend reference: `docs/api/individuals.md`, `docs/api/logs.md`,
`docs/api/dashboard.md`, and `docs/api/match.md`.
