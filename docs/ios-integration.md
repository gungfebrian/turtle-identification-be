# ADA Penyu iOS integration

The SwiftUI app at `/Users/abui/@code/ADA_Penyu/ADA_Penyu` talks to this API over HTTP. There is no auth. Login in the app is a local shell only.

## Configuration

In the Xcode project, `Config/Debug.xcconfig` defaults to:

| Key | Debug default | Meaning |
|-----|---------------|---------|
| `API_BASE_URL` | `http://127.0.0.1:8000` | Simulator origin. Do not use `localhost`. |
| `API_MODE` | `mock` | `mock` keeps the in-memory sample catalog. `api` uses this backend. |

Copy `Config/Local.xcconfig.example` to `Config/Local.xcconfig.local` to override without committing. `NSAllowsLocalNetworking` is enabled in `Config/InfoPlist.plist` so HTTP to the simulator loopback is allowed.

Start the API first:

```bash
cd /Users/abui/@code/turtle-identification-be
./scripts/run.sh
```

Matching and identity-photo indexing need `ML_MODELS_ENABLED=true` (the default) plus calibrators in `CALIBRATOR_DIR`. CRUD-only work can use `./scripts/run.sh --no-ml`.

## Relative media URLs

Photo fields (`photos.left.url`, `photo_url`, log photo `url`) are paths such as `/api/v1/individuals/{id}/photos/left`. Prefix `API_BASE_URL`.

## Error mapping

| HTTP | Typical detail | App handling |
|------|----------------|--------------|
| 409 | Gallery is empty; index photos first | Show conflict copy; index identity photos before matching |
| 413 | Image exceeds maximum size | Compress/recrop JPEG under 10 MB |
| 422 | Invalid image / status payload / **new individual missing a side** | Inline validation |
| 503 | ML models not loaded / calibrators missing | Identification unavailable |

## Match empty list

`POST /match` and `POST /match/pair` may return **200** with `match_state: "no_reliable_match"`, `has_match: false`, and empty `candidates` (pair responses also clear nested `photo_a.candidates` and `photo_b.candidates`). That is weak-evidence copy, not an empty gallery (**409**). The app routes this to its no-match screen.

## New individual

Requires **both** left and right identity photos.

1. Capture both sides (matching may run with one photo; creating a profile may not).
2. `POST /api/v1/individuals`
3. `PUT /api/v1/individuals/{id}/photos/left` and `.../photos/right`
4. `PATCH /api/v1/logs/{pending_id}` with `identification_method: "new_individual"`

The PATCH/POST returns **422** if either identity photo is missing. Reuse the pending log — do not create a second encounter.

## Dashboard map

`GET /api/v1/logs?identified_only=false` pages every encounter. Merge assigned logs onto `GET /api/v1/individuals` by `turtle_id`; logs with `turtle_id: null` appear as **Unidentified turtle** pins. Pins use `latitude` / `longitude` when both are set; logs without GPS stay off the map.

## Deferred

- Auth / `recorded_by`
- Offline outbox and conflict resolution
- Server-side place search, multi-species filters, tags, merge
