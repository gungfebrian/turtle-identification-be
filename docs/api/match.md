# Match API (A CalShortlist)

Photo-identification using **MiewID-msv3 → XFeat LighterGlue CalShortlist**
(same-side; see [matching-findings.md](../matching-findings.md)):

1. **MiewID-msv3** — cosine similarity (query flip controlled by `MATCH_QUERY_FLIP`, default **off**)
2. **MiewID shortlist** — top `round(0.4 × gallery_size)` candidates
3. **XFeat + LighterGlue** — learned-matcher counts on shortlist pairs at 512×512 (`top_k=800`)
4. **Calibrated fusion** — isotonic + PCHIP on MiewID and LighterGlue, equal average, MiewID tie-break

**Gallery scope:** Match compares the query only to **same-side** indexed photos
(`side=left` query → gallery **left** embeddings only). No horizontal flip by default.

Gallery photos must be indexed first (embeddings computed on photo upload when
`ML_INDEX_ON_UPLOAD=true` and models are loaded). **Re-index** if the gallery still
has 1536-d embeddings from an older global model (MiewID is 2152-d). pgvector HNSW
cannot index 2152-d vectors (2000-d cap); match still ranks in memory.

Calibrators live in `CALIBRATOR_DIR` (default `.data/models/calibrators/miewid/`). They are
**isotonic + PCHIP** maps fit on labeled Reunion Green + Hawksbill pairs
(**same-side**, `flip=False`, MiewID shortlist). Rebuild and refit **LighterGlue**
counts (not XFeat MNN):

```bash
uv run python scripts/export_miewid_calibration_pairs.py
uv run python scripts/fit_miewid_calibrators.py
```

Until that export is re-run, existing MiewID npz pairs still use MNN XFeat counts;
fit them anyway so the API can start, then replace with LighterGlue pairs.

Production should refit from a site-specific labeled pool — see
sides-matching `docs/production-calibrator-refit.md`.

### Benchmark vs API scores

Same-side MiewID / LighterGlue numbers: [matching-findings.md](../matching-findings.md).

The published **ReunionGreen A CalShortlist top-1 = 74%** is **opposite-side +
query flip** with a different global embedder (sides-matching / Adam et al. 2025).
This API does not use that protocol.

`global_score` is the **MiewID cosine**. `local_match` is the **LighterGlue** match
count (typically ~100–220, not MNN hundreds). Rank by `fused_score`, not magnitude.

---

## POST /api/v1/match

**Summary:** Upload a query profile photo and get ranked individual matches.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `side` | string | yes | `left` or `right` — side of the query photo |
| `limit` | int | no | Max candidates (default **3**, max 50). Matching screen uses `limit=3`; optional “Show more” can request 5. |

**Request body:** `multipart/form-data` with field `file` (JPEG, PNG, or WebP)

Example (curl):

```bash
curl -X POST "http://localhost:8000/api/v1/match?side=left&limit=3" \
  -F "file=@query_left.jpg"
```

**Response — success** (`200`, schema `MatchResultOut`)

Example response (Combined-scale posteriors; values are small by design):

```json
{
  "method": "cal_shortlist",
  "query": {
    "side": "left",
    "flipped": false
  },
  "candidates": [
    {
      "individual_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
      "name": "Song",
      "species": "green",
      "profile_code": "000001",
      "rank": 1,
      "fused_score": 0.044,
      "confidence": 0.80,
      "confidence_percent": 80,
      "global_score": 0.82,
      "global_calibrated": 0.11,
      "local_match": 210,
      "local_calibrated": 0.045,
      "matched_photo_id": "b2c3d4e5-f6a7-8901-bcde-f12345678901",
      "matched_photo_side": "left",
      "photo_url": "/api/v1/individuals/a1b2c3d4-e5f6-7890-abcd-ef1234567890/photos/left",
      "last_seen_date": "2026-08-10T07:00:00Z",
      "last_seen_location": "Kuta beach",
      "current_health_status": "scarred",
      "above_threshold": true
    }
  ],
  "gallery_size": 120,
  "shortlist_size": 48,
  "match_state": "likely_match",
  "has_match": true
}
```

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 409 | No indexed gallery photos | `{"detail": "Gallery is empty; index photos first"}` |
| 413 | File too large | `{"detail": "Image exceeds maximum size"}` |
| 422 | Invalid image type | `{"detail": "Unsupported image type; ..."}` |
| 503 | ML models not loaded | `{"detail": "ML models not loaded"}` |
| 503 | Calibrators missing | `{"detail": "Calibrators missing in .data/models/calibrators/miewid; run scripts/fit_miewid_calibrators.py"}` |

**Idempotency & side effects:** Read-only on gallery; query temp file is deleted after the request.

**Frontend integration notes:**

- Crop the query to the head/profile **on the client** before upload. The server does not auto-crop.
- `photo_url` (and pair `photos.*.url`) are **relative paths**. Prefix the API origin, e.g. `http://127.0.0.1:8000` + `photo_url`.
- The request is **synchronous**. Show indeterminate progress (no job id / percent complete). Expect **several seconds to tens of seconds**.
- Index gallery photos via `PUT /api/v1/individuals/{id}/photos/{side}` before matching.
- Query `side` must match the uploaded photo (`left` query → gallery **left** only). `matched_photo_side` equals query `side` when the top hit is from this filter.
- Horizontal flip is **off** by default (`flipped: false`); set `MATCH_QUERY_FLIP=true` only if mirroring the query.
- `above_threshold` uses `MATCH_MIN_FUSED_SCORE` (default **0.03**). Convenience flag, not a published top-1 metric. See [matching-findings.md](../matching-findings.md).
- Candidates are **individuals** (best photo score per turtle), not raw photo rows. `name` / `species` / `profile_code` come from the profile. `current_health_status` is the profile snapshot, not match output.
- **Rank by `fused_score`**. `global_score` is MiewID cosine; `local_match` is LighterGlue count.
- **`confidence` is the UI number** (0–1): `fused_i / (fused_i + fused_rival)` where the rival is the strongest other scored identity (rank-1 vs rank-2; everyone else vs rank-1). A long shortlist tail does **not** dilute a clear winner. It is **not** P(correct ID) and not `fused_score`.
- **`confidence_percent`** is `round(clamp(confidence, 0, 1) * 100)` from that same rival-margin, never `fused_score * 100`. Example: fused `0.044` vs rival `0.011` → confidence `0.80` → **80**. The API returns both so the client does not round twice. Show the badge as **80%** with High / Medium / Review color — **do not call it a match probability** or “80% sure”. It is separation from the next candidate.
  - High: `confidence_percent >= 70` and `above_threshold`
  - Medium: `confidence_percent >= 40` and `above_threshold`
  - Review: otherwise
  - If `gallery_size == 1`, show “only turtle in gallery”, not 100%.
- Default the result list to **3 cards** (`limit=3`). On Reunion Hawksbill and Zakynthos, recall@3 equals recall@5. Optional “Show more” requests `limit=5`. List length is not `match_state`.
- **`match_state`** is an **evidence gate** on rank-1, not proof that no enrolled turtle exists. When `MATCH_EMPTY_CANDIDATES_ON_NO_RELIABLE_MATCH=true` (default), `no_reliable_match` returns `candidates: []` — still **200**, not 409; do not treat it as an empty gallery. Set the env var to `false` to return the ranked list again. Copy and CTAs:

  | `match_state` | Banner | Primary CTA | Pre-select rank-1? |
  |---------------|--------|-------------|--------------------|
  | `likely_match` | "Best match: **{name}**" | **Confirm {name}** → `PATCH` pending log | Yes (human confirm still required) |
  | `review` | "Possible matches — add other side" | **Add {opposite} photo** → `POST /match/pair` | No |
  | `no_reliable_match` | "No strong match yet" | **Add {opposite} photo** | No |

  - `has_match: true` only when `likely_match`.
  - A gallery with fewer than two identities cannot return `likely_match`.
  - With the default empty-list flag, `candidates.length === 0` on `no_reliable_match` means weak evidence, not “not in the database”.
- Create the encounter **before or after** match as a pending log: `POST /api/v1/logs` `{ "turtle_id": null, ... }`. Confirm with `PATCH /api/v1/logs/{pending_log_id}` `{ "turtle_id": "...", "identification_method": "photo_match"|"manual", "match_confidence": <rank-1 confidence> }`. There is no match-session id.
- **“Make a new individual” is offered only after both left and right photos are captured and `POST /match/pair` still returns `match_state !== likely_match`.** Single-photo `review` / `no_reliable_match` must capture the opposite side first. New individual: `POST /individuals` → `PUT` **both** identity photos (`left` and `right`) → **PATCH the same pending log** with `identification_method: "new_individual"` (do not POST a second log). Confirming without both identity photos returns **422**.
- Tapping a card opens a **compare grid on the client**. No compare-session API: you already have the query crop(s) and each candidate’s identity photo URLs. One uploaded photo → one row (`query | candidate same-side`). Optional `POST /api/v1/match/overlay` draws LighterGlue threads on a selected row.

---

## POST /api/v1/match/pair

**Summary:** Upload **two** query photos (typically left + right). Each runs the unchanged single-side CalShortlist pipeline. Rank-1 is the guarded fallback (agree, else the higher rival-margin rank-1). Remaining identities are ranked with confidence-weighted RRF (`k=10`). Unique top-5 overlap is **not** used.

Both `/match` and `/match/pair` are synchronous; the matching screen uses indeterminate progress. The client may send both crops immediately, or retain the first image and resubmit it with the opposite side. Eval: [matching-findings.md — Dual L+R](../matching-findings.md#dual-lr-pair-matching), [Reunion Green fallback misses](../matching-findings.md#reunion-green-dual-fallback-misses), and [Amvrakikos merged list](../matching-findings.md#amvrakikos-merged-list-aug-2026).

Typical uses: two encounters of an unknown turtle (same side), or left + right from one session (each searches its own same-side gallery).

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `side_a` | string | yes | `left` or `right` — side of `file_a` |
| `side_b` | string | yes | `left` or `right` — side of `file_b` |
| `limit` | int | no | Max candidates per photo (default **3**, max 50). Matching screen uses `limit=3`. |

**Request body:** `multipart/form-data` with `file_a` and `file_b` (JPEG, PNG, or WebP)

Example (curl):

```bash
curl -X POST "http://localhost:8000/api/v1/match/pair?side_a=left&side_b=right&limit=3" \
  -F "file_a=@song_2023_L.webp" \
  -F "file_b=@song_2024_L.webp"
```

**Response — success** (`200`, schema `DualMatchResultOut`)

```json
{
  "method": "cal_shortlist_pair",
  "photo_a": {
    "method": "cal_shortlist",
    "query": { "side": "left", "flipped": false },
    "candidates": [],
    "gallery_size": 84,
    "shortlist_size": 34,
    "match_state": "likely_match",
    "has_match": true
  },
  "photo_b": {
    "method": "cal_shortlist",
    "query": { "side": "right", "flipped": false },
    "candidates": [],
    "gallery_size": 84,
    "shortlist_size": 34,
    "match_state": "review",
    "has_match": false
  },
  "agreed": true,
  "individual_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "name": "Song",
  "species": "green",
  "confidence": 0.95,
  "confidence_percent": 95,
  "match_state": "likely_match",
  "has_match": true,
  "candidates": [
    {
      "individual_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
      "name": "Song",
      "species": "green",
      "profile_code": "000001",
      "rank": 1,
      "merge_rank_score": 1.0,
      "confidence": 0.80,
      "confidence_percent": 80,
      "agreed": true,
      "left": { "rank": 1, "fused_score": 0.044, "confidence": 0.80, "confidence_percent": 80 },
      "right": { "rank": 1, "fused_score": 0.041, "confidence": 0.75, "confidence_percent": 75 },
      "photos": {
        "left": {
          "url": "/api/v1/individuals/a1b2c3d4-e5f6-7890-abcd-ef1234567890/photos/left",
          "capture_date": "2026-08-01T00:00:00Z"
        },
        "right": {
          "url": "/api/v1/individuals/a1b2c3d4-e5f6-7890-abcd-ef1234567890/photos/right",
          "capture_date": "2026-08-01T00:00:00Z"
        }
      },
      "last_seen_date": "2026-08-10T07:00:00Z",
      "last_seen_location": "Kuta beach",
      "current_health_status": "scarred"
    }
  ]
}
```

`photo_a` and `photo_b` are full `MatchResultOut` objects (same shape as `POST /match`, including per-side `confidence_percent` / `match_state`). Combined leading `confidence` `0.95` is `1 - (1 - 0.80)(1 - 0.75)` when they agree; on disagreement it is the stronger side’s rival-margin only. Do not average `fused_score` across sides.

`candidates` is the **identity-level merged list** for the revised cards. `merge_rank_score` is an internal rank key (guarded winner = `1.0`, else RRF), never a probability and never the badge percent. Card `confidence` / `confidence_percent` are rival-margin recomputed on the merged rank keys.

When rank-1 IDs differ, `agreed` is false, `individual_id` / `name` / `species` still come from the stronger rank-1, and pair `match_state` uses a **stricter** absolute fused gate (`MATCH_PAIR_DISAGREE_MIN_FUSED_SCORE`, default 0.05). Agreement can be `likely_match` only when **both** side winners pass their absolute gates.

**Response — errors:** same as `POST /match` (`409` empty gallery, `413`, `422`, `503`).

**Idempotency & side effects:** Read-only on gallery; both temp files are deleted after the request. Runtime is roughly **two** single matches.

**Frontend integration notes:**

- Render `candidates` as the match-result cards (not two independent lists). Keep `photo_a` / `photo_b` for diagnostics. Default **`limit=3`**. When `match_state` is `no_reliable_match` and `MATCH_EMPTY_CANDIDATES_ON_NO_RELIABLE_MATCH=true` (default), merged `candidates` and each nested `photo_a.candidates` / `photo_b.candidates` are empty arrays.
- Badge: `confidence_percent` (for example `80%`). Color with High / Medium / Review. Label it as **separation from the next candidate**, never a match probability. Do not show `merge_rank_score` or `fused_score * 100`.
- Compare-on-tap: **two rows** when both sides were uploaded (`query left | candidate left`, `query right | candidate right`). Optional overlay per row via `POST /api/v1/match/overlay`.
- Pair-level `match_state` / `has_match` / `agreed` drive the banner and New-individual gate:

  | Condition | Banner | Primary CTA | Pre-select? |
  |-----------|--------|-------------|-------------|
  | `agreed: true` + `likely_match` | "Both sides agree: **{name}**" | Confirm {name} | Yes (human confirm) |
  | `agreed: true` + `review` | "Agree but weak evidence" | Confirm with caution | No default auto-submit |
  | `agreed: false` | "Sides disagree" | Pick manually (show both rank-1s) | **Never** — ~31% of Hawksbill disagree tie-breaks are wrong |
  | `no_reliable_match` (and agreed) | "Still no strong match" | **New individual** + manual pick | No |

- Creating a new individual is offered **only** after this paired result is still not `likely_match`. Confirm existing turtles with `PATCH /logs/{id}` `{ "turtle_id", "identification_method": "photo_match"|"manual", "match_confidence" }`.
- `agreed == false` still returns a predicted `individual_id`. Treat that as a **suggestion**, not an auto-assign.
- Do **not** treat a unique name in both top-5 lists as agreement. That rule lost accuracy vs a single photo on Reunion Hawksbill and Amvrakikos.
- Typical call: `side_a=left` and `side_b=right`. Crop both images on the client. Show indeterminate progress.

---

## POST /api/v1/match/overlay

**Summary:** PNG of the query (left) and a gallery photo (right) with **XFeat LighterGlue match threads** — colored lines between corresponding keypoints, same 512×512 crop the matcher uses.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `side` | string | yes | `left` or `right` — query photo side |
| `candidate_individual_id` | UUID | yes | Gallery individual |
| `candidate_side` | string | yes | `left` or `right` |
| `max_threads` | int | no | Max lines drawn (default 80, highest match scores first) |

**Request body:** `multipart/form-data` with field `file` (same query image as `/match`)

**Response — success** (`200`): `image/png`

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 404 | Candidate photo missing or not indexed | `{"detail": "Photo not found"}` |
| 413 | File too large | `{"detail": "Image exceeds maximum size"}` |
| 422 | Invalid image type | `{"detail": "Unsupported image type; ..."}` |
| 503 | ML models not loaded | `{"detail": "ML models not loaded"}` |

**Frontend integration notes:** Optional on a compare-grid row. Threads are **not** a confidence score; dense consistent lines on the head scales support the `local_match` count. There is no compare-session API — pass the same client-cropped query file used for `/match`.

---

## POST /api/v1/match/compare

**Summary:** Compare two **already indexed** gallery photos directly (stored MiewID
embedding + XFeat LighterGlue on the pair). Useful for debugging pairwise scores without
uploading a query file.

**Auth:** none

**Request body** (`CompareMatchIn`)

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `query_individual_id` | UUID | yes | Individual owning the query photo |
| `query_side` | string | yes | `left` or `right` — encoded with query flip |
| `candidate_individual_id` | UUID | yes | Individual owning the candidate photo |
| `candidate_side` | string | yes | `left` or `right` — uses stored unflipped embedding |

Example (same turtle, both left):

```bash
curl -X POST "http://localhost:8000/api/v1/match/compare" \
  -H "Content-Type: application/json" \
  -d '{
    "query_individual_id": "ed853769-d60e-4287-a8cb-e7742b448de1",
    "query_side": "left",
    "candidate_individual_id": "ed853769-d60e-4287-a8cb-e7742b448de1",
    "candidate_side": "left"
  }'
```

**Response** (`CompareMatchOut`): `global_score`, `global_calibrated`, `local_match`,
`local_calibrated`, `fused_score` (equal average of calibrated streams).

**Errors:** `404` if either photo missing or not indexed; `503` if calibrators missing.

---

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `MATCH_SHORTLIST_FRACTION` | `0.4` | MiewID shortlist size as fraction of gallery |
| `MATCH_PARALLEL_WORKERS` | `4` | Parallel CPU workers for XFeat/LighterGlue shortlist comparisons; accelerators remain serial |
| `XFEAT_LIGHTERGLUE_BATCH_SIZE` | `4` | Shape-compatible LighterGlue candidate pairs per accelerator batch; automatically reduces on memory exhaustion |
| `MATCH_QUERY_FLIP` | `false` | Mirror query image before MiewID/XFeat (research opposite-side protocol uses `true`) |
| `MATCH_MIN_FUSED_SCORE` | `0.03` | Absolute fused gate for `above_threshold` and single-side / agree `match_state` |
| `MATCH_MARGIN_THRESHOLD` | `0.7` | Rival-margin gate for `likely_match` |
| `MATCH_PAIR_DISAGREE_MIN_FUSED_SCORE` | `0.05` | Stricter absolute gate when the two sides disagree |
| `MATCH_EMPTY_CANDIDATES_ON_NO_RELIABLE_MATCH` | `true` | When true, `no_reliable_match` returns empty `candidates` on `/match` and `/match/pair` (including nested `photo_a` / `photo_b` lists) |
| `CALIBRATOR_DIR` | `.data/models/calibrators/miewid` | Pre-fitted isotonic calibrators |
| `XFEAT_CACHE_ROOT` | `.data/xfeat_cache` | XFeat feature cache per photo |
| `ML_INDEX_ON_UPLOAD` | `true` | Compute MiewID embedding + XFeat cache on photo upload |
