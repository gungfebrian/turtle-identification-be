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
| `limit` | int | no | Max candidates (default 10, max 50) |

**Request body:** `multipart/form-data` with field `file` (JPEG, PNG, or WebP)

Example (curl):

```bash
curl -X POST "http://localhost:8000/api/v1/match?side=left&limit=5" \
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
      "rank": 1,
      "fused_score": 0.044,
      "confidence": 0.79,
      "global_score": 0.82,
      "global_calibrated": 0.11,
      "local_match": 210,
      "local_calibrated": 0.045,
      "matched_photo_id": "b2c3d4e5-f6a7-8901-bcde-f12345678901",
      "matched_photo_side": "left",
      "above_threshold": true
    }
  ],
  "gallery_size": 120,
  "shortlist_size": 48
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

- Index gallery photos via `PUT /api/v1/individuals/{id}/photos/{side}` before matching.
- Query `side` must match the uploaded photo (`left` query → gallery **left** only). `matched_photo_side` equals query `side` when the top hit is from this filter.
- Horizontal flip is **off** by default (`flipped: false`); set `MATCH_QUERY_FLIP=true` only if mirroring the query.
- `above_threshold` uses `MATCH_MIN_FUSED_SCORE` (default **0.03**). Convenience flag, not a published top-1 metric. See [matching-findings.md](../matching-findings.md).
- Candidates are **individuals** (best photo score per turtle), not raw photo rows. `name` / `species` come from the profile.
- **Rank by `fused_score`**. `global_score` is MiewID cosine; `local_match` is LighterGlue count.
- **`confidence` is the UI number** (0–1): `fused_i / (fused_i + fused_rival)` where the rival is the strongest other scored identity (rank-1 vs rank-2; everyone else vs rank-1). A long shortlist tail does **not** dilute a clear winner. Rank-1 stays stable if the client asks for fewer rows. It is **not** P(correct ID) and not `fused_score`. Show as a bar / High–Medium–Low, never as `fused_score * 100`.
  - High: `confidence >= 0.7` and `above_threshold`
  - Medium: `confidence >= 0.4` and `above_threshold`
  - Low / review: otherwise
  - If `gallery_size == 1`, show “only turtle in gallery”, not 100%.
- Expect **several seconds to tens of seconds** per query (LighterGlue on the shortlist).

---

## POST /api/v1/match/pair

**Summary:** Upload **two** query photos. Each is matched independently (same pipeline as `POST /match`). The pair prediction is **rank-1 agree, else the higher-confidence rank-1**. `agreed` is true only when both photos have the **same rank-1** `individual_id`. Combined `confidence` is then `1 - (1 - c_a)(1 - c_b)` from those two rival-margin scores. When they disagree, `agreed` is false, `individual_id` / `name` / `species` are still filled from the stronger rank-1, and `confidence` is that side’s rival-margin (not combined). Unique top-5 overlap is **not** used. Eval (Reunion Hawksbill fallback **85.3%** vs single **72.1%**; unique top-5 **hurts**): [matching-findings.md — Dual L+R](../matching-findings.md#dual-lr-pair-matching).

Typical uses: two encounters of an unknown turtle (same side), or left + right from one session (each searches its own same-side gallery).

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| `side_a` | string | yes | `left` or `right` — side of `file_a` |
| `side_b` | string | yes | `left` or `right` — side of `file_b` |
| `limit` | int | no | Max candidates per photo (default 10, max 50) |

**Request body:** `multipart/form-data` with `file_a` and `file_b` (JPEG, PNG, or WebP)

Example (curl):

```bash
curl -X POST "http://localhost:8000/api/v1/match/pair?side_a=left&side_b=left&limit=5" \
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
    "candidates": [
      {
        "individual_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
        "name": "Song",
        "species": "green",
        "rank": 1,
        "fused_score": 0.044,
        "confidence": 0.80,
        "global_score": 0.82,
        "global_calibrated": 0.11,
        "local_match": 210,
        "local_calibrated": 0.045,
        "matched_photo_id": "b2c3d4e5-f6a7-8901-bcde-f12345678901",
        "matched_photo_side": "left",
        "above_threshold": true
      }
    ],
    "gallery_size": 84,
    "shortlist_size": 34
  },
  "photo_b": {
    "method": "cal_shortlist",
    "query": { "side": "left", "flipped": false },
    "candidates": [
      {
        "individual_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
        "name": "Song",
        "species": "green",
        "rank": 1,
        "fused_score": 0.041,
        "confidence": 0.75,
        "global_score": 0.79,
        "global_calibrated": 0.10,
        "local_match": 190,
        "local_calibrated": 0.040,
        "matched_photo_id": "c3d4e5f6-a7b8-9012-cdef-123456789012",
        "matched_photo_side": "left",
        "above_threshold": true
      }
    ],
    "gallery_size": 84,
    "shortlist_size": 34
  },
  "agreed": true,
  "individual_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "name": "Song",
  "species": "green",
  "confidence": 0.95
}
```

`photo_a` and `photo_b` are full `MatchResultOut` objects (same shape as `POST /match`). Combined `0.95` is `1 - (1 - 0.80)(1 - 0.75)`.

When rank-1 IDs differ, the same schema is returned with `agreed: false`, `individual_id` / `name` / `species` from the higher-confidence rank-1, and `confidence` equal to that side’s rival-margin (not combined).

**Response — errors:** same as `POST /match` (`409` empty gallery, `413`, `422`, `503`).

**Idempotency & side effects:** Read-only on gallery; both temp files are deleted after the request. Runtime is roughly **two** single matches.

**Frontend integration notes:**

- `agreed == true` means both photos ranked the same turtle first. Combined `confidence` uses those two rival-margin scores, not `fused_score`. Show a strong confirm only in this case.
- `agreed == false` still returns a predicted `individual_id` (the higher-confidence rank-1). Treat that as a **suggestion**, not an auto-assign. Render both candidate lists so a person can decide.
- Do **not** treat a unique name in both top-5 lists as agreement. That rule lost accuracy vs a single photo on Reunion Hawksbill.
- Left + right pair: set `side_a=left` and `side_b=right`. Agreement still means the same `individual_id`.
- High / Medium / Low bands: same cutoffs as single match (`>= 0.7` / `>= 0.4`), but only treat as High if `agreed`.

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

**Frontend integration notes:** Use this on a match candidate to inspect scale-pattern overlap. Threads are **not** a confidence score; dense consistent lines on the head scales support the `local_match` count. Rank-1 in the test UI loads this automatically.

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
| `MATCH_QUERY_FLIP` | `false` | Mirror query image before MiewID/XFeat (research opposite-side protocol uses `true`) |
| `MATCH_MIN_FUSED_SCORE` | `0.03` | Threshold for `above_threshold` |
| `CALIBRATOR_DIR` | `.data/models/calibrators/miewid` | Pre-fitted isotonic calibrators |
| `XFEAT_CACHE_ROOT` | `.data/xfeat_cache` | XFeat feature cache per photo |
| `ML_INDEX_ON_UPLOAD` | `true` | Compute MiewID embedding + XFeat cache on photo upload |
