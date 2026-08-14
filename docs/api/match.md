# Match API (A CalShortlist)

Photo-identification using the **A CalShortlist** pipeline from
[sides-matching best-method](https://github.com/abui-am/side-matching/blob/main/docs/best-method.md):

1. **MegaDescriptor** — cosine similarity with **flipped query** (`flip=True`)
2. **MD shortlist** — top `round(0.4 × gallery_size)` candidates
3. **XFeat** — match counts on shortlist pairs at 512×512
4. **Calibrated fusion** — isotonic + PCHIP on MD and XFeat, equal average, MD tie-break

Gallery photos must be indexed first (embeddings computed on photo upload when
`ML_INDEX_ON_UPLOAD=true` and models are loaded).

Calibrators live in `CALIBRATOR_DIR` (default `.data/calibrators/`). For local
dev, run:

```bash
uv run python scripts/fit_default_calibrators.py
```

Production should refit calibrators from a labeled calibration pool — see
sides-matching `docs/production-calibrator-refit.md`.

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

Example response:

```json
{
  "method": "cal_shortlist",
  "query": {
    "side": "left",
    "flipped": true
  },
  "candidates": [
    {
      "individual_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
      "rank": 1,
      "fused_score": 0.87,
      "md_score": 0.72,
      "md_calibrated": 0.85,
      "xfeat_match_count": 42,
      "xfeat_calibrated": 0.89,
      "matched_photo_id": "b2c3d4e5-f6a7-8901-bcde-f12345678901",
      "matched_photo_side": "right",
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
| 503 | Calibrators missing | `{"detail": "Calibrators missing in .data/calibrators; run scripts/fit_default_calibrators.py"}` |

**Idempotency & side effects:** Read-only on gallery; query temp file is deleted after the request.

**Frontend integration notes:**

- Index gallery photos via `PUT /api/v1/individuals/{id}/photos/{side}` before matching.
- Query uses **opposite-profile protocol**: server flips the query (`flipped: true` in response).
- `above_threshold` uses `MATCH_MIN_FUSED_SCORE` (default 0.5).
- Candidates are **individuals** (best photo score per turtle), not raw photo rows.
- `fused_score` is the calibrated average; use it for UI confidence, not raw MD cosine.

---

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `MATCH_SHORTLIST_FRACTION` | `0.4` | MD shortlist size as fraction of gallery |
| `MATCH_QUERY_FLIP` | `true` | Flip query for opposite-profile matching |
| `MATCH_MIN_FUSED_SCORE` | `0.5` | Threshold for `above_threshold` |
| `CALIBRATOR_DIR` | `.data/calibrators` | Pre-fitted isotonic calibrators |
| `XFeat_CACHE_ROOT` | `.data/xfeat_cache` | XFeat feature cache per photo |
| `ML_INDEX_ON_UPLOAD` | `true` | Compute MD embedding + XFeat cache on photo upload |
