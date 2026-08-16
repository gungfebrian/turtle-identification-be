## GET /api/v1/models/status

**Summary:** Readiness probe for ML models — confirms MiewID-msv3 and XFeat are loaded and can run a smoke-test forward pass.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|
| — | — | — | — |

**Request body:** none

**Response — success** (`200`, schema `ModelCheckOut`)

Example response:

```json
{
  "status": "ok",
  "device": "cpu",
  "miewid": {
    "status": "ok",
    "detail": "conservationxlabs/miewid-msv3",
    "embedding_dim": 2152,
    "keypoints_detected": null
  },
  "xfeat": {
    "status": "ok",
    "detail": "square_size=512 lighterglue_top_k=800",
    "embedding_dim": null,
    "keypoints_detected": 0
  }
}
```

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 503 | Models not loaded (`ML_MODELS_ENABLED=false` or startup failed) | `{"detail": "ML models not loaded"}` |
| 503 | Smoke test failed for one or both models | `{"detail": {"status": "error", "device": "cpu", "miewid": {"status": "error", "detail": "..."}, "xfeat": {...}}}` |
| 500 | Unhandled server error | `{"detail": "Internal server error"}` |

**Frontend integration notes:** Use `/health` for process liveness. Use this endpoint to verify the matching pipeline is ready before enabling upload/match flows. Expect the first call after cold start to take longer while weights are warm. The previous `mega_descriptor` field is gone; use `miewid`.
