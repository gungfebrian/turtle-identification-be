## GET /health

**Summary:** Liveness probe — confirms the API process is running.

**Auth:** none

**Path/query params**

| Name | Type | Required | Notes |
|------|------|----------|-------|

**Request body:** none

**Response — success** (`200`, schema `HealthOut`)

Example response:

```json
{
  "status": "ok"
}
```

**Response — errors**

| Status | Condition | Example body |
|--------|-----------|--------------|
| 500 | Unhandled server error | `{"detail": "Internal server error"}` |

**Frontend integration notes:** Use this endpoint for uptime checks only. It does not verify database connectivity.
