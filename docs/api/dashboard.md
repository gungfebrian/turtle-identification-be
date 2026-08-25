# Dashboard, map, favorites, and export APIs

## Dashboard summary

`GET /api/v1/dashboard/summary` returns bounded monthly `sightings` and
`new_individuals` series plus species totals. Optional `since`, `until`, and repeated
`species` query parameters match the dashboard filters. The default window is the
previous 365 days.

## Enriched map sightings

`GET /api/v1/dashboard/map/sightings` returns coordinate-bearing logs joined with
individual `name`, `species`, and current `condition`. It accepts `since`, `until`,
repeated `species`, `condition`, `limit`, and `offset`; results are newest first.

## Favorites

`PUT /api/v1/favorites/{individual_id}`, `DELETE /api/v1/favorites/{individual_id}`,
and `GET /api/v1/favorites` persist a per-caller favorite set. Until authentication
is added, the caller must provide an `X-User-Id` UUID header. This header is an
identity boundary for integration and must be replaced by the authenticated subject
before production exposure.

## Export modal

`GET /api/v1/exports/individuals` supports the export modal:

```text
GET /api/v1/exports/individuals?scope=current_view&range=30d&fields=profile,measurements,coordinates&format=xlsx
```

Parameters:

- `scope`: `current_view` or `all` (default `current_view`)
- `range`: `7d`, `30d`, `this_year`, or `all` (default `all`); explicit `since`/`until` override it
- `fields`: repeated or comma-separated values: `profile`, `measurements`, `sighting_log`, `condition_history`, `coordinates`, `photo`
- `format`: `csv`, `xlsx`, or `pdf` (default `csv`)
- `q`, repeated `species`, `condition`, and `sort`: active-list filters; applied when `scope=current_view`

The response is a file attachment with the corresponding content type. The legacy
`GET /api/v1/exports/individuals.csv` endpoint remains available for profile-only CSV.
