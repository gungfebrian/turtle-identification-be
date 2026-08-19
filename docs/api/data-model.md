# ADA Penyu — Data Model

Reference for backend/database setup. Describes the domain as implemented in the iOS
client, plus the fields the client will need next.

Two sections matter for scoping:

- **Implemented** — exists in the iOS client today. Build these now.
- **Recommended additions** — agreed design not yet in the client. Worth creating
  columns for now, because retrofitting them costs a migration and, in two cases,
  data you can never reconstruct.

Client is offline-first for field work: **all IDs are UUIDs generated on the device**,
not server sequences. The server must accept client-supplied primary keys.

---

## Entity overview

```
SeaTurtleProfile  1 ──── n  TurtleLog  1 ──── n  BodyMarking
       │                        │
       │ 1                      │ n
       └── n TurtlePhoto        └── n LogPhoto
```

One profile is one physical animal. One log is one encounter with that animal.
Body markings are observations recorded during an encounter.

---

## 1. `sea_turtle_profile`

The animal's identity — fields that do not change between sightings.

| Column | Type | Null | Notes |
|---|---|---|---|
| `id` | UUID | no | PK, client-generated |
| `name` | text | no | Display label, e.g. `Turtle #001` |
| `species` | enum | no | See `TurtleSpecies` |
| `sex` | enum | no | See `TurtleSex`; defaults to `unknown` |
| `profile_code` | char(6) | no | Client-generated, unique, exactly six digits |
| `current_health_status` | enum | no | See `HealthStatus`; snapshot, default `unknown` |
| `first_seen_date` | timestamptz | no | Form “First Recorded”; server `now` if omitted |
| `meta_created_at` | timestamptz | no | Server bookkeeping |
| `meta_edited_at` | timestamptz | no | Server bookkeeping |
| `meta_deleted_at` | timestamptz | yes | Soft-delete tombstone |

### Derived — do not store

`last_seen_date`, `last_seen_location`, `total_sightings`, and `latest_measurements`
must be computed from logs — do not store them on the profile. `latest_measurements`
is the newest non-deleted log that contains at least one of CCL / CCW / weight.

`current_health_status` is a **snapshot** for list/match badges. The log’s
`body_condition` remains the historical source. Creating or patching a log that has
both `turtle_id` and `body_condition` updates the snapshot.

```sql
SELECT timestamp, place_name, latitude, longitude
FROM turtle_log
WHERE turtle_id = $1
ORDER BY timestamp DESC
LIMIT 1
```

The iOS client currently stores these on the profile as a prototyping shortcut and
keeps them in sync on write. **Do not copy that to the database.** Two sources of
truth for "last seen" will drift the moment a log is edited or back-dated, and the
list screen sorts on this field. Expose it as a view or a computed field in the API.

---

## 2. `turtle_log`

One encounter. Everything that can differ between two sightings lives here.

| Column | Type | Null | Notes |
|---|---|---|---|
| `id` | UUID | no | PK, client-generated |
| `turtle_id` | UUID | **yes** | FK → `sea_turtle_profile.id`. See below. |
| `timestamp` | timestamptz | no | When the encounter happened, not when synced |
| `place_name` | text | no | e.g. `Kuta beach` |
| `latitude` | double | yes | GPS often unavailable at night |
| `longitude` | double | yes | |
| `status_kind` | enum | no | See `TurtleStatus` |
| `total_eggs` | int | yes | Only when `status_kind = 'nesting'` |
| `is_injured` | bool | yes | Only when `status_kind = 'stranded'` |
| `suspected_cause` | text | yes | Only when `status_kind = 'deceased'` |
| `status_other` | text | yes | Only when `status_kind = 'other'` |
| `body_condition` | enum | yes | See `BodyCondition` (`healthy` / `scarred` / `injured`) |
| `body_condition_notes` | text | yes | |
| `behavior` | text | yes | Per-encounter; from New Individual form |
| `notes` | text | yes | Per-encounter remarks |
| `curved_carapace_length` | double | yes | cm — curved carapace length; must be `> 0` if set |
| `curved_carapace_width` | double | yes | cm |
| `weight` | double | yes | kg |
| `identification_method` | enum | yes | How the log was attached. See `IdentificationMethod`. Null while pending. |
| `match_confidence` | double | yes | Rival-margin `confidence` at confirm time (0–1). Not P(correct ID). |
| `recorded_by` | text/UUID | yes | User who logged it |
| `meta_created_at` | timestamptz | no | Server bookkeeping |
| `meta_edited_at` | timestamptz | no | Server bookkeeping |
| `meta_deleted_at` | timestamptz | yes | Soft-delete tombstone |

### `turtle_id` is nullable on purpose

A log with no profile is an **unidentified encounter** — photographed in the field,
identity not yet resolved. Requiring a profile forces field staff to either guess or
create a junk record they will later have to merge. Nullable lets the app record
first and identify later, and gives you a natural "pending review" queue:

```sql
SELECT * FROM turtle_log WHERE turtle_id IS NULL ORDER BY timestamp DESC
```

### Status is one enum plus conditional columns

In Swift this is an enum with associated values, so invalid combinations cannot be
represented. SQL has no equivalent, so it flattens to `status_kind` plus nullable
payload columns. Flat is the right call here — you will want
`SUM(total_eggs) WHERE status_kind = 'nesting'` for season reports, and that query is
painful against a JSON blob.

Enforce the pairing with a check constraint so the invariant survives the flattening:

```sql
ALTER TABLE turtle_log ADD CONSTRAINT status_payload_valid CHECK (
  (status_kind = 'sighting' AND total_eggs IS NULL AND is_injured IS NULL AND suspected_cause IS NULL)
  OR (status_kind = 'nesting'   AND is_injured IS NULL AND suspected_cause IS NULL)
  OR (status_kind = 'stranded'  AND total_eggs IS NULL AND suspected_cause IS NULL)
  OR (status_kind = 'deceased'  AND total_eggs IS NULL AND is_injured IS NULL)
  OR (status_kind IN ('false_crawl', 'other'))
);
```

---

## 3. `body_marking`

An observed feature on the body — a scratch, missing flipper, barnacles.

| Column | Type | Null | Notes |
|---|---|---|---|
| `id` | UUID | no | PK, client-generated |
| `log_id` | UUID | no | FK → `turtle_log.id`, cascade delete |
| `region` | enum | no | See `BodyRegion` |
| `kind` | enum | no | See `MarkingKind` |
| `severity` | enum | no | See `Severity` |
| `notes` | text | yes | |
| `is_permanent` | bool | no | Default `false` |
| `meta_created_at` | timestamptz | no | Server bookkeeping |
| `meta_edited_at` | timestamptz | no | Server bookkeeping |
| `meta_deleted_at` | timestamptz | yes | Soft-delete tombstone |

### `is_permanent` does double duty

Markings belong to a **log**, not a profile, because injuries heal — the app shows how
a wound changed across sightings. But permanent features (a missing rear flipper, an
old scar) are effectively identity traits. Flagging them lets you both:

- roll them up to the profile as identity features, and
- use them to narrow photo-matching candidates. A turtle missing a rear-right flipper
  is trivially identifiable, which is a far stronger signal than scute-pattern scoring.

```sql
-- Permanent features for one turtle
SELECT DISTINCT ON (m.region, m.kind) m.*
FROM body_marking m
JOIN turtle_log l ON l.id = m.log_id
WHERE l.turtle_id = $1 AND m.is_permanent
ORDER BY m.region, m.kind, l.timestamp DESC
```

---

## 4. Photos

The iOS client currently holds `UIImage` in memory, which will not survive
persistence. Storage should be **blob store + metadata rows**, never image bytes in
the database.

### `turtle_photo` — identity photos on the profile

These are the photo-ID fingerprint (left and right head scutes) used for matching.

| Column | Type | Null | Notes |
|---|---|---|---|
| `id` | UUID | no | PK |
| `turtle_id` | UUID | no | FK → `sea_turtle_profile.id` |
| `side` | enum | no | `left` \| `right` |
| `storage_key` | text | no | Object-store path |
| `capture_date` | timestamptz | no | When the photo was taken |
| `meta_created_at` | timestamptz | no | Server bookkeeping |
| `meta_edited_at` | timestamptz | no | Server bookkeeping |
| `meta_deleted_at` | timestamptz | yes | Soft-delete tombstone |

### `log_photo` — encounter photos

| Column | Type | Null | Notes |
|---|---|---|---|
| `id` | UUID | no | PK |
| `log_id` | UUID | no | FK → `turtle_log.id` |
| `marking_id` | UUID | yes | FK → `body_marking.id` when the photo evidences a specific marking |
| `storage_key` | text | no | |
| `capture_date` | timestamptz | no | When the photo was taken |
| `meta_created_at` | timestamptz | no | Server bookkeeping |
| `meta_edited_at` | timestamptz | no | Server bookkeeping |
| `meta_deleted_at` | timestamptz | yes | Soft-delete tombstone |

`marking_id` matters: "the flipper is scratched" is a subjective judgement that varies
by observer and cannot be re-assessed later. A photo attached to that specific marking
turns it into evidence someone can re-grade or show a vet.

---

## Enumerations

Store as text (readable in queries, safe to extend) or a DB enum type. Values below
are the client's canonical strings.

**`TurtleSpecies`** — `hawksbill`, `green`, `loggerhead`, `leatherback`, `olive_ridley`, `unknown`

**`TurtleSex`** — `male`, `female`, `unknown`
Sex is only reliably determined in adults (by tail length), so `unknown` is a normal
long-term value for juveniles, not a data-entry failure.

**`TurtleStatus`** — `sighting`, `nesting`, `false_crawl`, `stranded`, `deceased`, `other`

**`IdentificationMethod`** — `photo_match`, `manual`, `flipper_tag`, `new_individual`

**`BodyCondition`** — `healthy`, `scarred`, `injured` (per-encounter assessment)

**`HealthStatus`** — `unknown`, `healthy`, `scarred`, `injured` (profile snapshot; includes `unknown`)

**`BodyRegion`** — `head`, `carapace`, `front_flipper_left`, `front_flipper_right`, `rear_flipper_left`, `rear_flipper_right`, `tail`

**`MarkingKind`** — `scratch`, `wound`, `missing_limb`, `deformity`, `barnacles`, `fibropapilloma`, `tag_scar`, `other`
`fibropapilloma` is deliberately its own value rather than folded into `other` —
tumour prevalence is a headline metric for turtle monitoring programmes.

**`Severity`** — `minor`, `moderate`, `severe`

**`TurtleSide`** — `left`, `right`

---

## Recommended additions

Not in the client yet. The first two are cheap now and **impossible to reconstruct
later**, which is the reason to add them up front.

### `identification_method` on `turtle_log`

Implemented on `turtle_log` (`identification_method`, `match_confidence`). Send on confirm PATCH:

| Value | When |
|---|---|
| `photo_match` | User accepted the pre-highlighted rank-1 |
| `manual` | User picked another card (or disagree override) |
| `flipper_tag` | Identified from a physical tag |
| `new_individual` | Created a new profile then PATCHed the pending log |

`match_confidence` is the chosen card’s rival-margin at confirm time.

### `turtle_tag`

Photo ID is the app's differentiator, but conservation programmes run on physical
tags, and you will need to exchange data with organisations that use them.

| Column | Type | Null | Notes |
|---|---|---|---|
| `id` | UUID | no | PK |
| `turtle_id` | UUID | no | FK |
| `code` | text | no | e.g. `ID-4471` |
| `tag_type` | enum | no | `flipper_left`, `flipper_right`, `pit` |
| `applied_date` | timestamptz | no | |
| `is_lost` | bool | no | Default `false` |
| `meta_created_at` | timestamptz | no | Server bookkeeping |
| `meta_edited_at` | timestamptz | no | Server bookkeeping |
| `meta_deleted_at` | timestamptz | yes | Soft-delete tombstone |

A table rather than a column on the profile: tags get shed and replaced, so you need
history, and one turtle can carry several at once.

### `merged_into` on `sea_turtle_profile`

| Column | Type | Null |
|---|---|---|
| `merged_into` | UUID | yes |

Duplicate profiles for one animal are inevitable. Tombstone rather than delete: logs
keep pointing at the absorbed ID and resolve through the redirect. Deleting orphans
the logs and there is no undo. Filter `WHERE merged_into IS NULL` for normal listing.

### Morphometrics on `turtle_log`

Implemented on `turtle_log` (`curved_carapace_length`, `curved_carapace_width`, `weight`).
See the table above. Per-encounter so a growth curve is free. All optional; must be
strictly positive when sent.

### Sync bookkeeping

Every SQL table has **`meta_created_at`**, **`meta_edited_at`**, and **`meta_deleted_at`**
(server-managed; see `.cursor/rules/entity-timestamps.mdc`). Offline-first clients use
last-write-wins conflict handling keyed on `meta_edited_at`. Soft deletes set
`meta_deleted_at` so a delete made offline can propagate.

Domain event times (`turtle_log.timestamp`, `capture_date`, `first_seen_date`) are
separate from meta columns — never use `meta_created_at` as the encounter time.

---

## Indexes

```sql
CREATE INDEX ON turtle_log (turtle_id, timestamp DESC);  -- profile timeline
CREATE INDEX ON turtle_log (timestamp DESC);             -- dashboard / recent
CREATE INDEX ON turtle_log (status_kind, timestamp);     -- nesting-season reports
CREATE INDEX ON turtle_log (turtle_id) WHERE turtle_id IS NULL;  -- unassigned queue
CREATE INDEX ON body_marking (log_id);
CREATE INDEX ON turtle_tag (code);                       -- tag lookup in the field
```

The app's list screen searches name, species, and place name, so add a trigram or
full-text index on `sea_turtle_profile.name` once the dataset grows past a few
thousand rows.

---

## Open questions for the backend

1. **Nests as their own entity.** Right now a nesting log carries `total_eggs` and
   nothing else. If you care about hatch success, a nest has its own lifecycle —
   incubation start, hatch date, hatchling count, predation — that continues long
   after the turtle leaves. That's a separate `nest_record` table referenced by the
   log, and it roughly doubles the schema. Worth deciding before launch, since
   retrofitting means splitting existing nesting logs.

2. **Is `deceased` terminal?** The client treats it as an ordinary log status, so a
   profile stays valid and keeps its history. If the API should refuse new logs after
   a `deceased` log, that rule needs to live server-side too.

3. **Multi-tenant?** If several conservation organisations will use this, every table
   needs an `org_id` and row-level isolation. Much cheaper now than later.
