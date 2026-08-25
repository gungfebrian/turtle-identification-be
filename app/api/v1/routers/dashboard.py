from collections import defaultdict
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.models.sea_turtle_profile import SeaTurtleProfile
from app.models.turtle_log import TurtleLog
from app.schemas.dashboard import (
    DashboardMonth,
    DashboardSpeciesCount,
    DashboardSummaryOut,
    MapSightingListOut,
    MapSightingOut,
)
from app.schemas.enums import HealthStatus, TurtleSpecies

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


def _bounds(since: datetime | None, until: datetime | None) -> tuple[datetime, datetime]:
    end = until or datetime.now(UTC)
    start = since or (end - timedelta(days=365))
    return start, end


@router.get("/summary", response_model=DashboardSummaryOut)
def dashboard_summary(
    since: datetime | None = Query(default=None),
    until: datetime | None = Query(default=None),
    species: list[TurtleSpecies] | None = Query(default=None),
    db: Session = Depends(get_db),
) -> DashboardSummaryOut:
    start, end = _bounds(since, until)
    stmt = (
        select(TurtleLog, SeaTurtleProfile)
        .outerjoin(SeaTurtleProfile, TurtleLog.turtle_id == SeaTurtleProfile.id)
        .where(
            TurtleLog.meta_deleted_at.is_(None),
            TurtleLog.timestamp >= start,
            TurtleLog.timestamp <= end,
        )
    )
    rows = db.execute(stmt).all()
    if species:
        allowed = {item.value for item in species}
        rows = [row for row in rows if row[1] is not None and row[1].species in allowed]

    months: dict[str, dict[str, int | set]] = defaultdict(
        lambda: {"sightings": 0, "new_individuals": set()}
    )
    species_counts: dict[str, dict[str, set]] = defaultdict(lambda: {"individuals": set(), "sightings": 0})
    for log, profile in rows:
        month = log.timestamp.strftime("%Y-%m")
        months[month]["sightings"] += 1
        if profile is not None:
            species_counts[profile.species]["individuals"].add(profile.id)
            species_counts[profile.species]["sightings"] += 1
            if profile.first_seen_date.year == log.timestamp.year and profile.first_seen_date.month == log.timestamp.month:
                months[month]["new_individuals"].add(profile.id)

    return DashboardSummaryOut(
        since=start,
        until=end,
        months=[
            DashboardMonth(
                month=key,
                sightings=int(value["sightings"]),
                new_individuals=len(value["new_individuals"]),
            )
            for key, value in sorted(months.items())
        ],
        species=[
            DashboardSpeciesCount(
                species=TurtleSpecies(key),
                individuals=len(value["individuals"]),
                sightings=value["sightings"],
            )
            for key, value in sorted(species_counts.items())
            if key in {item.value for item in TurtleSpecies}
        ],
    )


@router.get("/map/sightings", response_model=MapSightingListOut)
def map_sightings(
    since: datetime | None = Query(default=None),
    until: datetime | None = Query(default=None),
    species: list[TurtleSpecies] | None = Query(default=None),
    condition: HealthStatus | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> MapSightingListOut:
    start, end = _bounds(since, until)
    filters = [
        TurtleLog.meta_deleted_at.is_(None),
        TurtleLog.timestamp >= start,
        TurtleLog.timestamp <= end,
        TurtleLog.latitude.is_not(None),
        TurtleLog.longitude.is_not(None),
    ]
    if species:
        filters.append(SeaTurtleProfile.species.in_([item.value for item in species]))
    if condition is not None:
        filters.append(SeaTurtleProfile.current_health_status == condition.value)
    base = (
        select(TurtleLog, SeaTurtleProfile)
        .outerjoin(SeaTurtleProfile, TurtleLog.turtle_id == SeaTurtleProfile.id)
        .where(*filters)
    )
    total = len(db.execute(base).all())
    rows = db.execute(base.order_by(TurtleLog.timestamp.desc()).limit(limit).offset(offset)).all()
    items = [
        MapSightingOut(
            log_id=log.id,
            turtle_id=log.turtle_id,
            name=None if profile is None else profile.name,
            species=None if profile is None else TurtleSpecies(profile.species),
            condition=None if profile is None else HealthStatus(profile.current_health_status),
            timestamp=log.timestamp,
            place_name=log.place_name,
            latitude=log.latitude,
            longitude=log.longitude,
        )
        for log, profile in rows
    ]
    return MapSightingListOut(items=items, total=total, limit=limit, offset=offset)
