#!/usr/bin/env python3
"""Seed deterministic, map-ready sightings around Kuta for active turtles.

Safe to rerun: each turtle receives one stable seed log ID, and existing seed
logs are left untouched.

    uv run python scripts/seed_kuta_logs.py
"""

from __future__ import annotations

import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid5

from sqlalchemy import select

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.db.session import SessionLocal
from app.models.sea_turtle_profile import SeaTurtleProfile
from app.models.turtle_log import TurtleLog


NAMESPACE = UUID("81839ca4-40cf-4eaa-85a7-20c19dbac6ee")
SEED_NOTE = "Synthetic Kuta map seed"
LOCATIONS = (
    ("Kuta Beach", -8.7177, 115.1682),
    ("Legian Beach", -8.7042, 115.1664),
    ("Tuban Beach", -8.7362, 115.1669),
    ("Jerman Beach", -8.7425, 115.1647),
    ("Segara Beach", -8.7310, 115.1653),
)


def main() -> None:
    rng = random.Random(20260820)
    now = datetime.now(UTC)
    created = 0
    existing = 0

    with SessionLocal() as db:
        turtles = list(
            db.scalars(
                select(SeaTurtleProfile)
                .where(SeaTurtleProfile.meta_deleted_at.is_(None))
                .order_by(SeaTurtleProfile.id)
            )
        )

        for index, turtle in enumerate(turtles):
            log_id = uuid5(NAMESPACE, str(turtle.id))
            if db.get(TurtleLog, log_id) is not None:
                existing += 1
                continue

            place_name, base_lat, base_lon = LOCATIONS[index % len(LOCATIONS)]
            timestamp = now - timedelta(
                days=rng.randrange(0, 60),
                hours=rng.randrange(0, 24),
                minutes=rng.randrange(0, 60),
            )
            db.add(
                TurtleLog(
                    id=log_id,
                    turtle_id=turtle.id,
                    timestamp=timestamp,
                    place_name=place_name,
                    latitude=base_lat + rng.uniform(-0.0025, 0.0025),
                    longitude=base_lon + rng.uniform(-0.0015, 0.0015),
                    status_kind="sighting",
                    body_condition="healthy",
                    behavior="Foraging",
                    notes=SEED_NOTE,
                    identification_method="manual",
                )
            )
            created += 1

        db.commit()

    print(f"done turtles={len(turtles)} created={created} existing={existing}")


if __name__ == "__main__":
    main()
