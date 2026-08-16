#!/usr/bin/env python3
"""Seed the local API gallery from ReunionTurtles using the oldest L/R photo per turtle.

Newer encounters stay on disk for match queries.

  uv run python scripts/seed_reunion_gallery.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from uuid import UUID, uuid5

import pandas as pd
from httpx import HTTPStatusError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.reunion_pack import oldest_side_photos, reunion_photo_path
from scripts.test_ui.api_client import ApiClient

NS_REUNION = UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")
SPECIES_API = {"Green": "green", "Hawksbill": "hawksbill"}


def individual_id(species: str, turtle_id: str) -> UUID:
    return uuid5(NS_REUNION, f"{species}:{turtle_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/Users/abui/@code/sides-matching/data/ReunionTurtles"),
    )
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--species", nargs="*", default=["Green", "Hawksbill"])
    args = parser.parse_args()

    csv_path = args.data_dir / "data.csv"
    raw = pd.read_csv(csv_path)
    raw = raw[raw["Species"].isin(args.species)].copy()
    old = oldest_side_photos(raw)

    client = ApiClient(args.api, timeout=180.0)
    created = 0
    uploaded = 0
    try:
        for (species, turtle_id), group in old.groupby(["Species", "Turtle_ID"], sort=True):
            api_species = SPECIES_API[str(species)]
            uid = individual_id(str(species), str(turtle_id))
            name = str(turtle_id).strip()
            try:
                client.create_individual(name=name, species=api_species, sex="unknown", individual_id=uid)
                created += 1
                print(f"created {name} ({api_species})")
            except HTTPStatusError as exc:
                if exc.response.status_code != 409:
                    raise
                print(f"exists {name} ({api_species})")

            for row in group.itertuples():
                path = reunion_photo_path(
                    args.data_dir, str(row.Species), str(row.Photo_name), str(row.Turtle_ID)
                )
                if not path.is_file():
                    raise FileNotFoundError(path)
                client.upload_photo(
                    uid,
                    str(row.side),
                    filename=path.name,
                    content=path.read_bytes(),
                    content_type="image/webp",
                )
                uploaded += 1
                print(f"  {row.side} {path.relative_to(args.data_dir)} ({row.Date.date()})")
    finally:
        client.close()

    print(f"done created={created} photos={uploaded} turtles={old.groupby(['Species','Turtle_ID']).ngroups}")


if __name__ == "__main__":
    main()
