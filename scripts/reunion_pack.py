"""ReunionTurtles pack helpers: paths and oldest left/right photos per turtle."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def parse_orientation(name: str) -> str:
    stem = Path(name).stem
    side = stem.rsplit("_", 1)[-1].upper()
    if side == "L":
        return "left"
    if side == "R":
        return "right"
    raise ValueError(f"Cannot parse orientation from {name!r}")


def reunion_photo_path(data_dir: Path, species: str, photo_name: str, turtle_id: str) -> Path:
    stem = Path(photo_name).stem
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected photo name {photo_name!r}")
    year = parts[-2]
    return data_dir / species / turtle_id / year / photo_name


def oldest_side_photos(df: pd.DataFrame) -> pd.DataFrame:
    """One left and one right row per turtle: the earliest Date."""
    work = df.copy()
    work["Date"] = pd.to_datetime(work["Date"])
    work["side"] = work["Photo_name"].map(parse_orientation)
    work = work.sort_values(["Species", "Turtle_ID", "side", "Date", "Photo_name"])
    return (
        work.groupby(["Species", "Turtle_ID", "side"], as_index=False, sort=True)
        .first()
        .reset_index(drop=True)
    )
