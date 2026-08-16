from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.reunion_pack import oldest_side_photos, parse_orientation, reunion_photo_path


def test_oldest_side_photos_picks_earliest_date_per_side():
    df = pd.DataFrame(
        {
            "Species": ["Green", "Green", "Green", "Green"],
            "Turtle_ID": ["Song", "Song", "Song", "Song"],
            "Photo_name": [
                "Song_2023_L.webp",
                "Song_2012_L.webp",
                "Song_2023_R.webp",
                "Song_2012_R.webp",
            ],
            "Date": ["9/21/2023", "8/7/2012", "9/21/2023", "8/7/2012"],
        }
    )
    old = oldest_side_photos(df)
    by_side = {row.side: row.Photo_name for row in old.itertuples()}
    assert by_side == {
        "left": "Song_2012_L.webp",
        "right": "Song_2012_R.webp",
    }


def test_reunion_photo_path_nests_species_id_year():
    path = reunion_photo_path(
        Path("/data/ReunionTurtles"),
        "Green",
        "Song_2012_L.webp",
        "Song",
    )
    assert path == Path("/data/ReunionTurtles/Green/Song/2012/Song_2012_L.webp")
    assert parse_orientation("Song_2012_L.webp") == "left"
