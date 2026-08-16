"""Load bilateral benchmark datasets (identity, orientation, absolute path)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.eval_reunion_green import (
    filter_bilateral_df,
    load_reunion_green,
    load_reunion_species,
)

DATASET_DIRS = {
    "ReunionGreen": "ReunionTurtles",
    "ReunionHawksbill": "ReunionTurtles",
    "Amvrakikos": "AmvrakikosTurtles",
    "Zakynthos": "ZakynthosTurtles",
}


def row_bbox(row: pd.Series, *, use_bbox: bool) -> list[float] | None:
    if not use_bbox or "bbox" not in row.index:
        return None
    bbox = row["bbox"]
    if bbox is None or (isinstance(bbox, float) and np.isnan(bbox)):
        return None
    if isinstance(bbox, (list, tuple, np.ndarray)):
        return [float(v) for v in bbox]
    return None


def _bbox_map_from_csv(csv_path: Path) -> dict[str, list[float]]:
    raw = pd.read_csv(csv_path)
    mapping: dict[str, list[float]] = {}
    for _, row in raw.iterrows():
        name = str(row["image_name"])
        mapping[name] = [
            float(row["bbox_x"]),
            float(row["bbox_y"]),
            float(row["bbox_width"]),
            float(row["bbox_height"]),
        ]
    return mapping


def load_amvrakikos(pack_root: Path) -> pd.DataFrame:
    images_dir = pack_root / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing {images_dir}")

    bbox_map = _bbox_map_from_csv(pack_root / "annotations.csv")
    rows: list[dict[str, Any]] = []
    for path in sorted(images_dir.iterdir()):
        if not path.is_file():
            continue
        parts = path.stem.split("_")
        if len(parts) < 3:
            continue
        side_token = parts[2].lower()
        if side_token not in {"left", "right"}:
            continue
        rows.append(
            {
                "identity": parts[0],
                "orientation": side_token,
                "path": path.resolve(),
                "bbox": bbox_map.get(path.name),
            }
        )
    return pd.DataFrame(rows).reset_index(drop=True)


def load_zakynthos(pack_root: Path) -> pd.DataFrame:
    csv_path = pack_root / "annotations.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing {csv_path}")

    raw = pd.read_csv(csv_path)
    bbox_map = _bbox_map_from_csv(pack_root / "bbox.csv")
    rows: list[dict[str, Any]] = []
    for _, row in raw.iterrows():
        rel = str(row["path"])
        path = (pack_root / "images" / rel).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing image {path}")
        rows.append(
            {
                "identity": str(row["identity"]),
                "orientation": str(row["orientation"]).strip().lower(),
                "path": path,
                "bbox": bbox_map.get(rel),
            }
        )
    return pd.DataFrame(rows).reset_index(drop=True)


def load_benchmark_dataset(name: str, *, data_root: Path) -> pd.DataFrame:
    if name not in DATASET_DIRS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(DATASET_DIRS)}")

    pack_root = data_root / DATASET_DIRS[name]
    if not pack_root.is_dir():
        raise FileNotFoundError(f"Missing dataset directory {pack_root}")

    if name == "ReunionGreen":
        df = load_reunion_green(pack_root)
    elif name == "ReunionHawksbill":
        df = load_reunion_species(pack_root, "Hawksbill")
        df = df.copy()
        df["identity"] = df["identity"].str.removeprefix("Hawksbill:")
    elif name == "Amvrakikos":
        df = load_amvrakikos(pack_root)
    elif name == "Zakynthos":
        df = load_zakynthos(pack_root)
    else:
        raise ValueError(f"No loader for {name!r}")

    return filter_bilateral_df(df)
