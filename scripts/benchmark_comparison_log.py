"""Save side-by-side benchmark comparison images (query vs top match)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.services.ml.bbox_crop import open_rgb_cropped


@dataclass(frozen=True)
class ComparisonPick:
    true_identity: str
    query_path: Path
    query_bbox: list[float] | None
    top_identity: str
    top_path: Path
    top_bbox: list[float] | None
    miewid_cal_hit: bool
    miewid_score: float
    fused_score: float
    xfeat_count: float
    true_gallery_path: Path | None
    true_gallery_bbox: list[float] | None


def _load_display(path: Path, bbox: list[float] | None, *, height: int = 320) -> Image.Image:
    pil = open_rgb_cropped(path, flip=False, bbox=bbox)
    w, h = pil.size
    if h <= 0 or w <= 0:
        return Image.new("RGB", (height, height), color=(32, 32, 32))
    scale = height / h
    return pil.resize((max(1, int(w * scale)), height), Image.Resampling.LANCZOS)


def _label_block(title: str, lines: list[str], width: int, *, header_h: int = 72) -> Image.Image:
    block = Image.new("RGB", (width, header_h + 320), color=(24, 24, 24))
    draw = ImageDraw.Draw(block)
    font = ImageFont.load_default()
    draw.text((8, 6), title, fill=(240, 240, 240), font=font)
    y = 22
    for line in lines:
        draw.text((8, y), line, fill=(200, 200, 200), font=font)
        y += 14
    return block


def save_comparison_image(pick: ComparisonPick, out_path: Path) -> None:
    panels: list[tuple[str, list[str], Image.Image]] = []

    query_img = _load_display(pick.query_path, pick.query_bbox)
    panels.append(
        (
            "QUERY",
            [
                f"id={pick.true_identity}",
                pick.query_path.name,
            ],
            query_img,
        )
    )

    top_img = _load_display(pick.top_path, pick.top_bbox)
    status = "HIT" if pick.miewid_cal_hit else "MISS"
    panels.append(
        (
            f"RANK-1 ({status})",
            [
                f"id={pick.top_identity}",
                f"miewid={pick.miewid_score:.3f} fused={pick.fused_score:.3f}",
                f"xfeat={int(pick.xfeat_count)}",
                pick.top_path.name,
            ],
            top_img,
        )
    )

    if pick.true_gallery_path is not None and not pick.miewid_cal_hit:
        true_img = _load_display(pick.true_gallery_path, pick.true_gallery_bbox)
        panels.append(
            (
                "TRUE (gallery)",
                [
                    f"id={pick.true_identity}",
                    pick.true_gallery_path.name,
                ],
                true_img,
            )
        )

    panel_w = max(img.width for _, _, img in panels)
    header_h = 72
    total_w = panel_w * len(panels)
    canvas = Image.new("RGB", (total_w, header_h + 320), color=(24, 24, 24))

    x = 0
    for title, lines, img in panels:
        block = _label_block(title, lines, panel_w, header_h=header_h)
        block.paste(img, (0, header_h))
        canvas.paste(block, (x, 0))
        x += panel_w

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def log_sample_comparisons(
    picks: list[ComparisonPick],
    out_dir: Path,
    *,
    dataset: str,
    max_per_kind: int,
) -> list[Path]:
    """Save up to max_per_kind hits and misses each."""
    saved: list[Path] = []
    hits = [p for p in picks if p.miewid_cal_hit][:max_per_kind]
    misses = [p for p in picks if not p.miewid_cal_hit][:max_per_kind]

    for kind, subset in (("hit", hits), ("miss", misses)):
        for idx, pick in enumerate(subset, start=1):
            out_path = out_dir / dataset / f"{kind}_{idx:02d}_{pick.true_identity}.jpg"
            save_comparison_image(pick, out_path)
            saved.append(out_path)
    return saved
