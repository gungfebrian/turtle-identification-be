# Labeled (score, hit) arrays for default CalShortlist calibrators.

Same-side eval numbers and why MegaDescriptor underperforms as the first stage:
[`docs/matching-findings.md`](../../docs/matching-findings.md).

| File | Protocol |
|------|----------|
| `reunion_miewid_same_side.npz` | **Production default:** MiewID-msv3 shortlist + XFeat LighterGlue (same-side, flip=False). Fit to `.data/models/calibrators/miewid/`. Re-export after the LG switch; older files may still hold MNN counts. |
| `reunion_heads_same_side.npz` | MegaDescriptor same-side (legacy API). |
| `reunion_heads.npz` | Legacy opposite-profile + flip=True (sides-matching research). |

Rebuild same-side pairs:

```bash
uv run python scripts/export_calibration_pairs.py
uv run python scripts/fit_default_calibrators.py
```

MiewID CalShortlist:

```bash
uv run python scripts/export_miewid_calibration_pairs.py
uv run python scripts/fit_miewid_calibrators.py
```

Fit uses all finite pairs (Combined._fit_calibrators), no negative subsample.
