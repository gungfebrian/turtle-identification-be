# Same-side matching findings (Aug 2026)

**Production `/api/v1/match` uses MiewID-msv3 + XFeat LighterGlue CalShortlist.** Numbers below use the [Test methodology](#test-methodology) unless a table says otherwise.

---

## Headline

On this same-side protocol, **MegaDescriptor-L-384 is a weak global ranker**. **MiewID-msv3** is the better first stage. The best local rerank we measured is **MiewID shortlist → XFeat + LighterGlue → isotonic+PCHIP CalShortlist** (not raw match-count cascade).

That two-stage shape (global shortlist, then a learned local matcher) is the same class of pipeline [Yesharim et al. (2026)](https://www.sciencedirect.com/science/article/pii/S1574954126003493) used for Hula painted-frog photo-ID. Their numbers do **not** transfer: on frogs, zero-shot local matching dominates MiewID; on these turtle packs, MiewID is already strong and local matching only pays after calibration (see [Related literature](#related-literature-yesharim-et-al-2026)).

For **two photos of the same turtle** (`POST /api/v1/match/pair`), the closed-set **top-1** is **rank-1 agree, else the higher-confidence rank-1**. Remaining identities are ranked with **confidence-weighted RRF (k=10)**. Unique top-5 overlap looks like a rescue and **loses** accuracy on Reunion Hawksbill (see [Dual L+R pair matching](#dual-lr-pair-matching) and [Amvrakikos merged list](#amvrakikos-merged-list-aug-2026)).

---

## Test methodology

Script: `scripts/eval_miewid_xfeat.py` (`split_calibration_one_per_side` in `scripts/eval_reunion_green.py`). Packs live under `sides-matching/data/` (`ReunionTurtles/`, `AmvrakikosTurtles/`, `ZakynthosTurtles/`).

The question is: **given one same-side head photo of a turtle that is already in a small closed gallery, how often is that turtle rank-1?** That is the `/api/v1/match` setting (known individuals, one profile). It is not opposite-profile re-ID and not open-set rejection.

### Protocol at a glance


| Knob | This eval |
| ---- | --------- |
| Task | Same-side photo-ID (`flip=False`) |
| Inclusion | Bilateral IDs only (≥1 left and ≥1 right) |
| Split | `one_per_side` **seed=0**: gallery = 1L+1R per ID; queries = remaining photos |
| Crop | Wildlife head bbox if the pack has one; else the file as stored |
| Shortlist | N = \mathrm{round}(0.4 \times n_{\text{same-side}}) by MiewID cosine |
| Local | XFeat 512×512; LighterGlue on top 800 keypoints (`min_conf=0.1`); score = match count |
| Fusion | Isotonic + PCHIP on each stream, then f = \tfrac12(\hat p_{\mathrm{MiewID}} + \hat p_{\mathrm{LG}}) on the shortlist |
| Metric | Closed-set **identity top-1** (true turtle at rank 1) |


### Packs

`filter_bilateral_df` drops any identity that lacks both sides. After that filter, each pack is a **4-photo ID** set (2 left + 2 right): one of each side goes to the gallery, the other of each side is a query.


| Dataset | Species | IDs | Gallery (1L+1R) | Same-side n | N (40%) | Queries |
| ------- | ------- | --- | --------------- | ----------- | ------- | ------- |
| Reunion Hawksbill | Hawksbill | 34 | 68 | 34 | 14 | 68 |
| Reunion Green | Green | 50 | 100 | 50 | 20 | 100 |
| Amvrakikos | Loggerhead | 50 | 100 | 50 | 20 | 100 |
| Zakynthos | Loggerhead | 40 | 80 | 40 | 16 | 80 |


Reunion files are already head crops (no bbox column). Amvrakikos / Zakynthos are boat / beach frames; `--bbox-crop` (default on) uses the Wildlife head box from `annotations.csv` / `bbox.csv` before MiewID and XFeat. `kepala.pt` is not used.

### Split (`one_per_side`, seed=0)

For each identity, `numpy.random.default_rng(0)` picks **one left** and **one right** photo for the gallery (val). Every other photo of that identity is a test query. The query file is never in the gallery.

Consequences, by construction:

- Same-side gallery size equals the number of identities.
- Each query has **exactly one** same-side true match (that identity’s val photo on the same side).
- Every query identity is in the gallery (**closed-set**). There is no “unknown turtle” class.
- Left and right never compete: a left query only sees left gallery photos (`_same_side_indices`).

`--max-queries 20` keeps the first 20 test indices after this split (dataframe order, not a new sample). `--max-identities K` truncates to the first K identity names **before** the split (Green-20 dual smoke).

### Per-query pipeline

Backbones stay frozen. Only the calibrator is fit.

1. **Crop** to bbox if present, then encode. No query flip.
2. **MiewID-msv3** (`conservationxlabs/miewid-msv3`, 440×440, L2-normalized). Score = cosine vs every same-side gallery vector.
3. **Shortlist** the top N gallery photos by that cosine.
4. **XFeat** keypoints/descriptors at 512×512 (`xfeat_top_k=4096`). **LighterGlue** matches the top 800 keypoints by XFeat score; count of matches with confidence ≥ 0.1 is the local score. Raw **MNN** (`min_cossim=0.82`) is the ablation, not the production path.
5. **Calibrate** MiewID cosine and local counts separately (isotonic regression + PCHIP, WildFusion / A CalShortlist).
6. **Fuse** only on the shortlist: f = 0.5(\hat p_{\mathrm{MiewID}} + \hat p_{\mathrm{local}}). Candidates outside N are not fused and cannot outrank anyone in the shortlist.
7. **Collapse to identity** (max fused per turtle). Same-side val has one photo per ID, so this is a no-op here; it matches the API’s individual ranking.

MiewID-only and MD-only top-1 rank the **full** same-side gallery (no N cutoff). Fusion cannot recover a true ID that the global model did not place in the top 40%.

MegaDescriptor-L-384 columns used the same split, crop, shortlist fraction, and metric, with MD cosine as the global score. The current `--only-cal-shortlist` path does not re-run MD (the production loader no longer ships it).

### Calibrator fit

Two different fits appear in the tables. Do not mix them.

**Mi+LG cal (headline numbers)** — **leave-one-query-out** on that pack’s test set. For query i, `fit_calibrator_bundle` sees every other query’s pairs: full same-side MiewID (score, same-ID) and LighterGlue shortlist (count, same-ID). Query i is scored with that bundle. The query itself is never in its own fit. Other test queries from the **same pack** are.

**MiCal (MNN)** — one **pre-fit** bundle from Reunion Green + Hawksbill labeled pairs (`scripts/export_miewid_calibration_pairs.py` + `fit_miewid_calibrators.py`), then applied to every test query. That is closer to production (`CALIBRATOR_DIR`), except the export now uses LighterGlue counts; the MNN column used the older MNN npz.

LOO is slightly optimistic vs a frozen production pickle (it can adapt to the pack’s score scale). It is the right way to ask “does calibrated LG help **on this pack**?” without leaking the query. It is **not** a test of calibrators trained on Reunion and shipped to Amvrakikos.

### Metrics

- **Identity top-1** — fraction of queries whose rank-1 **turtle** is the true ID. Primary number in every full-pack table.
- **Identity top-5** — true ID anywhere in the top 5. Reported only on the n=20 smoke (`--max-queries 20`). Full-pack tables are top-1 only.
- **Not a metric** — fused-score magnitude, rival-margin `confidence`, or raw LG/MNN count. Those are rank keys / UI, not accuracy.
- **Dual L+R** — identities that have **both** a test left and a test right. Each photo still runs the same-side protocol; a combine rule emits **one guess per turtle**. Accuracy is pair-level top-1, not the mean of two photo top-1s. Rules and Hawksbill case dump: [Dual L+R pair matching](#dual-lr-pair-matching).

A method that ranks the true photo #2 and another turtle #1 is a miss, even if the fused score looks high.

### Eval vs production `/api/v1/match`


| Knob | This eval | Live API |
| ---- | --------- | -------- |
| Gallery | Val 1L+1R per ID | Every indexed same-side photo |
| True matches per query | Exactly 1 | 0..many |
| Calibrator | LOO on in-pack test queries (LG tables) | One Reunion pickle on disk |
| Head crop | `--bbox-crop` | Not applied (open item) |
| Query flip | `False` | `MATCH_QUERY_FLIP=false` |
| Shortlist fraction | 0.4 | `MATCH_SHORTLIST_FRACTION=0.4` |


Closed-set top-1 on a 34–50 ID val gallery is **easier** than a large production catalog and **harder** than searching a gallery that still contains the query’s own extra photos. Use it to pick a method, not as a promised field accuracy.

### Reproduce

LighterGlue CalShortlist + dual L+R dump (full packs):

```bash
uv run python scripts/eval_miewid_xfeat.py \
  --datasets ReunionHawksbill ReunionGreen Amvrakikos Zakynthos \
  --data-dir /Users/abui/@code/sides-matching/data \
  --only-cal-shortlist --bbox-crop --shortlist-fraction 0.4
```

Top-5 smoke: add `--max-queries 20`. Dual-only Hawksbill/Green: drop Amvrakikos and Zakynthos from `--datasets`.

Runtime numbers are wall-clock on this Mac (`ML_DEVICE=auto` → **MPS**). Leave-one-query-out fit runs **after** the per-query timer.

---

## Vs sides-matching `best-method.md`

Source: `[sides-matching/docs/best-method.md](https://github.com/abui-am/side-matching/blob/main/docs/best-method.md)` (A CalShortlist, 13 Aug 2026). Same four Wildlife packs, same `one_per_side` seed=0, same bbox rule, same 40% shortlist *fraction*, same isotonic+PCHIP equal-average fusion. **The search is a different problem.** Their numbers and ours are not interchangeable.

### What we kept


| Piece              | Both                                                                               |
| ------------------ | ---------------------------------------------------------------------------------- |
| Packs              | Reunion Green / Hawksbill, Amvrakikos, Zakynthos (bilateral 4-photo IDs)           |
| Crop               | Dataset head bbox if present, else full image; XFeat then 512×512                  |
| Shortlist fraction | N = \mathrm{round}(0.4n)                                                           |
| Fusion             | f = \tfrac12(\hat p_{\mathrm{global}} + \hat p_{\mathrm{local}}), isotonic + PCHIP |
| Models             | Frozen backbones; only the calibrator is fit                                       |
| Metric             | Closed-set **identity top-1**                                                      |


### What we changed


| Knob                   | `best-method.md` (A CalShortlist)                                                          | This eval / production API                                           |
| ---------------------- | ------------------------------------------------------------------------------------------ | -------------------------------------------------------------------- |
| **Task**               | Opposite-profile re-ID ([Adam et al., 2025](https://doi.org/10.1016/j.ecoinf.2025.103158)) | Same-side photo-ID                                                   |
| **Query flip**         | `flip=True` (mirror query so left overlaps right)                                          | `flip=False`                                                         |
| **Gallery filter**     | All orientations                                                                           | Query `left` → gallery **left** only                                 |
| **Gallery size n**     | All kept photos except self (~4 per ID)                                                    | **Val split only** (1L+1R per ID)                                    |
| **N on Reunion Green** | 0.4 \times 200 = 80                                                                        | 0.4 \times 50 same-side = **20**                                     |
| **Global embedder**    | MegaDescriptor-L-384                                                                       | **MiewID-msv3**                                                      |
| **Local matcher**      | XFeat **MNN** counts                                                                       | XFeat **LighterGlue** counts (`top_k=800`)                           |
| **Calibrator fit**     | One fit on held-out 1L+1R queries; test never in fit                                       | LG: **leave-one-query-out**. MNN MiCal: pre-fit Reunion pairs        |
| **Gallery vs query**   | Test query vs **full** gallery (includes that turtle’s cal photos)                         | Test query vs **val photos only** (exactly one same-side true match) |


Their protocol is built so a left query can match a **right** gallery photo after flip. They also report **Opp. top-1** (ignore same-side same-ID hits) because same-side pairs in a mixed gallery can cheat on background. We never put the other side in the gallery, so Opp. top-1 does not apply.

Their `flip=True` is mandatory for XFeat on opposite profiles (ReunionGreen XFeat N=10: **26.0% unflipped vs 75.5% flipped**). Flipping a same-side query would *hurt* local matching. We are not reproducing a failed paper run; we are measuring the API’s actual search.

### Do not compare the two top-1 tables as the same score

`best-method.md` published A CalShortlist (opposite-side, flip, MD shortlist, XFeat MNN).
**Already run on the full catalogues** — Green and Amvrakikos are **50 identities**;
Hawksbill is 34 and Zakynthos is 40 (pack max; there is no 50-ID subset to re-run).
CSV: `sides-matching/docs/results/md_xfeat_cal_shortlist_N40pct_bbox.csv`.


| Dataset           | IDs    | N   | Queries | MD top-1 | MD top-5 | XF top-1 | XF top-5 | **Cal top-1** | **Cal top-5** |
| ----------------- | ------ | --- | ------- | -------- | -------- | -------- | -------- | ------------- | ------------- |
| Reunion Hawksbill | 34     | 54  | 68      | 60.3%    | 89.7%    | 76.5%    | 92.6%    | **83.8%**     | **94.1%**     |
| Reunion Green     | **50** | 80  | 100     | 57.0%    | 80.0%    | 67.0%    | 86.0%    | **74.0%**     | **92.0%**     |
| Zakynthos         | 40     | 64  | 80      | 71.2%    | 97.5%    | 47.5%    | 72.5%    | **73.7%**     | **96.2%**     |
| Amvrakikos        | **50** | 80  | 100     | 51.0%    | 75.0%    | 61.0%    | 79.0%    | **66.0%**     | **85.0%**     |


This eval (same-side, no flip, val gallery, MiewID shortlist). Full-pack is **top-1 only**.
Top-5 is an n=20 smoke (see Results).


| Dataset           | IDs    | N   | Queries | MD    | MiewID | **Mi+LG cal** |
| ----------------- | ------ | --- | ------- | ----- | ------ | ------------- |
| Reunion Hawksbill | 34     | 14  | 68      | 26.5% | 70.6%  | **72.1%**     |
| Reunion Green     | **50** | 20  | 100     | 23.0% | 94.0%  | **94.0%**     |
| Zakynthos         | 40     | 16  | 80      | 68.8% | 86.3%  | **86.3%**     |
| Amvrakikos        | **50** | 20  | 100     | 24.0% | 56.0%  | **81.0%**     |


Read it this way:

- **Green 94% vs paper 74%** is not “we beat CalShortlist.” Same-side MiewID on head crops is an easier global task than opposite-side MD. Paper MD 57% vs our MD **23%** on the same pack is the protocol gap.
- **Hawksbill 72% vs paper 84%** is not a regression of A CalShortlist. Opposite-side + flip was a *better* MD/XFeat setting on hawksbills (MD 60% there vs 27% here).
- **Zakynthos MD ~69–71%** is the one pack where MD is stable across protocols (distinctive loggerhead heads, bbox). MiewID still leads (86%).
- **Amvrakikos** is where local matching still pays: paper CalShortlist 66% (opposite-side); our MiewID-only 56%, LG fusion **81%** (same-side). Different tasks, same lesson — fusion helps when the global model is mid-pack and scales are visible.

### Their “why these decisions work” on our protocol


| `best-method.md` claim       | Same-side eval                                                                                                                                                                                                                                                  |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Fusion beats either stream   | **True only with a calibrated local matcher.** Raw XFeat MNN *drops* Green 94%→44% and Zakynthos 86%→51%, the same failure they document on opposite-side Zakynthos (MD 71%→ XFeat 48%). LG CalShortlist does not regress Green/Zakynthos; it lifts Amvrakikos. |
| Bbox if present, else full   | **Kept.** Zakynthos/Amvrakikos still need the Wildlife head box; Reunion is already cropped. `kepala.pt` stays off.                                                                                                                                             |
| `flip=True`                  | **Wrong for this API.** Flip is for opposite-profile overlap. Production is same-side.                                                                                                                                                                          |
| N = 40% of gallery, not N=10 | **Fraction kept; n is different.** Their N is 40% of *both sides* (~80). Ours is 40% of *one side of the val split* (~20). Shortlist recall is still the ceiling.                                                                                               |
| MD shortlist + frozen MD     | **Wrong global model for same-side.** MD 23–27% on Reunion cannot feed XFeat enough true IDs. Swap the first stage to MiewID; keep CalShortlist.                                                                                                                |


Reproduce their table (not ours):

```bash
# from sides-matching
.venv/bin/python scripts/compare_md_xfeat_cal_shortlist.py \
  --datasets Amvrakikos ReunionGreen ReunionHawksbill Zakynthos \
  --shortlist-fraction 0.4 --bbox-crop
```

---

## Results

Same protocol as [Test methodology](#test-methodology). Columns:


| Label         | Method                                                                             |
| ------------- | ---------------------------------------------------------------------------------- |
| MD            | MegaDescriptor cosine, full same-side gallery                                      |
| MiewID        | MiewID-msv3 cosine, full same-side gallery                                         |
| MD+XF / Mi+XF | Shortlist then **raw** XFeat **MNN** match-count rerank                            |
| MiCal         | MiewID CalShortlist with **XFeat MNN** (pre-fit Reunion MiewID calibrators)        |
| **Mi+LG cal** | MiewID CalShortlist with **XFeat + LighterGlue** (leave-one-query-out calibrators) |



| Dataset           | n   | MD    | MiewID | MD+XF | Mi+XF | MiCal (MNN) | **Mi+LG cal** |
| ----------------- | --- | ----- | ------ | ----- | ----- | ----------- | ------------- |
| Reunion Hawksbill | 68  | 0.265 | 0.706  | 0.324 | 0.353 | 0.735       | **0.721**     |
| Reunion Green     | 100 | 0.230 | 0.940  | 0.410 | 0.440 | 0.910       | **0.940**     |
| Amvrakikos        | 100 | 0.240 | 0.560  | 0.440 | 0.470 | 0.610       | **0.810**     |
| Zakynthos         | 80  | 0.688 | 0.863  | 0.500 | 0.512 | 0.738       | **0.863**     |


MD / MiewID / MNN columns: bbox multi-dataset eval. **Mi+LG cal**: Hawksbill 15 Aug 2026; Green / Amvrakikos / Zakynthos 15 Aug 2026 (`lg_top_k=800`).

### Top-5 smoke (n=20 queries / pack)

Same protocol, `--max-queries 20` (first 20 test photos, `one_per_side` seed=0).
Not a substitute for the full-pack top-1 table. LOO calibrators are fit on the other 19 queries only.


| Dataset           | IDs | n   | MiewID@1 | MiewID@5 | Mi+LG@1 | **Mi+LG@5** | s/query |
| ----------------- | --- | --- | -------- | -------- | ------- | ----------- | ------- |
| Reunion Hawksbill | 34  | 20  | 0.650    | 0.850    | 0.750   | **0.800**   | 2.7     |
| Reunion Green     | 50  | 20  | 0.950    | 1.000    | 0.950   | **1.000**   | 6.8     |
| Amvrakikos        | 50  | 20  | 0.500    | 0.650    | 0.750   | **0.800**   | 19.3    |
| Zakynthos         | 40  | 20  | 0.850    | 0.900    | 0.800   | **0.900**   | 24.1    |


Green already saturates top-5. Amvrakikos is where LG still moves the needle (top-1 50%→75%, top-5 65%→80%). Hawksbill / Zakynthos LG top-5 is within 1/20 of MiewID-only.

Reproduce:

```bash
uv run python scripts/eval_miewid_xfeat.py \
  --datasets ReunionHawksbill ReunionGreen Amvrakikos Zakynthos \
  --data-dir /Users/abui/@code/sides-matching/data \
  --only-cal-shortlist --bbox-crop --shortlist-fraction 0.4 \
  --max-queries 20
```

LighterGlue score scale (shortlist pairs): same-ID median ~204–218, different-ID median ~97–157. Not comparable to MNN counts (~400–600).

---

## Dual L+R pair matching

Same CalShortlist protocol as [Test methodology](#test-methodology). Each identity is queried **twice** (held-out test left + test right); each photo searches its **same-side** val gallery. Metric is closed-set **identity top-1 of the pair prediction** (one guess per turtle), not per-photo top-1.

This is the `/api/v1/match/pair` setting: two independent searches, then a combine rule. 16 Aug 2026.

Rules compared:

| Label | Combine rule |
| ----- | ------------ |
| Single mean | Mean of the two photos’ CalShortlist top-1 (no combine; baseline) |
| Agree-only | Hit only if both rank-1 IDs match **and** that ID is correct; disagree = miss |
| Unique top-5 | Hit only if exactly one name sits in both top-5 lists **and** it is correct |
| Rank-1 or unique | Unique top-5 if it exists, else a shared rank-1 (the rejected API rule) |
| **Fallback** | Same rank-1 → that ID; else the **higher rival-margin** rank-1 |

Hawksbill is the decision pack (hardest). Green saturates; a 20-ID Green slice is too easy to choose a rule. Amvrakikos and Zakynthos are the loggerhead checks (seed 0, `--bbox-crop`, 18 Aug 2026).

| Dataset | IDs (pairs) | Single mean | Agree-only | Unique top-5 | Rank-1 or unique | **Fallback** |
| ------- | ----------- | ----------- | ---------- | ------------ | ---------------- | ------------ |
| Reunion Hawksbill | 34 | 72.1% | 52.9% (18/34) | 38.2% | 67.6% | **85.3%** |
| Reunion Green | 50 | 94.0% | 88.0% (44/50) | 38.0% | 92.0% | **94.0%** |
| Reunion Green (20-ID smoke) | 20 | 100% | 100% | 20% | 100% | **100%** |
| Amvrakikos | 50 | 81.0% | 70.0% (35/50) | 30.0% | 76.0% | **90.0%** |
| Zakynthos | 40 | 86.3% | 75.0% (30/40) | 30.0% | 80.0% | **92.5%** |

Read it this way:

- **Fallback is the only dual rule that beats a single photo.** Hawksbill **+13 pp** (72.1%→85.3%). Amvrakikos **+9 pp** (81%→90%). Zakynthos **+6 pp** (86.3%→92.5%). Green **ties** single (94%) — two photos do not raise closed-set top-1 when MiewID is already easy.
- **Agree-only is high precision, low recall.** Hawksbill 18/18, Green 44/44, Amvrakikos 35/35, Zakynthos 30/30 agreements were correct (**0 false agreements**). Forcing agreement drops Hawksbill to 52.9%, Green to 88%, Amvrakikos to 70%, Zakynthos to 75%. Use it if the product would rather say “no ID” than guess.
- **Unique top-5 is not a rescue.** On Hawksbill, rank-1-or-unique is **67.6% — worse than a single photo**. On Amvrakikos it is **76.0% — also worse than a single photo (81%)** and far behind fallback (90%). On Zakynthos it is **80.0% — worse than single (86.3%)** and behind fallback (92.5%). On Green-20 it looks like 20% because a correct pair often shares **two** names in both top-5s, so the overlap is not unique.
- Do not pick a rule from Green-20. Rank-1 already always agreed there.

### Reunion Green dual fallback misses

Same protocol as the table (seed 0, 50 pairs, `--bbox-crop`, 18 Aug 2026). **6 of 50 pairs disagreed** on rank-1; all **44 agreements were correct** (0 false agreements). Fallback stays at **94%** (47/50) — dual does not beat a single photo on this pack. Every fallback miss comes from a **disagree pair** where the higher-confidence rank-1 was wrong.

**Disagree rescued by fallback (3)** — true ID is rank-1 on one side and wins rival-margin confidence:

| True | Left #1 | Right #1 | Fallback |
| ---- | ------- | -------- | -------- |
| Kiki-Gloria | Adelotte | Kiki-Gloria | **Kiki-Gloria** |
| Nathanael | Leo | Nathanael | **Nathanael** |
| Yanis | Yanis | Oma | **Yanis** |

**Unique top-5 would have hit (1)** but fallback picked the wrong side:

| True | Left #1 | Right #1 | Unique | Fallback (wrong) |
| ---- | ------- | -------- | ------ | ---------------- |
| Eynard-Loisy | Calvin | Eynard-Loisy | Eynard-Loisy | Calvin |

**Fallback still wrong (2)** — stronger-confidence rank-1 was not the true ID (the other side had the correct rank-1):

| True | Left #1 | Right #1 | Fallback (wrong) | Correct side |
| ---- | ------- | -------- | ---------------- | ------------ |
| Cleo | Idefix | Cleo | Idefix | right |
| Ros | Calvin | Ros | Calvin | right |

On **Cleo**, the true ID is rank-5 on the left (`L top5`: Idefix, Taleen, Naoki, Marlou, **Cleo**). On **Ros**, the true ID is rank-2 on the left (`Calvin`, **Ros**, …). These are not agreement failures — both sides ran valid same-side searches and the tie-break simply trusted the wrong profile.

Net: Green is already easy at 94% single-photo top-1, so dual fallback **rescues nothing** vs one photo (47/50 = 94/100 query mean). The 3 fallback misses are all **disagree tie-breaks**; unique top-5 would swap one (Eynard-Loisy hit, Cleo/Ros still miss). Do not read much into Green-20 (100% fallback there); the full 50-ID pack is the reference.

Reproduce the disagree dump:

```bash
uv run python scripts/eval_miewid_xfeat.py \
  --datasets ReunionGreen \
  --data-dir /Users/abui/@code/sides-matching/data \
  --only-cal-shortlist --bbox-crop --shortlist-fraction 0.4
```

### Why unique top-5 lost on Hawksbill

16 of 34 pairs **disagreed** on rank-1. Unique overlap and fallback split like this:

**Unique top-5 rescued (5)** — true ID is rank-1 on one side and the only shared top-5 name. Fallback also hit these (the true rank-1 had the higher confidence):

| True | Left #1 | Right #1 | Unique / fallback |
| ---- | ------- | -------- | ----------------- |
| Morrigane | Morrigane | Soline-Thea | Morrigane |
| Ratafia | Ratafia | Lelie | Ratafia |
| Soline-Thea | Lelie | Soline-Thea | Soline-Thea |
| Victoria | Victoria | Smile | Victoria |
| Woody | Miti | Woody | Woody |

**Unique top-5 picked the wrong turtle (3)** — this is why “rank-1 or unique” is worse than fallback. Mei Mei and Pacha would have been **correct under fallback**:

| True | Left #1 | Right #1 | Unique (wrong) | Fallback |
| ---- | ------- | -------- | -------------- | -------- |
| Maethys-Moana | Chouchen | Maeli | Loulou | miss |
| Mei Mei | Atuin | Mei Mei | Chouchen | **Mei Mei** |
| Pacha | Loulou | Pacha | Loulou | **Pacha** |

**No unique name; fallback correct (4):** Enez, Lea, Libushka, Ysee.

**Fallback still wrong (4)** — the cost of always emitting a rank-1:

| True | Left #1 | Right #1 | Fallback (wrong) |
| ---- | ------- | -------- | ---------------- |
| Diwan-Anais | Chouchen | Atuin | Atuin |
| Kaorie | Kaorie | Loulou | Loulou (left was correct) |
| Maeli | Maethys-Moana | Maeli | Maethys-Moana (right was correct) |
| Shae | Lea | Ysee | Lea |

Net: unique overlap’s +5 rescues are already inside fallback; its −2 overrides (Mei Mei, Pacha) are extra misses. Fallback’s extra hits are Enez / Lea / Libushka / Ysee plus those two.

### Why unique top-5 lost on Amvrakikos

Same protocol as the table (seed 0, 50 pairs). 15 of 50 **disagreed** on rank-1. All 35 agreements were correct.

**Unique top-5 rescued (3)** — true ID is rank-1 on one side and the only shared top-5 name. Fallback also hit these:

| True | Left #1 | Right #1 | Unique / fallback |
| ---- | ------- | -------- | ----------------- |
| 08 | 08 | 36 | 08 |
| 14 | 14 | 09 | 14 |
| 26 | 26 | 50 | 26 |

**Unique top-5 picked the wrong turtle (3)** — identity 22 would have been **correct under fallback**:

| True | Left #1 | Right #1 | Unique (wrong) | Fallback |
| ---- | ------- | -------- | -------------- | -------- |
| 03 | 09 | 01 | 31 | miss (01) |
| 22 | 45 | 22 | 45 | **22** |
| 29 | 36 | 50 | 36 | miss (50) |

**No unique name; fallback correct (6):** 09, 16, 18, 19, 20, 27. `rank-1 or unique` returns no guess here (sides disagree and overlap is not unique), so these are extra misses vs fallback.

**Fallback still wrong (3)** — the cost of always emitting a rank-1:

| True | Left #1 | Right #1 | Fallback (wrong) |
| ---- | ------- | -------- | ---------------- |
| 01 | 01 | 10 | 10 (left was correct) |
| 44 | 18 | 26 | 26 |
| 49 | 48 | 21 | 48 |

Net: unique’s +3 rescues are already inside fallback; its −1 override (22) plus the 6 no-unique fallback hits explain **76% vs 90%**. Same qualitative result as Hawksbill: do not use unique overlap on the live path.

### Zakynthos dual fallback (Aug 2026)

Same protocol as the table (seed 0, 40 pairs, `--bbox-crop`). **10 of 40 pairs disagreed** on rank-1; all **30 agreements were correct** (0 false agreements). Fallback **92.5%** (37/40) — **+6.2 pp** over single-photo mean (86.3%). Guarded RRF conf k=10 matches fallback top-1 (92.5%) with top-3/top-5 at 95.0%.

**Unique top-5 rescued (2)** — true ID is rank-1 on one side and the only shared top-5 name. Fallback also hit these:

| True | Left #1 | Right #1 | Unique / fallback |
| ---- | ------- | -------- | ----------------- |
| t547 | t547 | t499 | t547 |
| t584 | t584 | G17-27 | t584 |

**No unique name; fallback correct (3):**

| True | Left #1 | Right #1 | Fallback |
| ---- | ------- | -------- | -------- |
| G16-43 | G16-43 | beach031 | **G16-43** |
| t459 | t459 | X026 | **t459** |
| t551 | YT008 | t551 | **t551** |

**One-sided rank-1 correct; fallback picked that side (2):**

| True | Left #1 | Right #1 | Fallback |
| ---- | ------- | -------- | -------- |
| CZS20-09 | t516 | CZS20-09 | **CZS20-09** |
| SM19-53 | SM19-53 | G18-04 | **SM19-53** |

**Unique top-5 picked the wrong turtle (2)** — fallback still hit one of them:

| True | Left #1 | Right #1 | Unique (wrong) | Fallback |
| ---- | ------- | -------- | -------------- | -------- |
| CZS20-09 | t516 | CZS20-09 | t521 | **CZS20-09** |
| SM19-53 | SM19-53 | G18-04 | SM21-42 | **SM19-53** |

**Fallback still wrong (3)** — the cost of always emitting a rank-1:

| True | Left #1 | Right #1 | Fallback (wrong) | Correct side |
| ---- | ------- | -------- | ---------------- | ------------ |
| G16-03 | t558 | G16-03 | t558 | right |
| t524 | t524 | t558 | t558 | left |
| t610 | t463 | G16-43 | t463 | right (true ID rank-1 on neither side) |

Net: unique’s +2 rescues are already inside fallback; rank-1-or-unique at **80%** is still below single (86.3%) and fallback (92.5%). Same qualitative result as the other packs.

Reproduce:

```bash
uv run python scripts/eval_miewid_xfeat.py \
  --datasets Zakynthos \
  --data-dir /Users/abui/@code/sides-matching/data \
  --only-cal-shortlist --bbox-crop --shortlist-fraction 0.4 --seed 0
```

(~7.6 min on this Mac, MPS.)

### Production

`POST /api/v1/match/pair` uses **fallback** (`dual_query_prediction` in `app/services/matching/fusion.py`).

- `agreed` is **rank-1 IDs match**, not unique top-5.
- When `agreed`, `confidence` is `1 - (1 - c_a)(1 - c_b)` from the two rival-margin scores.
- When not, `individual_id` / `name` / `species` still come from the stronger rank-1, and `confidence` is that side’s rival-margin. Treat as a suggestion, not an auto-assign.
- Unique top-5 stays in the eval script only (`dual_list_prediction`). Do not put it back on the live path.
- Rank 2+ uses **confidence-weighted RRF with k=10** after that guarded top-1 (see [Amvrakikos merged list](#amvrakikos-merged-list-aug-2026)).

FE contract: [`docs/api/match.md`](api/match.md) (`POST /api/v1/match/pair`).

Reproduce (prints the DUAL L+R table and DISAGREE dump):

```bash
uv run python scripts/eval_miewid_xfeat.py \
  --datasets ReunionHawksbill ReunionGreen Amvrakikos Zakynthos \
  --data-dir /Users/abui/@code/sides-matching/data \
  --only-cal-shortlist --bbox-crop --shortlist-fraction 0.4
```

Zakynthos-only (seed 0, ~7.6 min):

```bash
uv run python scripts/eval_miewid_xfeat.py \
  --datasets Zakynthos --only-cal-shortlist --bbox-crop --seed 0
```

Amvrakikos-only (seed 0, ~15 min):

```bash
uv run python scripts/eval_miewid_xfeat.py \
  --datasets Amvrakikos --only-cal-shortlist --bbox-crop --seed 0
```

---

## Amvrakikos merged list (Aug 2026)

Question: after the guarded fallback **top-1**, does reciprocal-rank fusion improve **top-3 / top-5** of the remaining identities on a bilateral loggerhead pack?

Protocol: same as [Test methodology](#test-methodology), seed **0**, `--bbox-crop`, production 40% shortlist, MiewID-msv3 + XFeat LighterGlue CalShortlist. Merge variants: equal-weight vs confidence-weighted RRF, `k ∈ {5, 10, 20, 60}`. Guarded top-1 is independent of `k` (RRF only sorts the remainder).

### Preflight

Amvrakikos after the bilateral filter is **50 identities / 200 photos**. Each `one_per_side` seed holds out one left and one right per ID, so **50 valid held-out L+R query pairs** exist on seeds 0–4. Pairs were not manufactured from unknown orientations. The merge experiment is **valid**.

### Seed 0 (100 queries, 50 pairs)

| Metric | Value |
| ------ | ----- |
| Single-side mean top-1 | 0.810 |
| Agreement rate | 0.700 (35/50) |
| Agree-only top-1 | 0.700 |
| Fallback top-1 | **0.900** |
| Unique top-5 fire rate | 0.360 |
| Unique top-5 top-1 | 0.300 |
| Rank-1 or unique top-1 | 0.760 |
| Guarded RRF conf k=10 top-1 / top-3 / top-5 | **0.900 / 0.900 / 0.900** |
| Equal-weight RRF k=10 top-1 | 0.900 |
| Agree subset top-1 | 1.000 (35/35) |
| Disagree subset top-1 | 0.667 (10/15) |

Disagreement dump (true \| L#1 \| R#1 \| unique \| fallback): 15 cases. Unique overlap **hurts** here too (`rank1_or_top5@1=0.760` vs fallback **0.900**), same qualitative result as Hawksbill.

### Decision

Confidence-weighted RRF **k=10** matches fallback top-1 (0.900) and does not regress. Top-3 equals top-1 on this seed: the five misses stay misses, so remainder ranking did not recover extra true IDs. Equal-weight k=10 is identical at top-1 because the guarded winner is shared.

**Ship:** keep the validated fallback top-1, then **confidence-weighted RRF k=10** for ranks 2+. Do **not** add a unique-top-5 overlap bonus.

Seeds 1–4 were not re-run (≈15 min/seed). Top-1 of every RRF `k` equals fallback by construction; only remainder order can change. If a later bilateral pack shows remainder RRF regressing vs the stronger side’s original order, drop RRF and keep fallback + stronger-side remainder.

Reproduce:

```bash
uv run python scripts/eval_miewid_xfeat.py \
  --datasets Amvrakikos --only-cal-shortlist --bbox-crop --seed 0
```

---

## Open-set `match_state` gates

Closed-set top-1 (every query identity is in the gallery) does **not** tell you when to say “no reliable match.” `match_state` is an evidence gate with two tests:

1. **Absolute:** top fused score ≥ `MATCH_MIN_FUSED_SCORE` (default **0.03**; disagreement uses `MATCH_PAIR_DISAGREE_MIN_FUSED_SCORE` **0.05**).
2. **Margin:** rival-margin `confidence` ≥ `MATCH_MARGIN_THRESHOLD` (default **0.7**) and `gallery_size >= 2`.

`likely_match` only when both pass, `review` when exactly one passes, `no_reliable_match` when neither. Pair agreement additionally requires **both** side winners to pass their absolute gates.

These defaults are conservative stand-ins for a site-specific open-set split (enrolled identities plus identities held out of the gallery, target ≤5% false-accept). The eval packs above are closed-set, so they cannot fit that FAR. Refit the two thresholds on a labeled unknown pool before treating `has_match` as an auto-assign.

`scripts/eval_miewid_xfeat.py --only-cal-shortlist` now prints a **MATCH_STATE GATES** table (`likely` / `review` / `none` plus closed-set false-accepts: rank-1 wrong but `likely_match`) for single queries and L+R pairs.

### Measured on Reunion Hawksbill (18 Aug 2026, seed 0)

Thresholds were **not** fit on this data. Current defaults on 68 queries / 34 pairs:

| | `likely_match` | `review` | `no_reliable_match` | Wrong @ likely |
|--|---------------:|---------:|--------------------:|---------------:|
| Single | 36 (52.9%) | 30 (44.1%) | 2 (2.9%) | **1/36 (2.8%)** |
| Pair | 26 (76.5%) | 8 (23.5%) | 0 | **1/26 (3.8%)** |

Rank-1 medians: correct fused=0.495 conf=0.79 vs wrong fused=0.145 conf=0.56. Margin sweep (abs=0.03): 0.5→74% prec, **0.7→97%**, 0.9→100% (n=4).

### Top-3 vs top-5 list length (18 Aug 2026)

Closed-set identity recall@k, Mi+LG CalShortlist, full packs. Product default is **3 cards**.

| Dataset | n | @1 | **@3** | @5 | @5−@3 |
|---------|--:|---:|-------:|---:|------:|
| Reunion Hawksbill | 68 | 72.1% | **89.7%** | 89.7% | **0** |
| Reunion Green | 100 | 94.0% | **97.0%** | 99.0% | +2.0 pp |
| Amvrakikos | 100 | 81.0% | **88.0%** | 90.0% | +2.0 pp |
| Zakynthos | 80 | 86.3% | **91.2%** | 91.2% | **0** |

On Hawksbill and Zakynthos, ranks 4–5 never rescue a miss that rank 3 already missed. Eval summary now prints `@3` next to `@1` / `@5`.

### MiewID-only shortlist coverage (19 Aug 2026)

Same split (`one_per_side`, seed 0, `--bbox-crop`). Cosine only — no XFeat. `@k` is identity max-pool recall. `@40%` / `@50%` / `@70%` is **photo-shortlist coverage**: the true turtle has a same-side photo in the top `round(frac × n_same-side)` MiewID ranks (the N that CalShortlist would pass to LighterGlue).

```bash
uv run python scripts/eval_miewid_xfeat.py \
  --datasets ReunionHawksbill ReunionGreen Amvrakikos Zakynthos \
  --data-dir /Users/abui/@code/sides-matching/data \
  --miewid-only --bbox-crop --seed 0 \
  --shortlist-fractions 0.4 0.5 0.7
```

| Dataset | n | Same-side | Identity @1 | @3 | @5 | **@40%** | **@50%** | **@70%** | Dual fallback@1 |
|---------|--:|----------:|------------:|---:|---:|---------:|---------:|---------:|----------------:|
| Reunion Hawksbill | 68 | 34 | 70.6% | 88.2% | 91.2% | **95.6%** (N=14) | 97.1% (N=17) | **100%** (N=24) | 85.3% |
| Reunion Green | 100 | 50 | 94.0% | 98.0% | 99.0% | **100%** (N=20) | 100% | 100% | 96.0% |
| Amvrakikos | 100 | 50 | 56.0% | 74.0% | 79.0% | **95.0%** (N=20) | 97.0% (N=25) | 98.0% (N=35) | 70.0% |
| Zakynthos | 80 | 40 | 86.3% | 91.2% | 91.2% | **93.8%** (N=16) | 96.3% (N=20) | 97.5% (N=28) | 95.0% |

Default `MATCH_SHORTLIST_FRACTION=0.4` already keeps the true photo on **≥93.8%** of queries. Raising N to 50% gains about **+1.5–2.5 pp** coverage (Hawksbill, Amvrakikos, Zakynthos) and **0** on Green. 70% only finishes Hawksbill (100%) and adds **+1 pp** on the loggerhead packs — extra LighterGlue pairs, little extra recall ceiling. The remaining miss after 40% is almost never a shortlist miss on Green; on Hawksbill 3/68 queries (4.4%) drop the true photo before rerank.

**CalShortlist at N=70% vs 40%** (same pipeline, 19 Aug 2026): `--only-cal-shortlist --shortlist-fraction 0.7 --bbox-crop --seed 0`.

| Dataset | N (40% → 70%) | Mi+LG @1 | @3 | @5 | Dual fallback@1 | Agree | s/query |
|---------|---------------|----------:|---:|---:|----------------:|------:|--------:|
| Amvrakikos | 20 → 35 | 81.0% → **82.0%** | 88.0% = 88.0% | 90.0% → 91.0% | **90.0% = 90.0%** | 70% → 72% | 16.8 s |
| Reunion Hawksbill | 14 → 24 | **72.1% = 72.1%** | 89.7% = 89.7% | 89.7% → 91.2% | **85.3% = 85.3%** | 52.9% = 52.9% | 20.2 s |

Widening the shortlist does **not** lift shipped dual fallback. Amvrakikos gains **+1 pp** single-photo top-1; Hawksbill is unchanged at @1/@3. Agree remains 100% precise on both packs. Keep `MATCH_SHORTLIST_FRACTION=0.4`.

---

## Runtime

All times are wall-clock on this Mac (`ML_DEVICE=auto` → **MPS**), gallery already
indexed except the index column. Query time is what a live `/match` would pay
(encode query + score the shortlist). Shortlist N \approx 0.4 \times n_{\text{same-side}}.

### Query (per photo)


| Dataset           | n   | Same-side gallery | N   | **MD+MiewID+XFeat MNN** | **MiewID+LG CalShortlist** | LG / MNN |
| ----------------- | --- | ----------------- | --- | ----------------------- | -------------------------- | -------- |
| Reunion Green     | 100 | 50                | 20  | **0.41 s**              | **30.8 s**                 | ~75×     |
| Reunion Hawksbill | 68  | 34                | 14  | —                       | **17.8 s**                 | —        |
| Amvrakikos        | 100 | 50                | 20  | —                       | **17.9 s**                 | —        |
| Zakynthos         | 80  | 40                | 16  | —                       | **8.1 s**                  | —        |


MNN column: Reunion Green full eval (`eval_miewid_xfeat.py` without `--lighterglue`):
encode MD + MiewID + XFeat, then MNN on **both** MD and MiewID shortlists.
LG column: `--only-cal-shortlist` (`lg_top_k=800`): encode MiewID + XFeat, then
LighterGlue on the MiewID shortlist only. Leave-one-query-out calibrator fit is
**after** this timer.

Hawksbill n=20 smoke with **both** MNN and LG on the same shortlist was **9.2 s/query**
(not the production path).

### Optimized Reunion Green verification (21 Aug 2026)

Full same-side held-out run, seed 0, 50 identities, 100 queries, same-side gallery
size 50, shortlist N=20, and `lg_top_k=800`:

```bash
uv run python scripts/eval_miewid_xfeat.py \
  --datasets ReunionGreen \
  --data-dir /Users/abui/@code/sides-matching/data \
  --only-cal-shortlist --lighterglue --shortlist-fraction 0.4
```

- Index: **11.7 s** for 100 photos.
- Query scoring: **1027.3 s total, 10.27 s/query**.
- Previous full-run measurement: **30.8 s/query**; the new measurement is
  approximately **3.0× faster** on the same MPS Mac.
- MiewID: **94% @1 / 98% @3 / 99% @5**.
- MiewID+LighterGlue: **94% @1 / 97% @3 / 99% @5**.
- Dual fallback: **94% @1** across 50 left/right pairs; agreement rate **88%**.
- Guarded merged list: **94% @1 / 100% @3 / 100% @5**.

The 98%→97% top-3 difference is **not** a before/after optimization regression.
It compares MiewID-only ranking with MiewID+LighterGlue fusion inside the same
optimized benchmark. Serial and optimized execution produced identical match
responses; the execution changes preserve scores, rankings, and match states.

The installed Kornia LightGlue path fails for MPS batches greater than one in
rotary positional encoding. Production therefore uses
`XFEAT_LIGHTERGLUE_BATCH_SIZE=1`; the implementation retains shape-compatible
batching with automatic split fallback for runtimes where batched LightGlue works.

#### Optimization implementation

The matching algorithm is unchanged: MiewID still selects 40% of the same-side
gallery, XFeat+LighterGlue still scores the top 800 keypoints for every shortlisted
photo, and the same calibrators, fusion weights, thresholds, and ranking rules are
used. The optimization changes only how that work is scheduled and reused:

1. **Concurrent cache reads.** Shortlisted XFeat feature files are deserialized with
   a bounded thread pool (`MATCH_PARALLEL_WORKERS`, default 4). Missing cache entries
   are extracted and saved before matching. This overlaps disk and pickle work
   without running concurrent MPS model inference.
2. **CPU candidate parallelism.** On CPU, independent query/candidate LighterGlue
   comparisons run through the same bounded worker pool. The LighterGlue model is
   initialized before workers start to avoid lazy-initialization races.
3. **Shape-compatible LighterGlue batches.** Candidates are grouped by descriptor
   count and processed in chunks controlled by `XFEAT_LIGHTERGLUE_BATCH_SIZE`
   (default 4). Empty candidates return zero without inference. Grouping avoids
   padding, so keypoints and match counts are not changed.
4. **Safe batch fallback.** If an accelerator batch fails from memory exhaustion or
   the installed Kornia batch-shape bug, the chunk is split recursively until it
   succeeds or reaches a single pair. MPS currently uses batch size 1 to avoid the
   failed-attempt overhead; CUDA or a corrected Kornia runtime can use larger batches.
5. **Batched pair-query encoding.** `/match/pair` stacks both query images for one
   MiewID forward and one XFeat feature-extraction forward instead of encoding each
   query separately.
6. **Shared pair search state.** `/match/pair` reads the indexed gallery once and
   reuses it for the left and right searches. Each side still filters its own
   same-side gallery and produces the same independent result before the existing
   dual-result merge.
7. **Legacy cache normalization.** Loaded XFeat tensors are flattened to the current
   unbatched shape and clipped to their common valid feature count before top-k
   selection. This keeps older cache entries compatible without changing valid
   current entries.

Public match response schemas did not change. Unit tests cover batching order,
empty and variable-length features, and existing pair-result behavior. A live
serial/optimized comparison returned byte-for-byte identical JSON. The full test
suite passed (**128 tests**) before the benchmark and server restart.

### Per shortlist pair (isolated)


| Matcher                           | Time / pair     | Notes                                                   |
| --------------------------------- | --------------- | ------------------------------------------------------- |
| XFeat **MNN**                     | **~80 ms**      | `feats @ feats.T`, batched in one matmul                |
| XFeat **LighterGlue** (800 kpts)  | **~0.5–1.5 s**  | 6-layer transformer; **one forward per pair**, no batch |
| XFeat **LighterGlue** (4096 kpts) | **~45 s/query** | Killed; not usable                                      |


Implied LG pair cost from the full packs (includes query encode, so slightly high):
Green ~1.5 s, Hawksbill ~1.3 s, Amvrakikos ~0.9 s, Zakynthos ~0.5 s.
Zakynthos is faster because bbox-cropped heads are smaller after 512×512.

LighterGlue has **no official batched-pair API**. FlashAttention only on CUDA;
MPS runs the slow path. MNN stays a matrix multiply.

### Index (one-time, upload)


| Dataset           | Photos | MiewID + XFeat                            |
| ----------------- | ------ | ----------------------------------------- |
| Reunion Green     | 100    | 12.7 s                                    |
| Reunion Hawksbill | 68     | 10.4 s                                    |
| Amvrakikos        | 100    | 60.4 s (large boat JPEGs before crop)     |
| Zakynthos         | 80     | 15.8 s                                    |


Index is paid once per gallery photo. Query latency is the ops constraint.

### Accuracy vs latency


| Recipe                              | Typical query         | When it wins                                                        |
| ----------------------------------- | --------------------- | ------------------------------------------------------------------- |
| **MiewID cosine only**              | encode only (≪ 0.4 s) | Green / Zakynthos already at the LG ceiling                         |
| **MiewID + XFeat MNN CalShortlist** | **~0.4 s**            | Cheap; can still **regress** Green and Zakynthos                    |
| **MiewID + XFeat LG CalShortlist**  | **8–31 s**            | **Amvrakikos +25 pp** (56% → 81%). Ties MiewID on Green / Zakynthos |


MegaDescriptor is not cheaper at query time in a useful way: MNN CalShortlist is
already dominated by XFeat MNN, not by which global model ran first. MD’s cost is
**wrong candidates in the shortlist**, not extra milliseconds.

---

## Why MegaDescriptor is a poor fit here

### 1. The API protocol is not the MD paper protocol

[Adam et al. (2025)](https://doi.org/10.1016/j.ecoinf.2025.103158) and sides-matching **A CalShortlist** used **opposite-side + query flip**. On that recipe, Reunion Green is about **MD 57% / XFeat 67% / CalShortlist 74%**.

We match **same-side, `flip=False`**. MD was never the right default for that setting. Same-side Reunion Green MD top-1 is **23%**, not 57%.

The 74% figure is **identity recall on a different search**, not a `fused_score` target and not a same-side bar.

### 2. MD does not separate same-side identities well

MegaDescriptor-L-384 is a Swin global embedding trained with ArcFace on WildlifeDatasets packs ([Čermák et al., 2023](https://arxiv.org/html/2311.09118v2); survey: [EmergentMind — MegaDescriptor](https://www.emergentmind.com/topics/megadescriptor)). It produces a **cosine global descriptor**, not local correspondences. It is strong when the cue is **whole-animal appearance** and when **left/right similarity** is exploited via flip.

Same-side sea turtle photo-ID is mostly **head-scale geometry** on one profile. On Reunion (already cropped heads) MD cosine for true same-side pairs sits in a tight, low band and often loses to another turtle. Shortlist recall collapses: if the true ID is outside the MD top 40%, XFeat never sees it.


| Pack              | MD top-1 | MiewID top-1 | Gap    |
| ----------------- | -------- | ------------ | ------ |
| Reunion Green     | 0.23     | 0.94         | −71 pp |
| Reunion Hawksbill | 0.265    | 0.706        | −44 pp |
| Amvrakikos        | 0.24     | 0.56         | −32 pp |
| Zakynthos         | 0.69     | 0.86         | −18 pp |


Zakynthos is the least-bad MD pack (large bbox-cropped heads, distinctive loggerheads). Reunion Green is the worst: 23% top-1 among 50 turtles is far below a usable first-stage ranker.

### 3. Local matching cannot rescue a bad shortlist

MD→XFeat MNN **helps a little** on Reunion (23%→41% Green) because some true IDs are still in the shortlist and scales match. It **hurts Zakynthos** (69%→50%): MD already ranked well; raw XFeat counts override it with accidental matches.

That is the same failure mode as raw MiewID→XFeat MNN (Green 94%→44%). **CalShortlist exists to stop the local matcher from wrecking a good global rank.** It cannot invent candidates MD never retrieved.

### 4. MiewID is a better global model for this task

MiewID-msv3 (EfficientNetV2, 440×440, ArcFace on 64 wildlife re-ID sets, including turtles) produces a same-side embedding space that actually ranks identities. On Reunion Green it is already **94% top-1** with no local matcher.

That succession is the literature default, not a one-off of this eval: [Otarashvili et al. (2024)](https://arxiv.org/abs/2412.05602) train MiewID as the next multispecies descriptor and report **+19.2 pp** average top-1 over MegaDescriptor-L-384 on 33 species MD had not seen ([EmergentMind](https://www.emergentmind.com/topics/megadescriptor)). Same-side turtle heads here are another case where the newer global model is the right first stage.

Use MD as the first stage only if you are reproducing the **opposite-side + flip** paper, not for same-side production search.

---

## Why LighterGlue CalShortlist (not raw XFeat MNN)

XFeat **MNN** = mutual nearest-neighbor descriptor matches (`min_cossim=0.82`), count = score.

XFeat **LighterGlue** = same XFeat keypoints (top 800 by score) + the XFeat-trained LightGlue matcher. Count of confident matches = score. Then **isotonic + PCHIP** on MiewID cosine and on LG counts, fused 0.5(\hat p_{\text{MiewID}} + \hat p_{\text{LG}}) on the shortlist.

That fusion is the WildFusion recipe: treat the foundation embedder as **global cosine only**, then calibrate and average with local matchers ([Cermak et al., 2024](https://arxiv.org/abs/2408.12934); [EmergentMind](https://www.emergentmind.com/topics/megadescriptor)). We keep the calibrator and swap the global model to MiewID because MD’s shortlist is the failure mode, not the fusion math.


| What we tried             | Outcome                                                                                  |
| ------------------------- | ---------------------------------------------------------------------------------------- |
| Raw MNN cascade on MiewID | Destroys easy packs (Green 94%→44%)                                                      |
| MNN CalShortlist          | Fixes most damage; still **regresses** Green (91%) and Zakynthos (74% vs 86% MiewID)     |
| **LG CalShortlist**       | **Does not regress** Green / Zakynthos (ties MiewID). **+25 pp** on Amvrakikos (56%→81%) |


Amvrakikos is boat photos with a head bbox: local scale geometry is informative once the shortlist is MiewID, and LighterGlue is more selective than MNN (lower counts, better pos/neg gap after calibration).

Hawksbill: MNN CalShortlist 73.5% vs LG 72.1% — within noise on n=68; MiewID is already 70.6%.

**Do not rank by raw LG/MNN count.** Always fuse with calibrated MiewID.

[Yesharim et al. (2026)](https://www.sciencedirect.com/science/article/pii/S1574954126003493) rerank by raw ALIKED+LightGlue match count and win, because their global model is weak on frog venters. Copying that *ranking rule* onto turtles is the Green 94%→44% failure. Copy the **architecture** (shortlist + LightGlue-family matcher); keep CalShortlist.

---

## Related literature: Yesharim et al. (2026)

[Yesharim, Perl, Roll, Gafny, Geffen & Ram (2026)](https://www.sciencedirect.com/science/article/pii/S1574954126003493), *Near-perfect photo-ID of the Hula painted frog with zero-shot deep local-feature matching*, *Ecological Informatics* 98:103942 ([doi:10.1016/j.ecoinf.2026.103942](https://doi.org/10.1016/j.ecoinf.2026.103942); [arXiv:2601.08798](https://arxiv.org/abs/2601.08798)).

Closed-set photo-ID on **191 Hula painted frogs** (ventral spots, 1,232 labelled images). Same *Ecological Informatics* venue as the turtle opposite-profile paper ([Adam et al., 2025](https://doi.org/10.1016/j.ecoinf.2025.103158)).


| Their result (journal)                                                | What it means for this eval                                                             |
| --------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| ALIKED + LightGlue **~99.8%** top-1 zero-shot                         | Local geometry can beat embeddings when the cue is a repeatable spot pattern            |
| MiewID-msv3 **~10.5%** zero-shot / **~62%** fine-tuned                | Global models can fail on a taxon they were not trained for                             |
| Fine-tuned MiewID top-*k* → ALIKED+LightGlue **~99%**, ~6 h → ~40 min | **Shortlist + learned local matcher** is how you keep local accuracy at query-time cost |
| Rank by **raw** high-confidence match count                           | Works on frogs; **fails** on same-side turtles unless fused (Green 94%→44% raw MNN)     |



|                  | Yesharim et al. 2026             | This eval / `/api/v1/match`                               |
| ---------------- | -------------------------------- | --------------------------------------------------------- |
| Taxon / view     | Frog venter, masked/cropped      | Sea turtle **same-side** head profile                     |
| Global           | Fine-tuned MiewID (weak alone)   | Frozen **MiewID-msv3** (strong on Reunion/Zakynthos)      |
| Local            | **ALIKED + LightGlue**           | **XFeat + LighterGlue** (`top_k=800`)                     |
| Fusion           | Raw local count on the shortlist | **Isotonic + PCHIP CalShortlist**                         |
| Where local wins | Almost every query               | **Amvrakikos** (+25 pp). Ties MiewID on Green / Zakynthos |


So the citation supports **why we shortlist with MiewID and rerank with a LightGlue-family matcher**. It does not support dropping MiewID or ranking turtles by raw match count.

---

## Production implications

Shipped on `/api/v1/match`: MiewID-msv3 index + query, same-side gallery, XFeat **LighterGlue** CalShortlist. JSON uses `global_score` (MiewID cosine) and `local_match` (LighterGlue count). Re-index photos after the 2152-d migration.

Shipped on `/api/v1/match/pair`: same CalShortlist per photo, then **rank-1 agree else higher-confidence rank-1**, remainder via **confidence-weighted RRF k=10**. Unique top-5 overlap is eval-only — it was **worse than a single photo** on Reunion Hawksbill (67.6% vs 72.1%; fallback **85.3%**) and on Amvrakikos seed 0 (30% vs fallback 90%). See [Dual L+R pair matching](#dual-lr-pair-matching) and [Amvrakikos merged list](#amvrakikos-merged-list-aug-2026).

Still open:

1. **Crop** Amvrakikos/Zakynthos-style full frames to a head box (eval has `--bbox-crop`; production match does not).
2. **Re-export calibrators** with LighterGlue counts (`export_miewid_calibration_pairs.py` now uses LG). Current `.data/models/calibrators/miewid` from the MNN npz is a stand-in.
3. Keep treating `fused_score` as a **rank key**, not a 0–1 confidence UI.

## References

- Adam, L., Papafitsoros, K., Jean, C., Rees, A. F., & Čermák, V. (2025). Exploiting facial side similarities to improve AI-driven sea turtle photo-identification systems. *Ecological Informatics*, *89*, 103158. [https://doi.org/10.1016/j.ecoinf.2025.103158](https://doi.org/10.1016/j.ecoinf.2025.103158)
- Čermák, V., Picek, L., Adam, L., & Papafitsoros, K. (2023). WildlifeDatasets: An open-source toolkit for animal re-identification. [https://arxiv.org/abs/2311.09118](https://arxiv.org/abs/2311.09118)
- Cermak, V., et al. (2024). WildFusion: Individual animal identification with calibrated similarity fusion. [https://arxiv.org/abs/2408.12934](https://arxiv.org/abs/2408.12934)
- EmergentMind. (2026). MegaDescriptor: Wildlife re-ID foundation. [https://www.emergentmind.com/topics/megadescriptor](https://www.emergentmind.com/topics/megadescriptor)
- Otarashvili, L., Subramanian, T., Holmberg, J., Levenson, J. J., & Stewart, C. V. (2024). Multispecies animal re-ID using a large community-curated dataset. [https://arxiv.org/abs/2412.05602](https://arxiv.org/abs/2412.05602)
- Yesharim, M., Perl, R. G. B., Roll, U., Gafny, S., Geffen, E., & Ram, Y. (2026). Near-perfect photo-ID of the Hula painted frog with zero-shot deep local-feature matching. *Ecological Informatics*, *98*, 103942. [https://www.sciencedirect.com/science/article/pii/S1574954126003493](https://www.sciencedirect.com/science/article/pii/S1574954126003493) (doi:[10.1016/j.ecoinf.2026.103942](https://doi.org/10.1016/j.ecoinf.2026.103942))
