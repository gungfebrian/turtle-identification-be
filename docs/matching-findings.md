# Same-side matching findings (Aug 2026)

**Production `/api/v1/match` uses MiewID-msv3 + XFeat LighterGlue CalShortlist.** Numbers below use the [Test methodology](#test-methodology) unless a table says otherwise.

---

## Headline

On this same-side protocol, **MegaDescriptor-L-384 is a weak global ranker**. **MiewID-msv3** is the better first stage. The best local rerank we measured is **MiewID shortlist → XFeat + LighterGlue → isotonic+PCHIP CalShortlist** (not raw match-count cascade).

That two-stage shape (global shortlist, then a learned local matcher) is the same class of pipeline [Yesharim et al. (2026)](https://www.sciencedirect.com/science/article/pii/S1574954126003493) used for Hula painted-frog photo-ID. Their numbers do **not** transfer: on frogs, zero-shot local matching dominates MiewID; on these turtle packs, MiewID is already strong and local matching only pays after calibration (see [Related literature](#related-literature-yesharim-et-al-2026)).

For **two photos of the same turtle** (`POST /api/v1/match/pair`), the closed-set winner is **rank-1 agree, else the higher-confidence rank-1**. Unique top-5 overlap looks like a rescue and **loses** accuracy on Reunion Hawksbill (see [Dual L+R pair matching](#dual-lr-pair-matching)).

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

Hawksbill is the decision pack (hardest). Green saturates; a 20-ID Green slice is too easy to choose a rule.

| Dataset | IDs (pairs) | Single mean | Agree-only | Unique top-5 | Rank-1 or unique | **Fallback** |
| ------- | ----------- | ----------- | ---------- | ------------ | ---------------- | ------------ |
| Reunion Hawksbill | 34 | 72.1% | 52.9% (18/34) | 38.2% | 67.6% | **85.3%** |
| Reunion Green | 50 | 94.0% | 88.0% (44/50) | — | — | **94.0%** |
| Reunion Green (20-ID smoke) | 20 | 100% | 100% | 20% | 100% | **100%** |

Read it this way:

- **Fallback is the only dual rule that beats a single photo**, and only on Hawksbill (**+13 pp**). On Green it **ties** single (94%) — two photos do not raise closed-set top-1 when MiewID is already easy.
- **Agree-only is high precision, low recall.** Hawksbill 18/18 agreements were correct; Green 44/44 were correct (**0 false agreements** on both packs). Forcing agreement drops Hawksbill to 52.9% and Green to 88%. Use it if the product would rather say “no ID” than guess.
- **Unique top-5 is not a rescue.** On Hawksbill it fires on 47.1% of pairs but is only correct 38.2% of the time. Combined with shared rank-1 it is **67.6% — worse than a single photo**. On Green-20 it looks like 20% because a correct pair often shares **two** names in both top-5s (Alex *and* a distractor), so the overlap is not unique.
- Do not pick a rule from Green-20. Rank-1 already always agreed there.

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

### Production

`POST /api/v1/match/pair` uses **fallback** (`dual_query_prediction` in `app/services/matching/fusion.py`).

- `agreed` is **rank-1 IDs match**, not unique top-5.
- When `agreed`, `confidence` is `1 - (1 - c_a)(1 - c_b)` from the two rival-margin scores.
- When not, `individual_id` / `name` / `species` still come from the stronger rank-1, and `confidence` is that side’s rival-margin. Treat as a suggestion, not an auto-assign.
- Unique top-5 stays in the eval script only (`dual_list_prediction`). Do not put it back on the live path.

FE contract: [`docs/api/match.md`](api/match.md) (`POST /api/v1/match/pair`).

Reproduce (prints the DUAL L+R table and Hawksbill DISAGREE dump):

```bash
uv run python scripts/eval_miewid_xfeat.py \
  --datasets ReunionHawksbill ReunionGreen \
  --data-dir /Users/abui/@code/sides-matching/data \
  --only-cal-shortlist --bbox-crop --shortlist-fraction 0.4
```

Amvrakikos / Zakynthos were not run as dual pairs. Do not assume the Hawksbill +13 pp transfers there.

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

Shipped on `/api/v1/match/pair`: same CalShortlist per photo, then **rank-1 agree else higher-confidence rank-1**. Unique top-5 overlap is eval-only — it was **worse than a single photo** on Reunion Hawksbill (67.6% vs 72.1%; fallback **85.3%**). See [Dual L+R pair matching](#dual-lr-pair-matching).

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

