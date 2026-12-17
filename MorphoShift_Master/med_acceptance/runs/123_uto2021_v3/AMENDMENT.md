# Run 123: cross-site check of the frozen v3 on SYKE Utö 2021 (second use; amendment, 11 December 2026, about 05:50 IST)

Written before any v3, LIB-R4 v2 or IMG092+A6 prediction on Utö exists.

**Authority.** The author asked on 10 December 2026 for unattended overnight work without permission requests. "The Utö 2021 second-use check" was already on the sprint's list of remaining work (`PROGRESS.md`).

## Status of the data

SYKE Utö 2021 is **not fresh**. It was scored in run 099, used for calibration in run 102, and used for 20-crop smoke tests in run 117. No sprint decision in run 121 or run 122 was made on it, and no model is refitted, tuned or calibrated on it here. Its numbers are therefore a **second-use cross-site check**, not a held-out confirmation, and every report labels them so.

It is not on the list of spent data that must never be rescored (Med reserved/sealed test, SYKE 2022, DAPlankton FlowCam, SEA IFCB, WHOI 2014). SYKE 2022 stays untouched.

## Design (copied from run 099, unchanged)

- **Cohort:** the run 099 members, 36,922 crops in 58 bins.
- **Classes:** the run 099 taxonomy mapping to 4 Med classes (Cryptophyceae, Centric_diatoms, Pyramimonas_spp, Chaetoceros_spp). Models predict all 15 classes, and a prediction outside the 4 counts as wrong.
- **Primary metric:** macro-F1 over the 4 classes.
- **Intervals:** the run 099 bin-paired bootstrap (2,000 bin draws, seed 42), using its §4.1 interval code.

## Models

| Model | Source |
|---|---|
| **v3** | run 122 `v3_bundle.joblib` and estimators, via run 122 `predict_v3` |
| **IMG092+A6** | run 122 `image_head.joblib`, on the 8-view averaged Swin features `x8` built with `morphoshift/views.py` |
| **LIB-R4 v2** | run 108 `models.joblib`, with the run 117 input builder |
| LIB-R4, IMG092, REF044 | run 099 `predictions.csv`, as stored |

All models are frozen: no refit, tuning or calibration. The run 122 per-class offsets are part of v3 and are applied unchanged.

## Comparisons (paired, macro-F1, 95% interval)

1. **v3 − LIB-R4 v2:** the sprint's effect, cross-site.
2. **v3 − LIB-R4.**
3. **IMG092+A6 − IMG092:** the sprint's image-head effect, cross-site.
4. **IMG092+A6 − v3.**

**Reading, fixed now.** For comparisons 1 and 3:
- if the lower bound is above 0, the gain **transfers**;
- if the interval includes 0, there is **no evidence of transfer**;
- if the upper bound is below 0, it is a **cross-site regression**.

Neither outcome changes any frozen model.

**Also reported:**
- accuracy, ECE (15 bins) and Brier for each model;
- per-class F1;
- the share of predictions outside the 4 classes;
- the run 099 sensitivity S1 (3 classes, Centric dropped).

One component diagnostic is reported for information: v3 without offsets (pre-offset argmax). The offsets were tuned to Med class frequencies.

## Checks

1. **Pipeline reproduction.** Recomputing IMG092 from freshly extracted Swin `x` must give at least 99.5% agreement with run 099's stored IMG092 predictions. Recomputing LIB-R4 v2's inputs must match run 117's smoke-test values on its 20 crops. A failure stops the run.
2. **Coverage.** All 36,922 crops are predicted by every model, with 0 load failures, or each failure is counted.
3. **Hashes.** The run 122 and run 108 hashes recompute before use. No earlier run file is edited.
