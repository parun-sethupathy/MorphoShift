# Run 122: freeze of v3 (freeze amendment, 10 December 2026, about 23:55 IST)

Written before the arm A8 seed-44 result is known, and before any v3 model is fitted.

**Authority.** The author asked on 10 December 2026 for the sprint to run unattended overnight without asking for permission. The freeze was already the planned next step, after the run 121 arms.

## What is frozen

**Our model, v3.** The configuration that the run 121 section 5 rule has adopted when this run starts. It is read mechanically from the run 121 decisions:
- If `metrics_a8.json` records A8 as adopted (Addendum J), v3 = **A0 + A4 + A6 + A5**:
  - LIB-R4 v2 inputs (run 108);
  - EBM with `outer_bags=16` and `interactions=10`;
  - the residual Ridge and PCA(k=4) fitted on `x8` (8-view averaged Swin features), with the estimators keeping `x`;
  - per-class log-probability offsets.
- Otherwise, v3 = **A0 + A5**: LIB-R4 v2 with per-class offsets.

**Image head.** IMG092+A6, adopted in run 121 stage 7. That is StandardScaler + LogisticRegression(C=1, balanced) on `x8`, with the run 044 augmentation views as in run 121 `run_a6.py`.

**Fitting rows.** All 36,983 crops of the 55-day pool (run 094 training plus development days). The Med reserved test is spent and is never read.

**Procedure.** The code path is the run 121 fold code, with fitting rows = all pool rows. No new modelling choice is made. Each step follows the existing code:
1. **Head input estimates.** Cross-fitted estimates on all rows, produced the way `arms.estimate_fold` produces them for a fold's fitting rows. A final estimator is fitted on all rows and stored for future assessment.
2. **Residual, gaps, interactions, monotonisation and weights.** Exactly as in the CV folds.
3. **A5 offsets.** Chosen by the Addendum F coordinate ascent on the seed-42 five-fold out-of-fold pre-offset log-probabilities of the v3 configuration, over all 36,983 rows. These are the `proba_base` arrays in the run 121 caches. The seed-42 outer folds play the role of the inner folds of the full fit. This is the full-data analogue of Addendum F and adds no extra fit.

## Checks

1. **Reproduction.** The freeze code, run as one fold (fit on seed-42 folds ≠ 0, assess fold 0, offsets from the cached fold), must reproduce the run 121 seed-42 fold-0 predictions of the v3 configuration exactly. Any difference stops the freeze.
2. **Model shape.** The fitted EBM must have every pair in the run 105 allowed groups, 0 non-monotone declared curves, and pass `check_binning`.
3. **In-sample sanity.** In-sample macro-F1 is logged as a sanity check only, never as a performance number.
4. **Hashes.** `frozen.json` records the SHA-256 of this amendment, `run.py`, every stored model file, and every code file the fit imports, including `morphoshift/`.

## Ablation (CV, seed 42, for information)

Leave-one-component-out against the v3 configuration, using run 121 caches wherever they exist:
- If v3 = A0+A4+A6+A5:
  - **without A5:** the same folds' `proba_base`, so no fit is needed;
  - **without A4:** A0+A5+A6, from the run 121 stage 7 caches;
  - **without A6:** A0+A4+A5. This is new: inner fits plus outer fits with `n_jobs=4`, at most 2 processes.
- If v3 = A0+A5: **without A5** is A0, from cache.

Each component's contribution is reported as macro-F1, accuracy and balanced accuracy with the paired day-block bootstrap 95% interval. Addendum J asks the ablation to show that A4 and A6 each contribute. If either contribution's interval includes 0, that is reported plainly, and v3 is not changed after the fact.

## What this run does not do

- It produces no held-out number. v3's first held-out number needs fresh labelled data and its own dated amendment.
- No reserved, sealed, DAPlankton, SYKE 2022, SEA or WHOI 2014 crop is read or scored.
- No earlier run folder, hash-locked file or earlier `frozen.json` is edited. LIB-R4 (run 096) and LIB-R4 v2 (run 108) stay frozen, and all their numbers stand.
