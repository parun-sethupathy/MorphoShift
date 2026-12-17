# Run 126: freeze of v3.2 (freeze amendment, 11 December 2026)

Written after the run 121 arm A10 decision (adopted, `metrics_a10.json`) and before any v3.2 post-processing parameter is fitted on all rows.

**Authority.** On 11 December 2026 the author asked to freeze A10 as v3.2.

## What is frozen

**v3.2 = A10 = the frozen v3 model plus a post-processing layer.**
- **Model.** The v3 model is reused unchanged from run 122: `v3_bundle.joblib` (EBM, residual Ridge and PCA) and the three final estimators.
  - These files are not copied or refitted. They are referenced by the SHA-256 values in run 122 `frozen.json`, and those hashes must recompute before any of them is loaded.
  - The bundle's own `offsets` field is v3's and is not used by v3.2.
- **Post-processing layer,** stored as plain JSON (`v3_2_postproc.json`, no pickle):
  - the BCTS temperature T and the 15 class biases b;
  - the source prior π_s;
  - the EM Dirichlet strength α;
  - the 15 refitted offsets;
  - the class order;
  - the adaptation unit, which is the day group.
- **Prediction for a batch of one day's crops:**
  1. v3's probabilities before the offsets;
  2. softmax(log p / T + b);
  3. per-day EM with α toward π_s;
  4. plus offsets;
  5. argmax.

## How the layer is fitted

The layer is fitted by `morphoshift.prior_shift.fit_fold`, unchanged. Its inputs are:
- the seed-42 five-fold out-of-fold probabilities of v3 before the offsets (`proba_base` in run 121 `a8_42_<k>.npz`), over all 36,983 pool crops;
- their labels and day groups.

The seed-42 outer folds play the role of the inner folds of the full fit. This is the same full-data analogue that run 122 used for v3's offsets, and it adds no model fit. π_s is the class frequency over all 36,983 crops.

## Checks

1. **Reproduction.** The freeze code, run as one fold, must reproduce the run 121 A10 seed-42 fold-0 predictions (`oof_a10_42.csv`) exactly:
   - fit the layer on the cached inner probabilities `a8in_42_0_<i>`;
   - apply it to fold 0's `proba_base`.

   Any difference stops the freeze.
2. **Stored-model path.** Run 122's hashes must recompute before its bundle and estimators load. v3's probabilities are then computed through run 122's `predict_v3` path, with the final estimator. In-sample, they must equal the probabilities given by run 122's own path, and the v3 predictions must match run 122's recorded in-sample sanity macro-F1 (96.48). v3.2 in-sample macro-F1 is logged as a sanity check only, never as a performance number.
3. **Layer sanity.**
   - T is finite and positive.
   - Applying the layer to the out-of-fold probabilities it was fitted on gives the in-sample fitting score that `fit_fold` reports.
4. **Hashes.** `frozen.json` records the SHA-256 of:
   - this amendment;
   - `run.py`;
   - `v3_2_postproc.json`;
   - the code files the run imports, including `morphoshift/`;
   - the run 122 model files it relies on;
   - the input caches it reads.

## Performance on record

v3.2's only performance numbers are the run 121 A10 cross-validation results:
- seed 42: macro-F1 94.47, accuracy 95.36, balanced accuracy 94.49;
- seed 44: macro-F1 94.12, accuracy 95.01, balanced accuracy 94.35.

They are copied, not recomputed, and labelled **selected after seeing results**.

v3.2 is transductive within a day: a day's crops must be classified together as one batch. It has no held-out number. A first held-out number needs fresh labelled data and its own dated amendment.

## What this run does not do

- No reserved, sealed, DAPlankton, SYKE 2022, SEA or WHOI 2014 crop is read or scored.
- No earlier run folder, hash-locked file or earlier `frozen.json` is edited.
- v3 (run 122) stays frozen, and all its numbers stand.
