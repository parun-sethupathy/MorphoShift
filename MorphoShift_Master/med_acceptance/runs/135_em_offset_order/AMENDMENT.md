# Run 135: order of the per-class offsets and the per-day correction (amendment, 17 December 2026)

Written and committed before any number of this run is computed.

## Question

NAMED (v3.2, frozen in run 126) applies the per-class offsets after its per-day correction: base log-probabilities, then bias-corrected temperature scaling (BCTS), then per-day expectation-maximisation (EM) prior correction, then offsets. The offsets were fitted on uncorrected probabilities, so applying them after the correction may partly repeat it. The manuscript calls this order an untested design choice. This run asks whether the reverse order changes cross-validated performance on the 55-day pool.

## Data (pool only; sealed-data lock)

All inputs are stored files of run 121, read only:
- `work/oof_a10_42.csv` and `work/oof_a10_44.csv`: ROI, day_group, fold and class of the 36,983 pool crops, in pool order.
- `work/cache/a8_<seed>_<k>.npz`: field `proba_base` (A8 probabilities before the offsets) and `rows` (outer rows).
- `work/cache/a8in_<seed>_<k>_<i>.npz`: inner out-of-fold probabilities of A8.
- `work/cache/a10_<seed>_<k>.npz`: stored A10 predictions and fitted values, used only for the reproduction check.

The run does not call `data.load_pool`, `S.inputs` or anything else that reads the split manifest, the reserved ROI set or the run 097 folder. It refuses any path containing `reserved`, `097_` or `split_manifest`. No EBM, estimator or image model is refitted. The hash-locked `morphoshift` package is imported, not edited.

## Arms (per outer fold, fitted on that fold's inner out-of-fold crops only)

- **A, frozen order:** `prior_shift.fit_fold` and `prior_shift.predict_batch`, unchanged. BCTS, then per-day EM with alpha chosen from {0, 25, 50, 100, 200, 400, 800, inf} by inner macro-F1 after offsets (ties to the larger alpha), then offsets fitted by `offsets.coordinate_ascent` on the corrected inner probabilities.
- **B, reverse order:** first offsets fitted by `offsets.coordinate_ascent` on the inner base log-probabilities. Then BCTS fitted (`prior_shift.bcts_fit`) on the offset-adjusted inner log-probabilities. Then per-day EM, with alpha chosen from the same grid by inner macro-F1 (ties to the larger alpha). Prediction: base log-probabilities plus offsets, then BCTS, then per-day EM, then argmax.

Both arms use the frozen training mix of the fold's inner crops as the source prior, and each day's crops form one batch.

## Reproduction check (gate)

Arm A must reproduce the stored A10 prediction of every crop in all ten outer folds (two fold assignments, five folds each). If any crop differs, the run stops and reports the mismatch, and no comparison is reported.

## Outcomes

- **Primary:** pooled out-of-fold macro-F1 of B minus A on fold assignment seed 42, with a paired bootstrap over days (2,000 draws, seed 42).
- **Secondary:**
  - the same on fold assignment seed 44;
  - accuracy;
  - expected calibration error (15 equal-width bins) of the final probabilities;
  - the alpha chosen per fold;
  - the number of crops whose prediction changes.

## Decision rule

- **Reverse order better:** the seed-42 interval lies above 0 and the seed-44 point estimate is positive.
- **Frozen order better:** the seed-42 interval lies below 0 and the seed-44 point estimate is negative.
- **Otherwise:** the order makes no detectable difference.

## Labelling and consequences

The pool days informed NAMED's design, so this is a post hoc sensitivity analysis on reused data. NAMED stays frozen whatever the result, and no sealed or external set is scored. The manuscript will report the result in one sentence of Methods 3.7, replacing "the order ... was not tested", with details in Online Resource 1.
