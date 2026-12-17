# Run 135 report: order of the per-class offsets and the per-day correction (17 December 2026)

Protocol: `AMENDMENT.md` (commit 12c3428, written before computation). Code: `run135.py`. Outputs: `metrics.json`, `run.log`, `work_predictions_<seed>.csv` (not committed).

## Result

**Verdict: the order makes no detectable difference.**

On the 55-day pool, applying the offsets before calibration and the per-day correction (arm B) instead of after (arm A, frozen NAMED) changed pooled out-of-fold macro-F1 by:
- **+0.04** (95% interval −0.43 to +0.70) on fold assignment seed 42, the primary outcome;
- **+0.02** (−0.47 to +0.69) on seed 44.

Intervals come from a paired bootstrap over days (2,000 draws, seed 42).

| Fold assignment | Macro-F1 A (frozen) | Macro-F1 B (reverse) | B − A | Crops fixed / broken | Accuracy A → B | ECE A → B |
|---|---:|---:|---|---|---|---|
| seed 42 | 94.47 | 94.51 | +0.04 (−0.43 to +0.70) | 172 / 180 | 95.36 → 95.34 | 0.0070 → 0.0050 |
| seed 44 | 94.12 | 94.14 | +0.02 (−0.47 to +0.69) | 214 / 257 | 95.01 → 94.90 | 0.0090 → 0.0083 |

ECE is the expected calibration error over 15 equal-width bins, computed on each arm's final probabilities.

## Reproduction check (gate): passed

Arm A reproduced the stored A10 prediction of every crop in all ten outer folds, with 0 mismatches. Its pooled scores, 94.47 and 94.12, equal the cross-validated NAMED scores reported for run 121 and in the manuscript.

## Details

- **Alpha:** arm B chose an equal or larger alpha in every fold, meaning a stronger pull toward the training mix. Arm A chose 25 to 400, arm B 100 to 400.
- **Temperature:** arm B's fitted BCTS temperature was 0.991 to 1.034.
- **Changed crops:** 31 to 157 per fold.

## Reading

- **Ranking:** the order does not move macro-F1, and the two arms fix and break about the same number of crops.
- **Calibration:** the reverse order is slightly better calibrated (lower ECE) at almost the same accuracy.
- **NAMED:** stays frozen as specified, with the offsets applied after the correction.

## Scope and limits

- **Post hoc, reused data:** a sensitivity analysis on pool days that informed NAMED's design.
- **Not scored:** no sealed day and no external set.
- **Sealed-data lock:** no reserved ROI set, split manifest or run 097 file was read. `run135.py` reads only run 121's stored pool files and refuses locked paths.
- **Arms tested:** only the two orders. Placing the offsets between calibration and EM was not tested.
