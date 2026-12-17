# Run 121 stage 15: arm A9 (pair specialists over A8)

**Decision:** A9 against A8: **not adopted** (seed 44 not run (futility stop, Addendum K): fails 1_seed42_gain_ge_0.30, 3_seed42_lower_bound_gt_-0.25, 4_fixes_gt_breaks_seed42). Our model's configuration is A8.

**Post-hoc selection (Addendum K):** the three pairs were chosen by looking at A8's cross-validation errors on the same folds that judge A9. If adopted, A9 is labelled **selected after seeing results**, and it would rest on cross-validation alone, since no external test remains.

A9 = A8 + three binary EBM specialists (`outer_bags=16`, up to 10 interactions on A8's allowed group pairs). Each reads A8's named inputs plus 4 residual components of `x8` fitted on the pair's training crops. A crop is routed only if A8's top two classes after offsets are exactly the pair; it takes the first class if the specialist logit plus a bias c_ab is above 0. The biases are chosen on A8's inner folds.

Scores are on pooled out-of-fold predictions of the 55-day pool (36,983 crops), 15 classes. Intervals are paired day-block bootstrap 95% intervals (2,000 resamples, seed 42).

## Rule outcomes (section 5, against A8)

| Rule | Outcome |
|---|---|
| 1_seed42_gain_ge_0.30 | **fail** |
| 2_seed44_gain_gt_0 | not run (seed 44 not run) |
| 3_seed42_lower_bound_gt_-0.25 | **fail** |
| 4_fixes_gt_breaks_seed42 | **fail** |
| 5_noise03_drop_rise_le_0.50 | pass |
| 6_residual_share_le_10pct | pass |

- Seed-42 gain: -0.2026 (95% interval -0.4524 to -0.0097).
- Seed-44 gain: not run (futility stop, Addendum K).
- Fixes and breaks (seed 42): 267 and 360.
- noise03 drop rise (seed 42): +0.0360 (limit +0.50).
- Residual decision share (seed 42): 8.67% (budget 10.00%).

## Scores

| Configuration | Seed | Macro-F1 | Accuracy | Balanced accuracy |
|---|---|---|---|---|
| A8 | 42 | 93.7956 | 94.8219 | 93.8774 |
| A9 | 42 | 93.5930 | 94.5705 | 93.8277 |

| Seed | A9 gain (95% interval) | Fixes | Breaks | Net |
|---|---|---|---|---|
| 42 | -0.2026 (-0.4524 to -0.0097) | 267 | 360 | -93 |

## Per-class F1

| Class | A8 (42) | A9 (42) | Change (42) |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 98.7524 | 98.7524 | +0.0000 |
| Centric_diatoms | 93.3174 | 93.8391 | +0.5216 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 66.1017 | 62.0630 | -4.0387 |
| Chaetoceros_spp | 94.5638 | 93.9024 | -0.6614 |
| Cryptophyceae | 97.6155 | 97.6155 | +0.0000 |
| Haslea_silbo | 99.6904 | 99.6904 | +0.0000 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 97.2690 | 97.2690 | +0.0000 |
| Leptocylindrus_spp | 93.3723 | 93.4426 | +0.0704 |
| Proboscia_spp._Rhizosolenia_spp | 91.5888 | 91.6274 | +0.0386 |
| Prorocentrum_redfieldii | 99.2532 | 99.2532 | +0.0000 |
| Pyramimonas_spp | 90.7119 | 90.7119 | +0.0000 |
| Scrippsiella_acuminata_like | 93.7398 | 94.7705 | +1.0306 |
| Tenuicylindrus_belgicus | 96.3676 | 96.3676 | +0.0000 |
| Thalassionema_spp | 98.5115 | 98.5115 | +0.0000 |
| Thalassiosira_gravida | 96.0790 | 96.0790 | +0.0000 |

Per-class F1 is for interpretation only; adoption follows the rule.

## Pairs: errors and routed crops

Errors are crops of one class of the pair predicted as the other, over all crops. Fixes and breaks are among routed crops.

| Seed | Pair | A8 errors | A9 errors | Change | Routed | Routed, true class in pair | Changed | Fixes | Breaks | Residual flips |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | C. curvisetus vs Chaetoceros spp | 704 | 826 | +122 | 9,017 | 8,994 | 399 | 136 | 258 | 335 |
| 42 | Leptocylindrus vs Proboscia/Rhizosolenia | 222 | 219 | -3 | 3,562 | 3,545 | 156 | 77 | 74 | 96 |
| 42 | Centric diatoms vs Scrippsiella | 132 | 106 | -26 | 1,978 | 1,964 | 87 | 54 | 28 | 34 |

Routed crops under noise03 (training crops only): seed 42: 6,704, 2,309, 1,366 (pair order as above).

## Residual decision share

| Seed | Configuration | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean |
|---|---|---|---|---|---|---|---|
| 42 | A8 | 8.23% | 7.64% | 7.20% | 7.62% | 6.87% | 7.52% |
| 42 | A9 | 9.06% | 9.02% | 8.54% | 8.36% | 8.37% | 8.67% |

- Seed 42: 14,557 routed crops, of which 465 (3.19%) flip when the specialist's residual terms are zeroed; A8's mean share on the routed crops is 7.75%.

A8's per-crop value is a continuous share of absolute term contributions, not a yes/no indicator. A routed crop therefore takes the larger of that share and the flip indicator (0 or 1); every other crop keeps A8's share. The mean over crops is judged against the budget.

## noise03 drop

| Seed | A8 | A9 | Rise |
|---|---|---|---|
| 42 | 1.5740 | 1.6100 | +0.0360 |

The drop is clean minus noise03 macro-F1 on the 27,385 training crops with a noise03 view. Estimated concepts and residual features stay clean under noise03 (run 105 harness).

## Gap to IMG092+A6 (image head minus the configuration; positive favours the image head)

| Configuration | Seed 42 |
|---|---|
| A8 | +3.3106 (2.7838 to 4.3507) |
| A9 | +3.5132 (3.0724 to 4.5099) |

IMG092+A6 macro-F1: seed 42 97.1062.

## Biases and specialists per fold, seed 42

| Fold | c (C. curvisetus vs Chaetoceros spp) | c (Leptocylindrus vs Proboscia/Rhizosolenia) | c (Centric diatoms vs Scrippsiella) | Inner macro-F1 before | Inner after | Routed | Interactions |
|---|---|---|---|---|---|---|---|
| 0 | -1.5 | -0.1 | +0.9 | 91.8114 | 92.4529 | 2,239, 619, 434 | 10, 10, 10 |
| 1 | -1.1 | -0.4 | +1.2 | 92.8409 | 93.5231 | 1,591, 444, 376 | 10, 10, 10 |
| 2 | -1.5 | +0.0 | +2.0 | 93.6750 | 94.2200 | 1,818, 694, 546 | 10, 10, 10 |
| 3 | -1.2 | -0.2 | +2.0 | 92.5311 | 93.3269 | 2,117, 615, 453 | 10, 10, 10 |
| 4 | -1.3 | +0.1 | +1.9 | 93.2304 | 94.1071 | 1,252, 1,190, 169 | 10, 10, 10 |

## Reproduction check

A8 was refitted on 5 outer folds. Predictions that differ from the cached A8: 0 clean, 0 noise03.

## Limits

- A9 is selected after seeing results if adopted (Addendum K). The seed-44 rule is only a partial check against this bias.
- Only the first class's monotone declarations are applied to a specialist, because the binary logit is that class's score. In the first two pairs the second class declares the same direction on the same input, which cannot hold at the same time. The second class's other declarations (Solidity for Chaetoceros spp and for Scrippsiella) do not conflict but are not applied either.
- Inner routing uses the A8 inner probabilities with the offsets that were chosen on those same inner scores.
- Inner scores use the Addendum D approximation (fit-side estimates for inner assessment rows).
- noise03 views exist only for training crops.
- No multiplicity correction. No reserved crop was read.
- Seed 44 not run (futility stop, Addendum K); rule 2 not evaluated.

## Desktop verification (11 December 2026)

The desktop recomputed seed 42 independently from `work/oof_a9_42.csv` and `work/oof_a8_42.csv`, using its own script with sklearn and its own day-block bootstrap.

- **Inputs.** 36,983 rows and no reserved ROIs. The A8, A8_noise03, fold and class columns match `oof_a8_42.csv` row for row; A8_noise03 is blank in the same 9,598 rows of both files.
- **Scores.** A8 93.7956 and A9 93.5930 macro-F1. Accuracy 94.82 and 94.57, balanced accuracy 93.88 and 93.83. Fixes 267, breaks 360.
- **Bootstrap.** The desktop's own day-block bootstrap (2,000 resamples, seed 7) gives a 95% interval of -0.448 to -0.005, against the worker's -0.452 to -0.010. Rules 1, 3 and 4 fail either way.
- **noise03.** The drop rise on the 27,385 rows with noise03 predictions is +0.0360, matching the report.
- **Residual share.** 7.52% for A8 and 8.67% for A9.
- **Pair errors, A8 to A9.** 704 to 826, 222 to 219, and 132 to 106, matching the report.
- **Routing.** 9,017, 3,562 and 1,978 crops routed. A8's prediction is always one of the two pair classes on routed crops, and so is A9's. None of the 22,426 unrouted crops changed. Specialists changed 399, 156 and 87 routed predictions.
- **Tests.** `unittest discover -s morphoshift/tests`: 71 tests, OK.

**Verdict:** confirmed, A9 not adopted, and the configuration stays A8.

**Reading.** In the Chaetoceros pair, inner-fold gains did not carry over to the outer folds; curvisetus F1 fell from 66.10 to 62.06. The other two pairs gained slightly: 29 fewer errors in total, and Scrippsiella F1 rose 1.03. They are too small to offset the Chaetoceros loss. Within the measured inputs, the curvisetus/Chaetoceros boundary does not separate better under a dedicated model.
