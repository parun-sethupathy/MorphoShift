# Run 121 stage 10: arm A8 (budget-compliant stack)

**Decision:** A8 against A0+A5: **adopted** (passes all rules judged). Our model's configuration is A8 (**selected after seeing results**).

**Post-hoc selection (Addendum J): A8 is selected after seeing results.** It was defined after the single-arm results of A4 and A6 and the stack results of Addendum I were seen, and its components were chosen on the same seed-42 folds that judge it. Its gain is optimistically biased.

A8 = A0 + A4 (`outer_bags=16`, `interactions=10`) + `x8` in the residual (A6; the concept estimators keep `x`) + A5 offsets re-chosen on inner folds, with 4 residual components. The stage-2 concept estimates are reused.

Scores are on pooled out-of-fold predictions of the 55-day pool (36,983 crops), 15 classes. Intervals are paired day-block bootstrap 95% intervals (2,000 resamples, seed 42).

## Rule outcomes (section 5, against A0+A5)

| Rule | Outcome |
|---|---|
| 1_seed42_gain_ge_0.30 | pass |
| 2_seed44_gain_gt_0 | pass |
| 3_seed42_lower_bound_gt_-0.25 | pass |
| 4_fixes_gt_breaks_seed42 | pass |
| 5_noise03_drop_rise_le_0.50 | pass |
| 6_residual_share_le_10pct | pass |

- Seed-42 gain: +0.6796 (95% interval 0.3590 to 1.2517).
- Seed-44 gain: +0.5092 (0.0967 to 0.8547).
- noise03 drop rise (seed 42): -0.2520 (limit +0.50).
- Residual decision share (seed 42): 7.52% (budget 10.00%).

## Scores

| Configuration | Seed | Macro-F1 | Accuracy | Balanced accuracy |
|---|---|---|---|---|
| A0 | 42 | 92.5818 | 92.7940 | 94.5720 |
| A0+A5 | 42 | 93.1160 | 94.1406 | 93.3640 |
| A8 | 42 | 93.7956 | 94.8219 | 93.8774 |
| A0 | 44 | 92.7525 | 92.9211 | 94.7430 |
| A0+A5 | 44 | 93.3465 | 94.2703 | 93.6536 |
| A8 | 44 | 93.8558 | 94.7787 | 94.0506 |

## Gains, fixes and breaks (macro-F1 points)

| Reference | Seed | A8 gain (95% interval) | Fixes | Breaks | Net |
|---|---|---|---|---|---|
| A0+A5 | 42 | +0.6796 (0.3590 to 1.2517) | 580 | 328 | +252 |
| A0+A5 | 44 | +0.5092 (0.0967 to 0.8547) | 529 | 341 | +188 |
| A0 | 42 | +1.2139 (0.6000 to 2.3730) | 1,257 | 507 | +750 |
| A0 | 44 | +1.1032 (0.4791 to 2.0969) | 1,144 | 457 | +687 |

## noise03 drop

| Seed | A0 | A0+A5 | A8 | A8 rise over A0+A5 |
|---|---|---|---|---|
| 42 | 1.8549 | 1.8260 | 1.5740 | -0.2520 |
| 44 | 1.6730 | 1.8088 | 1.9002 | +0.0914 |

The drop is clean minus noise03 macro-F1 on the 27,385 training crops with a noise03 view. Estimated concepts and residual features stay clean under noise03 (run 105 harness).

## Residual decision share

| Seed | Configuration | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean |
|---|---|---|---|---|---|---|---|
| 42 | A0 | 5.60% | 5.69% | 6.42% | 6.69% | 6.41% | 6.16% |
| 42 | A0+A5 | 5.60% | 5.69% | 6.42% | 6.69% | 6.41% | 6.16% |
| 42 | A8 | 8.23% | 7.64% | 7.20% | 7.62% | 6.87% | 7.52% |
| 44 | A0 | 6.95% | 6.05% | 5.73% | 7.16% | 6.40% | 6.47% |
| 44 | A0+A5 | 6.95% | 6.05% | 5.73% | 7.16% | 6.40% | 6.47% |
| 44 | A8 | 7.36% | 7.22% | 8.10% | 7.40% | 7.00% | 7.41% |

## Per-class F1, seed 42

| Class | A0 | A0+A5 | A8 | A8 - A0+A5 |
|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | 97.9364 | 97.9463 | 98.7524 | +0.8062 |
| Centric_diatoms | 92.4617 | 92.4282 | 93.3174 | +0.8892 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 58.8564 | 63.9444 | 66.1017 | +2.1573 |
| Chaetoceros_spp | 91.0134 | 93.8815 | 94.5638 | +0.6823 |
| Cryptophyceae | 97.0845 | 97.0711 | 97.6155 | +0.5443 |
| Haslea_silbo | 99.5213 | 99.6061 | 99.6904 | +0.0843 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 96.1410 | 96.8107 | 97.2690 | +0.4583 |
| Leptocylindrus_spp | 92.4411 | 92.6511 | 93.3723 | +0.7212 |
| Proboscia_spp._Rhizosolenia_spp | 90.7145 | 90.3434 | 91.5888 | +1.2454 |
| Prorocentrum_redfieldii | 99.2522 | 99.2169 | 99.2532 | +0.0363 |
| Pyramimonas_spp | 91.4701 | 89.8770 | 90.7119 | +0.8349 |
| Scrippsiella_acuminata_like | 92.5259 | 92.7548 | 93.7398 | +0.9851 |
| Tenuicylindrus_belgicus | 96.4706 | 96.6118 | 96.3676 | -0.2442 |
| Thalassionema_spp | 98.2179 | 98.1900 | 98.5115 | +0.3215 |
| Thalassiosira_gravida | 94.6198 | 95.4066 | 96.0790 | +0.6725 |

## Per-class F1, seed 44

| Class | A0 | A0+A5 | A8 | A8 - A0+A5 |
|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | 98.1689 | 98.2396 | 98.8132 | +0.5736 |
| Centric_diatoms | 93.0706 | 93.8415 | 93.7967 | -0.0448 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 58.5470 | 63.4829 | 65.1243 | +1.6413 |
| Chaetoceros_spp | 91.0313 | 93.8124 | 94.3682 | +0.5558 |
| Cryptophyceae | 96.9459 | 96.4037 | 97.6111 | +1.2074 |
| Haslea_silbo | 99.6339 | 99.6624 | 99.6335 | -0.0289 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 96.6846 | 97.3996 | 97.3194 | -0.0802 |
| Leptocylindrus_spp | 92.5781 | 92.7932 | 93.2068 | +0.4136 |
| Proboscia_spp._Rhizosolenia_spp | 90.4206 | 89.4988 | 90.8716 | +1.3728 |
| Prorocentrum_redfieldii | 99.1505 | 99.1488 | 99.2840 | +0.1352 |
| Pyramimonas_spp | 91.3848 | 90.4541 | 91.7014 | +1.2473 |
| Scrippsiella_acuminata_like | 93.3695 | 94.6034 | 94.8437 | +0.2403 |
| Tenuicylindrus_belgicus | 97.4984 | 97.1751 | 97.4488 | +0.2737 |
| Thalassionema_spp | 98.7177 | 98.7359 | 98.9354 | +0.1996 |
| Thalassiosira_gravida | 94.0860 | 94.9464 | 94.8780 | -0.0684 |

Per-class F1 is for interpretation only; adoption follows the rule.

## Offsets per fold, seed 42

| Class | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | -0.9 | -0.9 | -1.3 | -0.8 | -1.0 |
| Centric_diatoms | +1.4 | +1.4 | +1.2 | +2.0 | +1.3 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -0.7 | -1.1 | -1.1 | -1.1 | -1.5 |
| Chaetoceros_spp | +0.5 | +0.5 | +0.5 | +0.2 | +0.2 |
| Cryptophyceae | -1.4 | +0.5 | -1.0 | +1.0 | +1.3 |
| Haslea_silbo | +1.2 | +1.1 | +0.0 | +0.0 | +1.4 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | -0.6 | -0.8 | -1.1 | -1.8 | -1.5 |
| Leptocylindrus_spp | +0.3 | +0.4 | +0.0 | -0.2 | +0.3 |
| Proboscia_spp._Rhizosolenia_spp | +0.1 | +0.0 | +0.0 | -0.4 | +0.0 |
| Prorocentrum_redfieldii | -0.3 | -1.2 | -1.2 | -0.7 | +1.7 |
| Pyramimonas_spp | -1.6 | +1.1 | -0.7 | +0.7 | +0.0 |
| Scrippsiella_acuminata_like | +0.1 | -0.2 | -0.7 | -1.2 | -0.8 |
| Tenuicylindrus_belgicus | -0.1 | -1.3 | +0.1 | -0.4 | +0.0 |
| Thalassionema_spp | -0.3 | +0.0 | -0.5 | -0.6 | -0.5 |
| Thalassiosira_gravida | -0.3 | +0.0 | -0.5 | -0.3 | -0.6 |

| Fold | Inner macro-F1 before | Inner after | Outer rows changed by the offsets | Pair terms | Non-monotone |
|---|---|---|---|---|---|
| 0 | 91.3986 | 92.8276 | 249 of 8,280 | 10 | 0 |
| 1 | 92.7816 | 93.6988 | 290 of 6,186 | 10 | 0 |
| 2 | 93.4965 | 94.4558 | 296 of 8,147 | 10 | 0 |
| 3 | 92.2696 | 93.5134 | 274 of 7,132 | 10 | 0 |
| 4 | 93.1365 | 94.1744 | 392 of 7,238 | 10 | 0 |

## Offsets per fold, seed 44

| Class | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | -0.2 | -0.6 | -0.8 | -1.4 | -0.4 |
| Centric_diatoms | -0.1 | +1.2 | +1.9 | +1.3 | +1.0 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -0.4 | -1.1 | -1.2 | -1.3 | -1.2 |
| Chaetoceros_spp | +1.1 | +0.3 | +0.1 | +0.2 | +0.2 |
| Cryptophyceae | +0.2 | +0.4 | -0.1 | -1.2 | -0.1 |
| Haslea_silbo | -0.2 | +0.5 | +1.5 | +1.5 | +0.3 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | -0.9 | -0.8 | -0.9 | -1.2 | -1.5 |
| Leptocylindrus_spp | +0.2 | +0.0 | +0.1 | +0.2 | +0.0 |
| Proboscia_spp._Rhizosolenia_spp | -0.1 | -0.1 | +0.0 | +0.0 | -0.2 |
| Prorocentrum_redfieldii | -1.5 | +0.1 | -0.4 | -0.5 | +0.0 |
| Pyramimonas_spp | +0.8 | +0.0 | +0.1 | -1.5 | +0.0 |
| Scrippsiella_acuminata_like | -1.2 | -0.3 | -0.4 | -0.1 | -1.1 |
| Tenuicylindrus_belgicus | -0.9 | -0.9 | +0.4 | -0.4 | +0.3 |
| Thalassionema_spp | -0.4 | -0.3 | -0.7 | -2.0 | +0.0 |
| Thalassiosira_gravida | -1.0 | -0.2 | -0.6 | -0.2 | +0.0 |

| Fold | Inner macro-F1 before | Inner after | Outer rows changed by the offsets | Pair terms | Non-monotone |
|---|---|---|---|---|---|
| 0 | 92.2317 | 93.5690 | 249 of 7,121 | 10 | 0 |
| 1 | 92.7617 | 93.5707 | 286 of 8,065 | 10 | 0 |
| 2 | 92.6731 | 93.7906 | 200 of 6,710 | 10 | 0 |
| 3 | 92.4839 | 93.4717 | 438 of 8,096 | 10 | 0 |
| 4 | 92.0986 | 93.4305 | 211 of 6,991 | 10 | 0 |

## For information: gap to IMG092+A6 (image head minus the configuration; positive favours the image head)

| Configuration | Seed 42 | Seed 44 |
|---|---|---|
| A0 | +4.5245 (3.8118 to 6.2748) | +4.4660 (3.7630 to 5.9003) |
| A0+A5 | +3.9903 (3.4335 to 5.2569) | +3.8720 (3.2844 to 4.8469) |
| A8 | +3.3106 (2.7838 to 4.3507) | +3.3627 (2.7669 to 4.4256) |

## For information: difference from S2 (exploratory, 8 residual components)

| Seed | S2 macro-F1 | A8 minus S2 (95% interval) | Fixes | Breaks |
|---|---|---|---|---|
| 42 | 94.5845 | -0.7889 (-1.2393 to -0.4598) | 332 | 556 |

## Limits

- A8 is selected after seeing results (Addendum J). The seed-44 rule is only a partial check against this bias, and the freeze-run ablation must show A4 and A6 each contributing. A fresh labelled test set would be the only unbiased number.
- Inner scores use the Addendum D approximation (fit-side estimates for inner assessment rows).
- noise03 views exist only for training crops.
- No multiplicity correction. No reserved crop was read.
- Seed 44 is a different fold assignment, not a different fitting seed.

## Desktop verification (2026-12-11)

Recomputed independently with sklearn from `oof_a8_42.csv`, `oof_a8_44.csv`, `oof_a5_*.csv` and the fold caches. Every figure matches `metrics_a8.json`.

| Seed | A0+A5 | A8 | Gain | Fixes / breaks | Accuracy | Balanced accuracy | Residual share | noise03 drop (A8 / A0+A5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 93.1160 | 93.7956 | +0.6796 | 580 / 328 | 94.8219 | 93.8774 | 7.52% | 1.5740 / 1.8260 |
| 44 | 93.3465 | 93.8558 | +0.5092 | 529 / 341 | 94.7787 | 94.0506 | 7.41% | 1.9002 / 1.8088 |

- Each CSV has 36,983 rows and 0 reserved ROIs, and every row's fold matches `folds.json`.
- **Decision: adopted, labelled selected after seeing results** (Addendum J). The adopted configuration of our model is now A0 + A4 + A6 + A5, with residual k=4.
