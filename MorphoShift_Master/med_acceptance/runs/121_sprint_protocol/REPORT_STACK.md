# Run 121 stage 9: stacks S1 and S2 (EXPLORATORY, NOT ADOPTED)

**Exploratory measurement only (Addendum I).** Neither stack is adopted, neither enters the freeze, and none of these numbers belongs to v3. v3 remains the configuration the section 5 rule produced.

| Name | Contents |
|---|---|
| S1, full stack | A0 + ring-wedge family (fixed, 20 columns, no interactions) + `outer_bags=16`, `interactions=10` + `x8` in the residual + 8 residual components + per-class offsets re-chosen on inner folds |
| S2, noise-robust stack | S1 without the ring-wedge family |

A7 is in both stacks because its seed-42 gain over A0+A5 was +0.6704. Scores are on pooled out-of-fold predictions of the 55-day pool (36,983 crops), 15 classes. Intervals are paired day-block bootstrap 95% intervals (2,000 resamples, seed 42).

**Seed 44: not run (budget).**

## Scores

| Configuration | Seed | Macro-F1 | Accuracy | Balanced accuracy |
|---|---|---|---|---|
| A0 | 42 | 92.5818 | 92.7940 | 94.5720 |
| A0+A5 | 42 | 93.1160 | 94.1406 | 93.3640 |
| S1 | 42 | 94.8382 | 95.7359 | 94.9399 |
| S2 | 42 | 94.5845 | 95.4276 | 94.7872 |
| IMG092+A6 | 42 | 97.1062 | 97.5746 | 97.8157 |

## Gains (macro-F1 points)

| Stack | Reference | Seed | Gain (95% interval) | Fixes | Breaks | Net |
|---|---|---|---|---|---|---|
| S1 | A0 | 42 | +2.2564 (1.6298 to 3.5718) | 1,544 | 456 | +1,088 |
| S1 | A0+A5 | 42 | +1.7222 (1.3683 to 2.5077) | 968 | 378 | +590 |
| S2 | A0 | 42 | +2.0027 (1.3995 to 3.2652) | 1,393 | 419 | +974 |
| S2 | A0+A5 | 42 | +1.4685 (1.1210 to 2.1351) | 811 | 335 | +476 |

## S1 minus S2 (net contribution of ring-wedge in the stack)

| Seed | Macro-F1 difference (95% interval) | Fixes | Breaks | noise03 drop S1 | noise03 drop S2 | Difference |
|---|---|---|---|---|---|---|
| 42 | +0.2537 (-0.0073 to 0.6316) | 415 | 301 | 3.3107 | 1.1015 | +2.2092 |

## noise03 drop

| Stack | Seed | Drop | A0 drop | Rise over A0 | A0+A5 drop | Rise over A0+A5 |
|---|---|---|---|---|---|---|
| S1 | 42 | 3.3107 | 1.8549 | +1.4557 | 1.8260 | +1.4846 |
| S2 | 42 | 1.1015 | 1.8549 | -0.7534 | 1.8260 | -0.7245 |

The drop is clean minus noise03 macro-F1 on the 27,385 training crops with a noise03 view. Estimated concepts and residual features stay clean under noise03 (run 105 harness); library and ring-wedge columns are re-measured on the noisy pixels.

## Mean residual decision share

| Configuration | Seed | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean |
|---|---|---|---|---|---|---|---|
| A0 | 42 | 5.60% | 5.69% | 6.42% | 6.69% | 6.41% | 6.16% |
| A0+A5 | 42 | 5.60% | 5.69% | 6.42% | 6.69% | 6.41% | 6.16% |
| S1 | 42 | 11.30% | 11.31% | 10.57% | 11.15% | 10.64% | 10.98% |
| S2 | 42 | 13.13% | 12.93% | 12.07% | 12.81% | 12.21% | 12.62% |

## Section 5 rule outcomes (for information only; nothing is adopted)

| Rule | S1 vs A0 | S1 vs A0+A5 | S2 vs A0 | S2 vs A0+A5 |
|---|---|---|---|---|
| 1_seed42_gain_ge_0.30 | pass | pass | pass | pass |
| 2_seed44_gain_gt_0 | not run (budget) | not run (budget) | not run (budget) | not run (budget) |
| 3_seed42_lower_bound_gt_-0.25 | pass | pass | pass | pass |
| 4_fixes_gt_breaks_seed42 | pass | pass | pass | pass |
| 5_noise03_drop_rise_le_0.50 | **fail** | **fail** | pass | pass |
| 6_residual_share_le_10pct | **fail** | **fail** | **fail** | **fail** |

## Gap to IMG092+A6 (image head minus the configuration; positive favours the image head)

| Configuration | Seed 42 |
|---|---|
| A0 | +4.5245 (3.8118 to 6.2748) |
| A0+A5 | +3.9903 (3.4335 to 5.2569) |
| S1 | +2.2681 (1.7814 to 3.0857) |
| S2 | +2.5218 (2.0018 to 3.4518) |

## Per-class F1, seed 42

| Class | A0 | A0+A5 | S1 | S2 | S1 - A0+A5 | S2 - A0+A5 |
|---|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | 97.9364 | 97.9463 | 99.0934 | 98.9736 | +1.1471 | +1.0273 |
| Centric_diatoms | 92.4617 | 92.4282 | 94.4039 | 94.4185 | +1.9757 | +1.9903 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 58.8564 | 63.9444 | 69.3060 | 68.7582 | +5.3617 | +4.8138 |
| Chaetoceros_spp | 91.0134 | 93.8815 | 95.3718 | 95.0184 | +1.4903 | +1.1369 |
| Cryptophyceae | 97.0845 | 97.0711 | 97.1342 | 97.0932 | +0.0631 | +0.0221 |
| Haslea_silbo | 99.5213 | 99.6061 | 99.8027 | 99.6902 | +0.1966 | +0.0842 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 96.1410 | 96.8107 | 97.6988 | 97.3822 | +0.8881 | +0.5715 |
| Leptocylindrus_spp | 92.4411 | 92.6511 | 95.2560 | 94.3576 | +2.6049 | +1.7065 |
| Proboscia_spp._Rhizosolenia_spp | 90.7145 | 90.3434 | 93.4402 | 92.3077 | +3.0968 | +1.9643 |
| Prorocentrum_redfieldii | 99.2522 | 99.2169 | 99.3193 | 99.5568 | +0.1024 | +0.3399 |
| Pyramimonas_spp | 91.4701 | 89.8770 | 92.6807 | 93.3457 | +2.8037 | +3.4687 |
| Scrippsiella_acuminata_like | 92.5259 | 92.7548 | 95.1697 | 94.8379 | +2.4149 | +2.0832 |
| Tenuicylindrus_belgicus | 96.4706 | 96.6118 | 97.9975 | 97.2838 | +1.3857 | +0.6720 |
| Thalassionema_spp | 98.2179 | 98.1900 | 99.6162 | 99.3904 | +1.4261 | +1.2003 |
| Thalassiosira_gravida | 94.6198 | 95.4066 | 96.2825 | 96.3530 | +0.8759 | +0.9465 |

## Offsets per fold, S1, seed 42

| Class | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | -0.1 | -0.7 | -0.2 | -0.9 | -0.9 |
| Centric_diatoms | +1.9 | +1.7 | +0.3 | +1.4 | +0.5 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -1.2 | -0.7 | -1.2 | -0.5 | -1.2 |
| Chaetoceros_spp | +0.6 | +0.7 | +0.3 | +0.6 | +0.4 |
| Cryptophyceae | -1.0 | +1.5 | -1.4 | -0.6 | +0.1 |
| Haslea_silbo | +0.0 | +0.3 | +0.1 | -0.6 | -0.5 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | -0.8 | -1.0 | -1.5 | -1.0 | -1.2 |
| Leptocylindrus_spp | +0.3 | +0.5 | -0.5 | +0.5 | -1.1 |
| Proboscia_spp._Rhizosolenia_spp | -0.1 | +0.2 | -0.8 | +0.0 | -1.4 |
| Prorocentrum_redfieldii | -0.9 | -0.9 | -1.6 | -1.2 | +0.8 |
| Pyramimonas_spp | +0.0 | +0.6 | +0.0 | +0.0 | +0.0 |
| Scrippsiella_acuminata_like | +0.9 | +0.1 | -1.2 | -1.0 | -0.5 |
| Tenuicylindrus_belgicus | -0.7 | -0.4 | -2.0 | -0.2 | -1.7 |
| Thalassionema_spp | -0.7 | -0.2 | -0.2 | -0.7 | -0.5 |
| Thalassiosira_gravida | +0.0 | -0.2 | -0.6 | -0.6 | -1.1 |

| Fold | Inner macro-F1 before | Inner after | Outer rows changed by the offsets | Pair terms | Non-monotone |
|---|---|---|---|---|---|
| 0 | 92.7244 | 93.9302 | 264 of 8,280 | 10 | 0 |
| 1 | 93.9758 | 94.7335 | 196 of 6,186 | 10 | 0 |
| 2 | 94.3078 | 95.2242 | 228 of 8,147 | 10 | 0 |
| 3 | 93.5415 | 94.5054 | 178 of 7,132 | 10 | 0 |
| 4 | 94.1481 | 95.0881 | 278 of 7,238 | 10 | 0 |

## Offsets per fold, S2, seed 42

| Class | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | -0.8 | -0.8 | -0.6 | -0.5 | -0.2 |
| Centric_diatoms | +1.2 | +1.1 | +0.4 | +1.3 | +1.5 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -1.1 | -1.2 | -1.2 | -1.2 | -0.5 |
| Chaetoceros_spp | +0.4 | +0.2 | +0.2 | +0.2 | +0.6 |
| Cryptophyceae | -0.8 | +0.7 | -0.9 | +1.1 | +0.8 |
| Haslea_silbo | +0.8 | +1.1 | +0.4 | -0.3 | -0.2 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | -1.5 | -1.1 | -1.2 | -1.6 | -0.4 |
| Leptocylindrus_spp | +0.4 | +0.3 | +0.2 | +0.0 | +0.5 |
| Proboscia_spp._Rhizosolenia_spp | +0.0 | +0.0 | +0.0 | -0.4 | +0.0 |
| Prorocentrum_redfieldii | -1.0 | -0.5 | -0.7 | -1.8 | +0.2 |
| Pyramimonas_spp | -0.6 | +0.5 | -1.1 | -0.1 | +0.0 |
| Scrippsiella_acuminata_like | +0.0 | -0.2 | -0.9 | -0.8 | -0.5 |
| Tenuicylindrus_belgicus | +0.3 | -1.1 | -0.5 | -0.3 | +0.2 |
| Thalassionema_spp | -0.5 | -0.3 | -0.3 | -0.2 | +0.1 |
| Thalassiosira_gravida | -0.6 | +0.0 | -1.5 | +0.1 | +0.0 |

| Fold | Inner macro-F1 before | Inner after | Outer rows changed by the offsets | Pair terms | Non-monotone |
|---|---|---|---|---|---|
| 0 | 92.1736 | 93.2533 | 228 of 8,280 | 10 | 0 |
| 1 | 93.4550 | 94.3573 | 235 of 6,186 | 10 | 0 |
| 2 | 93.9981 | 94.9064 | 212 of 8,147 | 10 | 0 |
| 3 | 92.8745 | 94.0203 | 213 of 7,132 | 10 | 0 |
| 4 | 93.6664 | 94.6571 | 261 of 7,238 | 10 | 0 |

## Limits

- Exploratory: the components were chosen after seeing their single-arm results on these same folds, so the stack gains are optimistically biased.
- Inner scores use the Addendum D approximation (fit-side estimates for inner assessment rows).
- noise03 views exist only for training crops.
- Seed 44 not run (budget): every number here is from one fold assignment, and rule 2 is not evaluated. No multiplicity correction. No reserved crop was read.

## Desktop verification (2026-12-10)

Recomputed independently from `oof_stack_42.csv` and the fold caches. Every figure matches `metrics_stack.json`:

| Configuration | Macro-F1 | Accuracy | Balanced accuracy | noise03 drop | Mean residual share |
|---|---:|---:|---:|---:|---:|
| S1 | 94.8382 | 95.7359 | 94.9399 | 3.3107 | 10.98% |
| S2 | 94.5845 | 95.4276 | 94.7872 | 1.1015 | 12.62% |
| A0+A5 | 93.1160 | 94.1406 | 93.3640 | 1.8260 | 6.16% |

- The noise03 drop is computed on the 27,385 rows that carry noise03 predictions.
- The CSV has 36,983 rows and 0 reserved ROIs. Every row's fold matches `folds.json`.

**Reading.** Both stacks breach the 10% residual budget. The 8-component residual (A7) is the main driver, and the 8-view residual input pushes the share higher still in S2. S1 also breaches the noise rule because of ring-wedge. The gains are optimistically biased, because the components were chosen from single-arm results on the same folds. Seed 44 was not run.
