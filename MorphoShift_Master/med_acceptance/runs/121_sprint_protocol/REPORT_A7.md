# Run 121 stage 8: arm A7 (residual of 8)

**Decision:** A0+A5+A7 against A0+A5: **not adopted** (seed 44 not run (futility stop, Addendum H): fails 6_residual_share_le_10pct). Our model's configuration is A0+A5.

A7 raises the residual PCA from 4 to 8 components. Everything else is as in A0, and the A5 offsets are re-chosen on inner folds with 8 components (Addendum H). The stage-2 concept estimates are reused.

Scores are macro-F1 over 15 classes on pooled out-of-fold predictions of the 55-day pool (36,983 crops). Seed 42 is the primary assignment; seed 44 is the random day split (Addendum A).

## Rule outcomes (section 5)

| Rule | Outcome |
|---|---|
| 1_seed42_gain_ge_0.30 | pass |
| 2_seed44_gain_gt_0 | not run (seed 44 not run) |
| 3_seed42_lower_bound_gt_-0.25 | pass |
| 4_fixes_gt_breaks_seed42 | pass |
| 5_noise03_drop_rise_le_0.50 | pass |
| 6_residual_share_le_10pct | **fail** |

- Seed-42 gain: +0.6704 (95% interval 0.3618 to 1.1841).
- Seed-44 gain: not run (futility stop, Addendum H).
- noise03 drop rise (seed 42): -0.3876 (limit +0.50).
- Residual decision share (seed 42): 11.07% (budget 10.00%).

## Residual decision share

Budget 10.00%. The prior from step 3 pilot P6 at 8 components was 10.20%. Rule 6 is judged on the seed-42 total.

| Seed | Configuration | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Total |
|---|---|---|---|---|---|---|---|
| 42 | A0+A5 | 5.60% | 5.69% | 6.42% | 6.69% | 6.41% | 6.16% |
| 42 | A0+A5+A7 | 11.37% | 11.86% | 10.66% | 11.53% | 10.06% | 11.07% |

## Scores

| Configuration | Seed | Macro-F1 | Accuracy | ECE |
|---|---|---|---|---|
| A0+A5 | 42 | 93.1160 | 94.14 | 0.004 |
| A0+A5+A7 | 42 | 93.7864 | 94.75 | 0.004 |

## Fixes and breaks

| Seed | Fixes | Breaks | Net |
|---|---|---|---|
| 42 | 525 | 301 | +224 |

## noise03 drop

| Seed | A0+A5 | A0+A5+A7 | Rise |
|---|---|---|---|
| 42 | 1.8260 | 1.4384 | -0.3876 |

The drop is clean minus noise03 macro-F1 on the 27,385 training crops with a noise03 view. The residual features stay clean under noise03 (run 105 harness).

## Per-class F1, seed 42

| Class | A0+A5 | A0+A5+A7 | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 97.95 | 98.61 | +0.66 |
| Centric_diatoms | 92.43 | 93.52 | +1.09 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 63.94 | 66.49 | +2.55 |
| Chaetoceros_spp | 93.88 | 94.50 | +0.61 |
| Cryptophyceae | 97.07 | 97.41 | +0.34 |
| Haslea_silbo | 99.61 | 99.69 | +0.08 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 96.81 | 97.18 | +0.37 |
| Leptocylindrus_spp | 92.65 | 92.92 | +0.27 |
| Proboscia_spp._Rhizosolenia_spp | 90.34 | 90.54 | +0.20 |
| Prorocentrum_redfieldii | 99.22 | 99.15 | -0.07 |
| Pyramimonas_spp | 89.88 | 91.66 | +1.78 |
| Scrippsiella_acuminata_like | 92.75 | 94.09 | +1.33 |
| Tenuicylindrus_belgicus | 96.61 | 96.58 | -0.03 |
| Thalassionema_spp | 98.19 | 98.67 | +0.48 |
| Thalassiosira_gravida | 95.41 | 95.80 | +0.39 |

Per-class F1 is for interpretation only; adoption follows the rule.

## Offsets per fold, seed 42 (A0+A5+A7; A0+A5 in brackets)

| Class | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | -1.2 (-0.9) | -0.8 (-0.1) | -1.3 (-0.7) | -0.2 (-0.8) | -0.4 (-0.1) |
| Centric_diatoms | +1.2 (+1.9) | +1.0 (+1.4) | +0.8 (+0.9) | +2.0 (+1.3) | +1.2 (+1.1) |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -1.0 (-0.8) | -1.2 (-0.7) | -1.4 (-1.0) | -0.6 (-1.0) | -1.0 (-1.3) |
| Chaetoceros_spp | +0.4 (+0.6) | +0.1 (+0.5) | +0.1 (+0.3) | +0.8 (+0.3) | +0.5 (+0.1) |
| Cryptophyceae | -0.5 (-0.2) | -0.4 (+1.1) | -1.4 (-1.4) | +0.5 (+0.0) | -0.1 (+1.0) |
| Haslea_silbo | -0.3 (+0.1) | +0.8 (+0.6) | -1.1 (+1.5) | -0.3 (+0.0) | +0.0 (+0.1) |
| Hemiaulus_hauckii_Hemiaulus_sinensis | -1.1 (-1.0) | -0.9 (-0.6) | -1.0 (-0.9) | -1.2 (-1.5) | -0.8 (-0.9) |
| Leptocylindrus_spp | +0.3 (+0.2) | +0.3 (+0.3) | -0.5 (+0.1) | +0.0 (+0.0) | +0.3 (-0.4) |
| Proboscia_spp._Rhizosolenia_spp | -0.5 (+0.0) | +0.4 (+0.1) | -0.5 (+0.0) | -0.6 (-0.2) | -0.5 (-0.9) |
| Prorocentrum_redfieldii | +1.3 (+1.6) | -0.7 (-0.5) | -1.4 (-1.0) | +0.1 (-1.4) | +0.1 (+0.0) |
| Pyramimonas_spp | -1.6 (-1.1) | +0.1 (+0.0) | -1.3 (+0.0) | +0.7 (-0.1) | -0.2 (+0.0) |
| Scrippsiella_acuminata_like | -0.3 (-0.1) | +0.0 (+0.0) | -0.8 (-0.1) | -0.4 (-1.2) | -0.8 (-0.8) |
| Tenuicylindrus_belgicus | +0.1 (-0.1) | -1.5 (-1.2) | -0.8 (-0.2) | +0.0 (+0.1) | -0.2 (-1.0) |
| Thalassionema_spp | -0.3 (-0.4) | -1.2 (-0.2) | -1.3 (-0.5) | -0.2 (-0.7) | +0.2 (-0.4) |
| Thalassiosira_gravida | -0.3 (+0.0) | +0.0 (+0.0) | -0.4 (-1.0) | +0.0 (-1.0) | -1.0 (-1.5) |

| Fold | Inner macro-F1 before | Inner after | Inner gain | Outer rows changed by the offsets |
|---|---|---|---|---|
| 0 | 90.9862 | 92.8224 | +1.8362 | 277 of 8,280 |
| 1 | 92.8944 | 93.8521 | +0.9577 | 264 of 6,186 |
| 2 | 93.3855 | 94.4541 | +1.0686 | 276 of 8,147 |
| 3 | 92.2527 | 93.5750 | +1.3223 | 255 of 7,132 |
| 4 | 92.7286 | 94.0985 | +1.3699 | 354 of 7,238 |

## Gap to IMG092+A6 (image head minus our model; positive favours the image head)

| Seed | Against A0+A5 (stage 7) | Against A0+A5+A7 |
|---|---|---|
| 42 | +3.9903 (3.4335 to 5.2569) | +3.3198 (2.8926 to 4.3645) |

## Limits

- Inner scores use the Addendum D approximation (fit-side estimates for inner assessment rows).
- noise03 views exist only for training crops.
- No multiplicity correction. No reserved crop was read.
- Seed 44 not run (futility stop, Addendum H); rule 2 not evaluated.

## Desktop verification (2026-12-10)

Recomputed independently from `oof_a7_42.csv` and the fold caches:
- A0+A5+A7 scores 93.7864 against 93.1160 for A0+A5, a gain of +0.6704. Accuracy is 94.75.
- The mean residual decision share is 11.0724%, over the 10% budget.
- 36,983 rows, with 0 reserved ROIs. Every row's fold matches `folds.json`.

A7 is the largest single clean gain of the sprint, and it also lowers the noise03 drop. It is not adopted because the residual budget is pre-declared to cap how much of each decision comes from the unexplained image component. That cap protects the glass-box claim, and the decision stands.
