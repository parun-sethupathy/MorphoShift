# Run 128: split-seed variation (pool reused, measurement only)

**Pool reused; nothing adopted.** Every model was refitted per outer fold on the 55-day pool. Only the assignment of days to folds changes between seeds; fitting seeds are fixed, so fitting-seed variation stays unmeasured.

Seeds: 42, 44, 43, 45, 46. Seed 42 uses StratifiedGroupKFold, the others run 094's random day split. Seeds 42 and 44 are read from runs 121 and 127.

## Macro-F1 per seed (pooled out-of-fold, 36,983 crops)

| Model | Seed 42 | Seed 44 | Seed 43 | Seed 45 | Seed 46 | Mean | SD | Min to max |
|---|---|---|---|---|---|---|---|---|
| v3 | 93.80 | 93.86 | 93.30 | 93.56 | 93.61 | 93.62 | 0.22 | 93.30 to 93.86 |
| v3.2 | 94.47 | 94.12 | 94.21 | 94.03 | 94.52 | 94.27 | 0.21 | 94.03 to 94.52 |
| IMG092+A6 | 97.11 | 97.22 | 96.71 | 96.91 | 97.08 | 97.00 | 0.20 | 96.71 to 97.22 |
| IMG092+A6 + A10 layer | 97.53 | n/a | 97.61 | 97.20 | 97.76 | 97.53 | 0.24 | 97.20 to 97.76 |
| R1 | 92.36 | 92.13 | 91.73 | 92.10 | 92.09 | 92.08 | 0.23 | 91.73 to 92.36 |

## Gaps per seed (macro-F1 points, paired day-block bootstrap 95% interval)

| Gap | Seed 42 | Seed 44 | Seed 43 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|
| v3.2 - IMG092+A6 | -2.64 (-3.55 to -2.10) | -3.10 (-4.04 to -2.43) | -2.50 (-3.65 to -1.75) | -2.88 (-4.46 to -2.19) | -2.56 (-3.60 to -1.80) |
| v3 - IMG092+A6 | -3.31 (-4.35 to -2.78) | -3.36 (-4.43 to -2.77) | -3.41 (-4.58 to -2.69) | -3.36 (-4.87 to -2.64) | -3.47 (-4.43 to -2.65) |
| v3.2 - IMG092+A6 + A10 layer | -3.07 (-4.30 to -2.54) | n/a | -3.40 (-4.84 to -2.77) | -3.17 (-5.40 to -2.38) | -3.24 (-4.43 to -2.67) |
| v3.2 - v3 | +0.67 (-0.21 to 1.53) | +0.26 (-0.45 to 1.07) | +0.90 (0.32 to 1.54) | +0.47 (-0.59 to 1.40) | +0.91 (0.08 to 1.67) |
| v3 - R1 | +1.44 (0.52 to 2.39) | +1.73 (0.90 to 2.89) | +1.58 (0.43 to 2.84) | +1.46 (0.40 to 2.59) | +1.52 (0.57 to 2.64) |
| v3.2 - R1 | +2.11 (0.92 to 3.35) | +1.99 (0.96 to 3.46) | +2.48 (1.22 to 4.04) | +1.94 (0.63 to 3.10) | +2.43 (1.27 to 3.67) |

## Across seeds: all seeds (42, 44, 43, 45, 46)

| Gap | Seeds | Mean | SD | Min to max | Same sign at every seed |
|---|---|---|---|---|---|
| v3.2 - IMG092+A6 | 5 | -2.74 | 0.25 | -3.10 to -2.50 | yes |
| v3 - IMG092+A6 | 5 | -3.38 | 0.06 | -3.47 to -3.31 | yes |
| v3.2 - IMG092+A6 + A10 layer | 4 | -3.22 | 0.14 | -3.40 to -3.07 | yes |
| v3.2 - v3 | 5 | +0.64 | 0.28 | +0.26 to +0.91 | yes |
| v3 - R1 | 5 | +1.54 | 0.12 | +1.44 to +1.73 | yes |
| v3.2 - R1 | 5 | +2.19 | 0.25 | +1.94 to +2.48 | yes |

## Across seeds: random-split seeds (44, 43, 45, 46)

| Gap | Seeds | Mean | SD | Min to max | Same sign at every seed |
|---|---|---|---|---|---|
| v3.2 - IMG092+A6 | 4 | -2.76 | 0.28 | -3.10 to -2.50 | yes |
| v3 - IMG092+A6 | 4 | -3.40 | 0.05 | -3.47 to -3.36 | yes |
| v3.2 - IMG092+A6 + A10 layer | 3 | -3.27 | 0.12 | -3.40 to -3.17 | yes |
| v3.2 - v3 | 4 | +0.64 | 0.32 | +0.26 to +0.91 | yes |
| v3 - R1 | 4 | +1.57 | 0.12 | +1.46 to +1.73 | yes |
| v3.2 - R1 | 4 | +2.21 | 0.29 | +1.94 to +2.48 | yes |

## Reading rule (fixed in the amendment)

- Between-seed SD of v3.2 macro-F1: 0.21. Seed-42 half-width of v3.2 - v3: 0.87 recomputed (0.87 in the amendment).
- Split choice moves v3.2's score **less** than the reported interval half-width.

## Other measurements

| Seed | Fold rule | v3 residual share | v3 accuracy | v3.2 accuracy | IMG092+A6 accuracy |
|---|---|---|---|---|---|
| 42 | StratifiedGroupKFold(5, shuffle) | 7.52% | 94.82 | 95.36 | 97.57 |
| 44 | random_day_split (Addendum A) | 7.41% | 94.78 | 95.01 | 97.68 |
| 43 | random_day_split (Addendum A) | 7.51% | 94.29 | 95.04 | 97.17 |
| 45 | random_day_split (Addendum A) | 7.47% | 94.61 | 94.94 | 97.48 |
| 46 | random_day_split (Addendum A) | 7.55% | 94.68 | 95.45 | 97.53 |

## Per-class F1 of v3.2 by seed

| Class | Seed 42 | Seed 44 | Seed 43 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | 98.77 | 98.81 | 98.67 | 98.58 | 98.82 |
| Centric_diatoms | 94.76 | 94.46 | 94.11 | 94.91 | 93.94 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 63.84 | 62.03 | 64.42 | 63.52 | 64.75 |
| Chaetoceros_spp | 94.61 | 94.29 | 94.44 | 94.44 | 94.89 |
| Cryptophyceae | 97.36 | 96.85 | 97.36 | 96.59 | 97.77 |
| Haslea_silbo | 99.75 | 99.83 | 99.77 | 99.77 | 99.63 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 97.66 | 97.70 | 97.57 | 97.68 | 97.83 |
| Leptocylindrus_spp | 95.78 | 95.14 | 94.48 | 94.15 | 95.84 |
| Proboscia_spp._Rhizosolenia_spp | 94.67 | 93.56 | 92.76 | 92.76 | 95.26 |
| Prorocentrum_redfieldii | 99.66 | 99.49 | 99.59 | 99.56 | 99.56 |
| Pyramimonas_spp | 91.98 | 90.63 | 92.46 | 89.80 | 91.63 |
| Scrippsiella_acuminata_like | 96.40 | 97.32 | 95.04 | 97.73 | 97.64 |
| Tenuicylindrus_belgicus | 98.65 | 99.12 | 98.52 | 97.66 | 98.52 |
| Thalassionema_spp | 98.85 | 99.00 | 99.16 | 99.00 | 98.76 |
| Thalassiosira_gravida | 94.26 | 93.52 | 94.75 | 94.31 | 92.93 |

## Limits

- Pool reused: every design choice was made on these 55 days. This measures split variation, not generalisation.
- Fitting seeds (EBM, estimators, PCA, logistic regression) are fixed; their variation is not measured.
- The like-for-like gap (layer on the image head) has no seed-44 value; run 127 fitted it for seed 42 only.
- No multiplicity correction. No reserved crop was read.
