# Run 124: decomposing the Utö 2021 cross-site regression

**Post-hoc diagnostic and the third use of SYKE Utö 2021.** It was designed after run 123's result was seen, adopts nothing, changes no frozen model, and Utö cannot confirm any choice it suggests.

Cohort: 36,922 crops in 58 IFCB bins, 4 Med classes (as run 123). Nothing was fitted or tuned on Utö. A prediction outside the 4 classes counts as wrong.

## Steps (macro-F1, points; bin-paired bootstrap, 2,000 draws, seed 42)

| Step | Change | Difference (95% interval) | Interval | Fixes | Breaks | Predictions changed |
|---|---|---|---|---|---|---|
| L1 − L0 | refit on 55 days | -1.57 (-2.86 to -0.39) | below 0 | 2,112 | 1,829 | 5,507 |
| L2 − L1 | A4 | +0.79 (+0.36 to +1.18) | above 0 | 389 | 365 | 1,635 |
| L3 − L2 | A6 | +0.70 (-0.34 to +2.27) | includes 0 | 853 | 322 | 2,396 |
| L4 − L3 | A5 | -2.91 (-3.57 to -2.12) | below 0 | 443 | 2,148 | 3,714 |
| L1o − L1 | A5 without A4 or A6 | -2.55 (-3.10 to -1.94) | below 0 | 301 | 1,520 | 3,316 |
| I1 − I0 | image head: refit on 55 days | -2.22 (-2.68 to -0.91) | below 0 | 1,593 | 720 | 4,087 |
| I2 − I1 | image head: A6 | -3.09 (-4.06 to -1.61) | below 0 | 1,809 | 2,840 | 7,819 |

Fixes and breaks count crops, so they can point the other way from macro-F1.

The library-model chain L1−L0 to L4−L3 (-1.57, +0.79, +0.70, -2.91) adds up, apart from rounding, to run 123's v3 − LIB-R4 v2 of -2.99 (-4.49 to -0.85). The image chain (-2.22, -3.09) adds up to run 123's IMG092+A6 − IMG092 of -5.31 (-6.47 to -2.94). L1o − L1 is a side branch and is not part of the chain.

- Interval lies below 0: L1 − L0 (refit on 55 days); L4 − L3 (A5); L1o − L1 (A5 without A4 or A6); I1 − I0 (image head: refit on 55 days); I2 − I1 (image head: A6).
- Interval lies above 0: L2 − L1 (A4).
- Interval includes 0: L3 − L2 (A6).

## Scores

| Column | Model | Macro-F1 (4 classes) | Accuracy | Outside the 4 classes |
|---|---|---|---|---|
| L0 | LIB-R4 v2 (42 days) | 58.18 | 61.60 | 21.03% |
| L1 | A0 (55 days) | 56.61 | 62.37 | 19.19% |
| L2 | A0+A4 | 57.40 | 62.43 | 19.86% |
| L3 | A0+A4+A6 (v3 without offsets) | 58.10 | 63.87 | 18.52% |
| L4 | v3 (A0+A4+A6+A5) | 55.19 | 59.25 | 17.25% |
| L1o | A0+A5 | 54.06 | 59.07 | 17.87% |
| I0 | IMG092 (42 days) | 54.82 | 52.25 | 17.21% |
| I1 | IMG092 (55 days) | 52.60 | 54.61 | 13.60% |
| I2 | IMG092+A6 | 49.50 | 51.82 | 13.68% |

L0, L3, L4, I0, I2 are the stored run 123 predictions; the others were fitted here.

## Per-class F1

| Class | Crops | L0 | L1 | L2 | L3 | L4 | L1o | I0 | I1 | I2 |
|---|---|---|---|---|---|---|---|---|---|---|
| Centric_diatoms | 9,759 | 23.62 | 23.49 | 24.08 | 23.81 | 25.77 | 24.78 | 28.69 | 28.80 | 26.07 |
| Chaetoceros_spp | 1,264 | 44.87 | 41.13 | 43.61 | 43.69 | 41.59 | 37.85 | 55.26 | 41.56 | 39.67 |
| Cryptophyceae | 17,477 | 86.40 | 85.78 | 85.59 | 87.16 | 81.13 | 81.64 | 68.18 | 72.64 | 66.93 |
| Pyramimonas_spp | 8,422 | 77.84 | 76.03 | 76.31 | 77.75 | 72.26 | 71.97 | 67.15 | 67.38 | 65.35 |

## Offsets

L1o's offsets come from coordinate ascent on the run 121 seed-42 out-of-fold A0 probabilities (Med macro-F1 92.58 to 93.75, the second figure in-sample for the offsets).

| Class | L1o | v3 |
|---|---|---|
| Asterionellopsis_cf._glacialis | -0.6 | -1.2 |
| Centric_diatoms | +1.1 | +1.3 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -1.0 | -1.4 |
| Chaetoceros_spp | +0.4 | +0.1 |
| Cryptophyceae | -0.7 | -1.2 |
| Haslea_silbo | +0.9 | +0.9 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | -1.1 | -1.4 |
| Leptocylindrus_spp | +0.0 | +0.0 |
| Proboscia_spp._Rhizosolenia_spp | -0.4 | -0.1 |
| Prorocentrum_redfieldii | -0.8 | -1.4 |
| Pyramimonas_spp | +0.1 | +0.0 |
| Scrippsiella_acuminata_like | -0.9 | -0.9 |
| Tenuicylindrus_belgicus | -2.0 | -1.1 |
| Thalassionema_spp | -0.1 | -0.7 |
| Thalassiosira_gravida | -0.4 | -0.8 |

## Checks

1. **Reproduction: passed.** Seed-42 fold 0 (8,280 crops): A0 differs from the run 121 cache in 0 clean and 0 noise03 predictions (largest probability difference 0.0e+00), A4 in 0 and 0 (0.0e+00). The bundle path used on Utö gives 0 and 0 differences.
2. **Hashes: passed.** Run 108 (12 files) and run 122 (67 files) recompute, with the run 123 stage's other hash checks; 93 further input files were hashed before fitting and recomputed before scoring.
3. **Isolation:** only run 124 files were written.
- **Input path:** v3 recomputed here differs from run 123's column in 0 predictions; the stored columns and both totals equal run 123's `metrics.json`.
- **Coverage:** L0 36,922, L1 36,922, L2 36,922, L3 36,922, L4 36,922, L1o 36,922, I0 36,922, I1 36,922, I2 36,922.
- **Fits:** L1 53 terms (3 pairs), L2 60 terms (10 pairs), both on 36,983 crops; I1 on 41,983 rows, 5,000 of them augmented views.

## Limits

- Post hoc, third use of this data. No decision rule, nothing adopted; a change suggested here needs its own pre-registered evaluation on unused data.
- The steps are one ordering. A component's effect can differ in another order (compare L4 − L3 with L1o − L1).
- Seven intervals, with no correction for multiple comparisons. They resample IFCB bins and do not cover site or year variation, or refit variation.
- "Refit on 55 days" bundles the added days with the other differences between the run 108 / 092 fits and the run 122 code path (including the estimators used).
- I1 uses the cached single-view run 044 augmentation features; I2 used 8-view features of the same augmented crops, so I2 − I1 is A6 as applied in run 122, augmentation views included.
- Four classes from one site and instrument.

## Desktop verification (2026-12-11, about 06:25 IST)

All nine columns recomputed with sklearn from `predictions.csv` match `metrics.json`. Macro-F1 (accuracy):

| Model | Score |
|---|---|
| L0 | 58.18 (61.60) |
| L1 | 56.61 (62.37) |
| L2 | 57.40 (62.43) |
| L3 | 58.10 (63.87) |
| L4 | 55.19 (59.25) |
| L1o | 54.06 (59.07) |
| I0 | 54.82 (52.25) |
| I1 | 52.60 (54.61) |
| I2 | 49.50 (51.82) |

**Reading (post hoc, third use of Utö; nothing is adopted).**
- **A4 transfers across sites:** +0.79, with an interval above 0.
- **A6 in our model does not hurt:** +0.70, with an interval that includes 0.
- **The A5 offsets cause the largest harm:** −2.91, and −2.55 without A4 or A6. They encode the Med class mix.
- **The 55-day refit costs about 1.6 macro-F1 here,** but raises accuracy (61.60 to 62.37).
- **For the image head, A6 hurts across sites** (−3.09).

Any revision these results suggest needs its own pre-registered amendment and data that has not been used.
