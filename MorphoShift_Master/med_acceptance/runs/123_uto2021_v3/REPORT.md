# Run 123: cross-site check of the frozen v3 on SYKE Utö 2021

**Second-use cross-site check, not a held-out confirmation.** SYKE Utö 2021 was already scored in run 099, used for calibration in run 102 and used for 20-crop smoke tests in run 117.
No model was refitted, tuned or calibrated on it here.

- **Sprint effect, v3 − LIB-R4 v2:** -2.99 (-4.49 to -0.85) points of macro-F1: **cross-site regression**.
- **Image-head effect, IMG092+A6 − IMG092:** -5.31 (-6.47 to -2.94): **cross-site regression**.

Cohort: 36,922 crops in 58 IFCB bins, 4 Med classes (run 099). Models predict all 15 classes; a prediction outside the 4 counts as wrong.

## Scores

| Model | Macro-F1 (4 classes) | Accuracy | ECE (15 bins) | Brier | Outside the 4 classes |
|---|---|---|---|---|---|
| v3 | 55.19 | 59.25 | 0.2748 | 0.6609 | 17.25% |
| v3 without offsets | 58.10 | 63.87 | 0.2322 | 0.5747 | 18.52% |
| IMG092+A6 | 49.50 | 51.82 | 0.3587 | 0.8068 | 13.68% |
| LIB-R4 v2 | 58.18 | 61.60 | 0.2457 | 0.6128 | 21.03% |
| LIB-R4 | 57.25 | 58.69 | 0.2671 | 0.6570 | 23.13% |
| IMG092 | 54.82 | 52.25 | 0.3474 | 0.7895 | 17.21% |
| REF044 | 54.43 | 54.56 | 0.3033 | 0.7434 | 23.62% |

LIB-R4, IMG092 and REF044 are the stored run 099 predictions (their ECE and Brier are copied from run 099). v3 calibration uses the softmax of the offset-adjusted log-probabilities (run 121 A5 convention).

## Paired comparisons (macro-F1, points; bin-paired bootstrap, 2,000 draws, seed 42)

| Comparison | Difference (95% interval) | Fixes | Breaks | Reading |
|---|---|---|---|---|
| 1. v3 − LIB-R4 v2 | -2.99 (-4.49 to -0.85) | 1,815 | 2,682 | cross-site regression |
| 2. v3 − LIB-R4 | -2.06 (-4.15 to +0.65) | 3,309 | 3,100 | descriptive |
| 3. IMG092+A6 − IMG092 | -5.31 (-6.47 to -2.94) | 2,384 | 2,542 | cross-site regression |
| 4. IMG092+A6 − v3 | -5.68 (-7.15 to -3.32) | 2,247 | 4,992 | descriptive |

The reading rule was fixed in the amendment for comparisons 1 and 3 only. Neither outcome changes a frozen model. Fixes and breaks count crops, so they can point the other way from macro-F1.

## Per-class F1

| Class | Crops | v3 | v3 without offsets | IMG092+A6 | LIB-R4 v2 | LIB-R4 | IMG092 | REF044 |
|---|---|---|---|---|---|---|---|---|
| Centric_diatoms | 9,759 | 25.77 | 23.81 | 26.07 | 23.62 | 23.94 | 28.69 | 21.08 |
| Chaetoceros_spp | 1,264 | 41.59 | 43.69 | 39.67 | 44.87 | 46.73 | 55.26 | 44.13 |
| Cryptophyceae | 17,477 | 81.13 | 87.16 | 66.93 | 86.40 | 84.53 | 68.18 | 80.04 |
| Pyramimonas_spp | 8,422 | 72.26 | 77.75 | 65.35 | 77.84 | 73.79 | 67.15 | 72.48 |

## Component diagnostic: v3 without offsets

Pre-offset argmax: macro-F1 58.10 against 55.19 with offsets (3,714 predictions differ). The offsets were tuned to Med class frequencies. For information only; v3 includes them.

## Sensitivity S1: three classes, Centric dropped (27,163 crops)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| v3 | 76.52 | 73.92 |
| v3 without offsets | 80.21 | 81.35 |
| IMG092+A6 | 75.09 | 63.49 |
| LIB-R4 v2 | 79.23 | 77.66 |
| LIB-R4 | 76.25 | 73.15 |
| IMG092 | 75.68 | 62.04 |
| REF044 | 72.60 | 67.82 |

| Comparison | Difference (95% interval) | Fixes | Breaks |
|---|---|---|---|
| 1. v3 − LIB-R4 v2 | -2.70 (-4.26 to -1.10) | 1,578 | 2,594 |
| 2. v3 − LIB-R4 | +0.27 (-1.80 to +2.17) | 3,150 | 2,943 |
| 3. IMG092+A6 − IMG092 | -0.59 (-1.47 to +0.24) | 2,304 | 1,908 |
| 4. IMG092+A6 − v3 | -1.43 (-3.47 to +0.73) | 1,925 | 4,756 |

## Checks

1. **Pipeline reproduction: passed.** IMG092 from freshly extracted Swin `x` agrees with run 099 on 99.9296% of 36,922 crops (26 differ; required 99.5%). On the 20 run 117 smoke crops the library columns differ by at most 0.0e+00 and the direct measurements by 0.0e+00; the LIB-R4 v2 input matrix differs by at most 2.86e-01 (smoke `x` was computed on the CPU in float32, minimum cosine 0.9999959) and 0 predictions differ.
2. **Coverage:** v3 36,922, v3 without offsets 36,922, IMG092+A6 36,922, LIB-R4 v2 36,922, LIB-R4 36,922, IMG092 36,922, REF044 36,922; 0 load or measurement failures.
3. **Hashes: passed.** Run 108 (12 files) and run 122 (67 files) recompute; the run 092 image head matches run 118's record and the run 044 estimators match run 090's.
4. **Metric code:** recomputed macro-F1, accuracy, per-class values, S1 and one run 099 paired interval equal run 099's `metrics.json`.

## Limits

- Second use of this data. It is a cross-site check, not a confirmation.
- Comparisons 1 and 3 do not isolate the sprint's method changes. v3 and IMG092+A6 were also fitted on more crops (36,983 pool crops) than LIB-R4 v2 (27,385) and IMG092 (27,385), both image heads with 5,000 augmented views on top. This run cannot say which change caused a difference.
- Four classes from one site and instrument, with a taxonomy mapping made for run 099.
- The interval resamples IFCB bins and does not cover site-to-site or year-to-year variation.
- v3 was selected after seeing results on the Med pool (run 122).
- Direct measurements and the noise gate are reused from the run 099 cache; `x`, `x8` and the library columns were computed here.

## Desktop verification (2026-12-11, about 06:00 IST)

Recomputed with sklearn from `predictions.csv`. Macro-F1 is taken over the 4 mapped classes, and a prediction outside them counts as wrong. Every value matches `metrics.json`.

| Model | Macro-F1 | Accuracy | Outside the 4 | Centric | Chaetoceros | Cryptophyceae | Pyramimonas |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 | 55.19 | 59.25 | 17.3% | 25.8 | 41.6 | 81.1 | 72.3 |
| v3 without offsets | 58.10 | **63.87** | 18.5% | 23.8 | 43.7 | 87.2 | 77.7 |
| LIB-R4 v2 | 58.18 | 61.60 | 21.0% | 23.6 | 44.9 | 86.4 | 77.8 |
| LIB-R4 | 57.25 | 58.69 | 23.1% | 23.9 | 46.7 | 84.5 | 73.8 |
| IMG092+A6 | 49.50 | 51.82 | 13.7% | 26.1 | 39.7 | 66.9 | 65.4 |
| IMG092 | 54.82 | 52.25 | 17.2% | 28.7 | 55.3 | 68.2 | 67.1 |
| REF044 | 54.43 | 54.56 | 23.6% | 21.1 | 44.1 | 80.0 | 72.5 |

**Reading.** The sprint's CV gains on the Med pool do not transfer to the Baltic.
- **v3.** The Med-tuned per-class offsets (A5) cost about 2.9 macro-F1 points here. Without them, v3 is level with LIB-R4 v2 on macro-F1 and has the highest accuracy of all seven models. That accuracy is a point estimate, with no prespecified interval.
- **Image head.** IMG092+A6 loses most on Chaetoceros (55.3 to 39.7).
- **Confound.** The new models were also refitted on 55 days, against 42 days for the older ones. This run cannot separate the refit from A4, A6 or A5. No frozen model changes. Any decomposition is post hoc and needs its own amendment.
