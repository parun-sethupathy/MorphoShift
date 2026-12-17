# Run 127 E3: v3.2 across sites (test reused)

**Test reused.** Both cohorts had been scored before: Utö 2021 for the fourth time, the SYKE 2025 cohort for the second. This is a secondary analysis. No decision about v3 or v3.2 follows from it, and nothing was fitted, tuned or calibrated.

v3.2 is the run 126 frozen layer on the run 122 v3 model. The per-day adaptation runs on each instrument's sampling date (from the bin id). v3 and IMG092 are the recorded predictions of runs 123 and 125.

## SYKE Utö 2021 (run 123 cohort): test reused (fourth use)

36,922 crops predicted, 36,922 scored in 4 classes, 58 IFCB bins. Day batches: 52 (median 459 crops, 77 to 6145; 0 with one crop). v3.2 changes 5,094 v3 predictions.

| Model (test reused) | Macro-F1 | Accuracy | Balanced accuracy | Outside the scored classes |
|---|---|---|---|---|
| v3 (recorded) | 55.19 | 59.25 | 58.67 | 17.25% |
| v3.2 | 63.15 | 67.76 | 63.54 | 18.89% |
| v3.2 without offsets (diagnostic) | 61.14 | 65.52 | 62.69 | 18.78% |
| IMG092 (recorded) | 54.82 | 52.25 | 60.53 | 17.21% |

| Class | Crops | v3 (recorded) F1 | v3.2 F1 | v3.2 without offsets (diagnostic) F1 | IMG092 (recorded) F1 |
|---|---|---|---|---|---|
| Centric_diatoms | 9,759 | 25.77 | 28.42 | 27.78 | 28.69 |
| Chaetoceros_spp | 1,264 | 41.59 | 51.95 | 50.00 | 55.26 |
| Cryptophyceae | 17,477 | 81.13 | 89.97 | 87.15 | 68.18 |
| Pyramimonas_spp | 8,422 | 72.26 | 82.25 | 79.63 | 67.15 |

| Comparison (test reused) | Difference (95% interval) | Classes up / down | Fixes | Breaks | Verdict |
|---|---|---|---|---|---|
| v3.2 − v3 (recorded) | +7.96 (+6.40 to +9.36) | 4 / 0 | 3,387 | 245 | better |
| v3.2 without offsets − v3 (recorded) (diagnostic) | +5.95 (+4.51 to +7.19) | 4 / 0 | 2,590 | 277 | better |

## SYKE-plankton_IFCB_2025 (run 125 cohort): test reused (second use)

1,083 crops predicted, 1,071 scored in 3 classes, 79 IFCB bins. Day batches: 20 (median 3 crops, 1 to 595; 6 with one crop). v3.2 changes 118 v3 predictions.

| Model (test reused) | Macro-F1 | Accuracy | Balanced accuracy | Outside the scored classes |
|---|---|---|---|---|
| v3 (recorded) | 61.78 | 51.45 | 61.88 | 31.19% |
| v3.2 | 57.98 | 51.26 | 63.36 | 27.45% |
| v3.2 without offsets (diagnostic) | 56.95 | 50.51 | 62.54 | 27.45% |
| IMG092 (recorded) | 72.28 | 58.64 | 66.48 | 32.49% |

| Class | Crops | v3 (recorded) F1 | v3.2 F1 | v3.2 without offsets (diagnostic) F1 | IMG092 (recorded) F1 |
|---|---|---|---|---|---|
| Centric_diatoms | 503 | 18.34 | 6.12 | 4.62 | 42.17 |
| Chaetoceros_spp | 327 | 74.10 | 72.60 | 71.94 | 82.75 |
| Cryptophyceae | 241 | 92.89 | 95.22 | 94.30 | 91.93 |

| Comparison (test reused) | Difference (95% interval) | Classes up / down | Fixes | Breaks | Verdict |
|---|---|---|---|---|---|
| v3.2 − v3 (recorded) | -3.80 (-5.21 to +2.88) | 1 / 2 | 35 | 37 | no difference shown |
| v3.2 − IMG092 (recorded) | -14.30 (-19.47 to -5.96) | 1 / 2 | 59 | 138 | inconclusive |
| v3.2 without offsets − v3 (recorded) (diagnostic) | -4.82 (-6.62 to +2.83) | 1 / 2 | 31 | 41 | no difference shown |

## How to read this

- Intervals: run 099 bin-paired bootstrap, 2,000 draws, seed 42. Better or worse needs the interval to exclude 0 and the per-class F1 difference to have that sign in at least 75% of the scored classes (rounded up); otherwise a one-sided interval is "inconclusive". The sign rule comes from run 125 and is applied to both cohorts here.
- The diagnostic without offsets is there only because runs 124 and 125 found that the effect of the Med offsets depends on the site.

## Checks

- v3 recomputed from the run 122 bundle differs from the recorded predictions on 0 of 36,922 crops (uto2021; without offsets 0), 0 of 1,083 crops (syke2025; without offsets 0).
- Run 122 and run 126 hashes recompute; the bootstrap code reproduces run 099's stored comparison.

## Limits

- Test reused: the intervals do not account for the earlier looks at these cohorts, and there is no multiplicity correction.
- The day batches hold only the cohort's crops, which were chosen by their true labels (mapped folders), not a day's whole sample. The EM prior is therefore estimated on a filtered mix, and a deployment batch would differ.
- The frozen layer shrinks each day's prior towards the Med training mix with strength alpha = 200, so a day with few crops (most SYKE 2025 batches) gets almost no site adaptation and keeps the Med prior.
- Few classes from one group's Baltic IFCB data, with taxonomy mappings made for runs 099 and 125.

## Desktop verification (11 December 2026)

The desktop recomputed E3 scores from `work/e3_pred_<cohort>.csv`:
- **Utö 2021 (4 classes):** v3 55.19, v3.2 63.15, v3.2 without offsets 61.14, IMG092 54.82.
- **SYKE 2025 (run 125's 1,071 scored crops, 3 classes):** v3 61.78, v3.2 57.98, v3.2 without offsets 56.95, IMG092 72.28.

All match the report. The E3 v3 predictions equal run 125's recorded `V3` column on all 1,083 members.

**Caveat that must travel with the Utö number.** The cohorts hold only crops whose true label maps to a Med class, because the folders were chosen by label. Each day batch the EM step sees has therefore already been filtered by the true label, and a deployed instrument's day would also contain unmapped taxa. The +7.96 gain at Utö is likely optimistic for that reason. It was not tested, and it must not be quoted without this caveat.

At SYKE 2025 the batches are too small to adapt: 20 batches, median 3 crops.
