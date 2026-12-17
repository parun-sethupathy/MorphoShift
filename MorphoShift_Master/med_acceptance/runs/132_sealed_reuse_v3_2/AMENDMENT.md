# Run 132: single pre-specified reuse of the sealed test for v3.2 (amendment)

Written 16 December 2026, before any v3.2 or v3 output on a sealed-test crop exists, and committed before the scoring stage runs.

## 1. Decision and label

On 16 December 2026 the author decided to make v3.2 the headline model of the study and to score it once on the sealed test, the 17 station-days (11,223 crops) that scored LIB-R4 in run 097. This replaces the earlier rule that the sealed test is never scored again, for this one run only.

Every result of this run carries the label: **"single pre-specified reuse of the sealed test; the design of v3.2 followed the run 097 result"**. It is not an independent held-out score. Run 131, the prospective test on new Naples days, stays registered unchanged as the confirmatory test.

## 2. Design exposure (what was known about the sealed test when each model was designed)

| Model | Frozen | What was known from run 097 |
|---|---|---|
| LIB-R4 | run 096, before run 097 | nothing |
| LIB-R4 v2 | run 108 | the aggregate sealed result (87.45 macro-F1, 91.26 accuracy), per-class F1, the intervention result (+2.41), the gap decomposition and the residual share |
| v3 | run 122 | the same, plus everything learned in the 55-day sprint (run 121) |
| v3.2 | run 126 | the same |

No sealed-test image, label or per-crop prediction was used to fit or select any model after run 097. All fitting and selection after run 097 used the 55-day pool (42 training plus 13 development station-days), which is disjoint from the sealed station-days.

## 3. Models (frozen, hash-checked before loading)

| Role | Model | Source |
|---|---|---|
| Primary | v3.2: v3 base probabilities, BCTS, per-day EM prior shift, offsets; one station-day = one batch | `runs/126_v3_2_freeze/frozen.json`, `predict_v3_2` |
| Secondary | v3 | `runs/122_v3_freeze/frozen.json` |
| Secondary | image head IMG092+A6 (8-view features) | `runs/122_v3_freeze/image_head.joblib` |
| Secondary | LIB-R4 v2 | `runs/108_lib_r4_v2_freeze/frozen.json` |
| Stored | LIB-R4 (87.45) and image head IMG092 (94.05) | `runs/097_reserved_test/reserved_predictions.csv`, read only |

Nothing is refitted, retuned, re-thresholded or recalibrated. The prediction code is the run 125 path (`run125.extract`, `run125.predict_all`) and the run 126 `predict_v3_2`, unchanged.

## 4. Data

The sealed partition of `runs/007_day_group_baseline/split_manifest.csv` (role `reserved_test`), 11,223 crops, read from the read-only `MedPlanktonSet/IFCB_images.zip` at the `archive_path` of `runs/004_image_manifest.csv`. Station-day = the `day_group` value. Failed crops are counted and reported; if more than 0.5% fail, the run stops.

## 5. Check before scoring (check1)

Features are computed for all sealed crops with the run 125 front end. Before any v3 or v3.2 output is computed or looked at:

- IMG092 is recomputed from the new single-view features and compared with the stored run 097 IMG092 predictions. Agreement must be at least 99.5% of crops.
- The new single-view features `x` are compared with the run 097 cached `x` for the same crops (maximum absolute difference reported).

If agreement is below 99.5% the run stops and the difference is reported; nothing else is scored.

## 6. Metrics

- **Primary:** macro-F1 of v3.2 over the 15 classes, with a 95% station-day block bootstrap interval (2,000 draws, seed 42).
- **Secondary, per model:** accuracy, expected calibration error (15 bins), Brier score, per-class F1.
- **Paired differences** (station-day block bootstrap, `metrics.paired_bootstrap`, 2,000 draws, seed 42): v3.2 − LIB-R4 (stored), v3.2 − IMG092 (stored), v3.2 − IMG092+A6, v3.2 − v3, v3.2 − LIB-R4 v2; fixes and breaks for each.
- **Confusion matrix** of v3.2.

## 7. Registered prediction

v3.2 macro-F1: **89.0 to 90.5, point value 89.7** (the run 131 basis: the glass-box model fell 4.0 to 5.1 points from pool estimates to the sealed test). A score above 91.5 is flagged in the report as a possible sign that design knowledge of the sealed test inflated the result. A score below 87.45 is reported as v3.2 failing to beat the original headline on the same days.

## 8. Reporting rule

- The v3.2 macro-F1 from this run is the study's headline whatever it shows, always with the label of section 1, its interval, the gap to the image head and the LIB-R4 87.45 result on the same days in the same sentence or table.
- LIB-R4 87.45 is kept and reported as the original pre-registered result.
- The run is executed once. `metrics.json` is written once; the scoring stage refuses to start if it exists.

## 9. What this run does not do

It fits nothing, changes no frozen file, opens no other spent set, downloads nothing and contacts no one.

## Erratum 1 (16 December 2026, before scoring)

Section 3 gave the stored image head as "IMG092 (94.05)". The run 097 metrics file shows IMG092 = 94.64 and IMG090 = 94.05; IMG090 is the image-only twin used for the original −6.60 gap. Corrections, made before any v3 or v3.2 output on a sealed crop exists:

- Stored comparisons read from `reserved_predictions.csv`: LIB-R4 (87.45), IMG090 (94.05), IMG092 (94.64) and the earlier concept model REF044 (83.42).
- Paired differences add v3.2 − IMG090.
- "The gap to the image head" in section 8 means v3.2 − IMG092+A6 (the frozen run 122 image head, 97.00 in cross-validation). The gap to IMG090 is reported beside it.
