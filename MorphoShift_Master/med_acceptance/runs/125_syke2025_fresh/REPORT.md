Fresh cross-site test (first use of this archive)

# Run 125: v3 and v3.1 on SYKE-plankton_IFCB_2025

v3.1 (v3 with the offsets set to zero) is a pre-registered candidate labelled **"selected after seeing results"**: it was chosen because runs 123 and 124 on Utö 2021 showed the Med-tuned offsets costing macro-F1 cross-site. No model was refitted, tuned or calibrated here.

## Decisions (fixed in the amendment, applied mechanically)

- P2 is not "better" (inconclusive): v3 stays the only sprint model, and v3.1 is reported as a diagnostic.
- P1 is "no difference shown": the sprint's gain is not shown to transfer cross-site.

## Primary comparisons (macro-F1, points; bin-paired bootstrap, 2,000 draws, seed 42)

| # | Comparison | Difference (95% interval) | Classes up / down | Fixes | Breaks | Verdict |
|---|---|---|---|---|---|---|
| P1 | v3.1 − LIB-R4 v2 | +0.71 (-0.73 to +2.73) | 2 / 1 | 48 | 31 | no difference shown |
| P2 | v3.1 − v3 | -2.93 (-3.94 to -0.48) | 1 / 2 | 12 | 50 | inconclusive |
| P3 | v3 − LIB-R4 v2 | +3.64 (+1.25 to +5.44) | 2 / 1 | 80 | 25 | inconclusive |
| P4 | IMG092+A6 − IMG092 | +0.99 (+0.03 to +5.47) | 2 / 0 | 54 | 36 | inconclusive |
| P5 | v3.1 − IMG092 | -13.44 (-18.83 to -7.27) | 1 / 2 | 37 | 152 | non-inferiority not shown |

P1 to P4: better or worse needs the interval to exclude 0 and the per-class F1 difference to have that sign in at least 75% of the 3 scored classes. P5 is non-inferiority with a margin of −1.0 point. Fixes and breaks count crops, so they can point the other way from macro-F1.

## Scores

Cohort: 1,083 crops predicted; 1,071 in the 3 scored classes, 79 IFCB bins. Models predict all 15 Med classes; a prediction outside the scored classes counts as wrong.

| Model | Macro-F1 | Accuracy | Balanced accuracy | ECE (15 bins) | Brier | Outside the scored classes |
|---|---|---|---|---|---|---|
| v3 | 61.78 | 51.45 | 61.88 | 0.3211 | 0.7737 | 31.19% |
| v3.1 (selected after seeing results) | 58.84 | 47.90 | 59.12 | 0.3323 | 0.8179 | 36.69% |
| IMG092+A6 | 73.28 | 60.32 | 67.99 | 0.3030 | 0.6928 | 30.72% |
| LIB-R4 v2 | 58.14 | 46.31 | 57.53 | 0.3381 | 0.8525 | 38.84% |
| IMG092 | 72.28 | 58.64 | 66.48 | 0.3301 | 0.7318 | 32.49% |

v3 calibration uses the softmax of the offset-adjusted log-probabilities (run 121 A5 convention).

## Per-class F1 / recall

| Class | Crops | v3 | v3.1 | IMG092+A6 | LIB-R4 v2 | IMG092 |
|---|---|---|---|---|---|---|
| Centric_diatoms | 503 | 18.34 / 10.54 | 10.33 / 5.57 | 44.95 / 29.62 | 10.31 / 5.57 | 42.17 / 27.83 |
| Chaetoceros_spp | 327 | 74.10 / 88.38 | 71.90 / 82.57 | 82.95 / 89.30 | 68.88 / 76.15 | 82.75 / 86.54 |
| Cryptophyceae | 241 | 92.89 / 86.72 | 94.30 / 89.21 | 91.93 / 85.06 | 95.22 / 90.87 | 91.93 / 85.06 |

Pyramimonas_spp: 10 crops, below the 30-crop rule, so kept out of the macro average and of the intervals. Predictions on them: v3 Pyramimonas_spp 8, Centric_diatoms 1, Cryptophyceae 1; v3.1 Pyramimonas_spp 9, Cryptophyceae 1; IMG092+A6 Pyramimonas_spp 10; LIB-R4 v2 Pyramimonas_spp 7, Cryptophyceae 2, Centric_diatoms 1; IMG092 Pyramimonas_spp 9, Chaetoceros_spp 1.

Thalassionema_spp: 2 crops, below the 30-crop rule, so kept out of the macro average and of the intervals. Predictions on them: v3 Thalassionema_spp 2; v3.1 Thalassionema_spp 2; IMG092+A6 Thalassionema_spp 2; LIB-R4 v2 Thalassionema_spp 2; IMG092 Thalassionema_spp 2.

## Sensitivity S1: genus-level classes, Centric_diatoms dropped

568 crops, 68 bins; classes: Chaetoceros_spp 327, Cryptophyceae 241. Descriptive.

| Model | Macro-F1 | Accuracy |
|---|---|---|
| v3 | 93.36 | 87.68 |
| v3.1 | 92.38 | 85.39 |
| IMG092+A6 | 93.14 | 87.50 |
| LIB-R4 v2 | 90.84 | 82.39 |
| IMG092 | 92.36 | 85.92 |

| # | Comparison | Difference (95% interval) |
|---|---|---|
| P1 | v3.1 − LIB-R4 v2 | +1.54 (-0.70 to +3.94) |
| P2 | v3.1 − v3 | -0.98 (-2.45 to +0.83) |
| P3 | v3 − LIB-R4 v2 | +2.52 (-1.16 to +5.73) |
| P4 | IMG092+A6 − IMG092 | +0.78 (-0.28 to +1.89) |
| P5 | v3.1 − IMG092 | +0.02 (-1.67 to +1.91) |

## Sensitivity S2 (strict-fresh): bins dated 2020 and 2022 to 2024

977 crops, 55 bins; classes: Centric_diatoms 500, Chaetoceros_spp 321, Cryptophyceae 156. Descriptive.

| Model | Macro-F1 | Accuracy |
|---|---|---|
| v3 | 63.94 | 50.36 |
| v3.1 | 60.51 | 45.96 |
| IMG092+A6 | 75.40 | 59.98 |
| LIB-R4 v2 | 59.16 | 43.40 |
| IMG092 | 74.49 | 58.14 |

| # | Comparison | Difference (95% interval) |
|---|---|---|
| P1 | v3.1 − LIB-R4 v2 | +1.35 (+0.40 to +3.27) |
| P2 | v3.1 − v3 | -3.43 (-4.41 to -1.17) |
| P3 | v3 − LIB-R4 v2 | +4.78 (+3.57 to +6.49) |
| P4 | IMG092+A6 − IMG092 | +0.92 (-0.12 to +4.98) |
| P5 | v3.1 − IMG092 | -13.98 (-19.78 to -8.12) |

## Predictions by source folder (three most frequent, % of the folder)

| Folder | Crops | v3 | v3.1 | IMG092+A6 | LIB-R4 v2 | IMG092 |
|---|---|---|---|---|---|---|
| Chaetoceros_spp_chain | 256 | Chaetoceros_spp 95%, Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 2%, Leptocylindrus_spp 1% | Chaetoceros_spp 88%, Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 9%, Leptocylindrus_spp 1% | Chaetoceros_spp 97%, Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 3%, Asterionellopsis_cf._glacialis 0% | Chaetoceros_spp 79%, Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 16%, Thalassiosira_gravida 2% | Chaetoceros_spp 94%, Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 5%, Tenuicylindrus_belgicus 0% |
| Chaetoceros_spp_chain2 | 69 | Chaetoceros_spp 67%, Centric_diatoms 25%, Thalassiosira_gravida 7% | Chaetoceros_spp 67%, Thalassiosira_gravida 14%, Centric_diatoms 13% | Chaetoceros_spp 64%, Thalassiosira_gravida 13%, Centric_diatoms 12% | Chaetoceros_spp 67%, Thalassiosira_gravida 26%, Centric_diatoms 7% | Chaetoceros_spp 61%, Centric_diatoms 14%, Thalassiosira_gravida 10% |
| Chaetoceros_spp_single | 2 | Hemiaulus_hauckii_Hemiaulus_sinensis 100% | Hemiaulus_hauckii_Hemiaulus_sinensis 100% | Asterionellopsis_cf._glacialis 50%, Thalassiosira_gravida 50% | Hemiaulus_hauckii_Hemiaulus_sinensis 100% | Asterionellopsis_cf._glacialis 100% |
| Coscinodiscus_granii | 2 | Centric_diatoms 100% | Centric_diatoms 100% | Centric_diatoms 100% | Centric_diatoms 100% | Centric_diatoms 100% |
| Melosira_arctica | 37 | Leptocylindrus_spp 51%, Thalassiosira_gravida 16%, Chaetoceros_spp 16% | Leptocylindrus_spp 51%, Thalassiosira_gravida 19%, Haslea_silbo 11% | Chaetoceros_spp 51%, Leptocylindrus_spp 19%, Centric_diatoms 16% | Leptocylindrus_spp 46%, Thalassiosira_gravida 27%, Chaetoceros_spp 19% | Leptocylindrus_spp 43%, Chaetoceros_spp 30%, Centric_diatoms 19% |
| Melosira_arctica2 | 20 | Thalassiosira_gravida 75%, Leptocylindrus_spp 15%, Chaetoceros_spp 5% | Thalassiosira_gravida 65%, Hemiaulus_hauckii_Hemiaulus_sinensis 35% | Centric_diatoms 65%, Chaetoceros_spp 15%, Thalassiosira_gravida 10% | Thalassiosira_gravida 95%, Leptocylindrus_spp 5% | Chaetoceros_spp 35%, Centric_diatoms 35%, Thalassiosira_gravida 30% |
| Plagioselmis_prolonga | 85 | Cryptophyceae 64%, Pyramimonas_spp 31%, Centric_diatoms 6% | Cryptophyceae 71%, Pyramimonas_spp 27%, Centric_diatoms 2% | Cryptophyceae 65%, Pyramimonas_spp 32%, Centric_diatoms 4% | Cryptophyceae 79%, Pyramimonas_spp 14%, Centric_diatoms 7% | Cryptophyceae 65%, Pyramimonas_spp 25%, Centric_diatoms 11% |
| Pyramimonas_spp | 10 | Pyramimonas_spp 80%, Centric_diatoms 10%, Cryptophyceae 10% | Pyramimonas_spp 90%, Cryptophyceae 10% | Pyramimonas_spp 100% | Pyramimonas_spp 70%, Cryptophyceae 20%, Centric_diatoms 10% | Pyramimonas_spp 90%, Chaetoceros_spp 10% |
| Skeletonema_marinoi | 263 | Leptocylindrus_spp 55%, Tenuicylindrus_belgicus 23%, Chaetoceros_spp 16% | Leptocylindrus_spp 42%, Tenuicylindrus_belgicus 35%, Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 15% | Tenuicylindrus_belgicus 72%, Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 19%, Chaetoceros_spp 8% | Leptocylindrus_spp 49%, Tenuicylindrus_belgicus 32%, Chaetoceros_spp 12% | Tenuicylindrus_belgicus 87%, Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 6%, Chaetoceros_spp 6% |
| Teleaulax_spp | 156 | Cryptophyceae 99%, Pyramimonas_spp 1% | Cryptophyceae 99%, Pyramimonas_spp 1% | Cryptophyceae 96%, Pyramimonas_spp 3%, Tenuicylindrus_belgicus 1% | Cryptophyceae 97%, Prorocentrum_redfieldii 1%, Centric_diatoms 1% | Cryptophyceae 96%, Pyramimonas_spp 2%, Centric_diatoms 1% |
| Thalassionema_nitzschioides | 2 | Thalassionema_spp 100% | Thalassionema_spp 100% | Thalassionema_spp 100% | Thalassionema_spp 100% | Thalassionema_spp 100% |
| Thalassiosira_levanderi | 181 | Chaetoceros_spp 64%, Centric_diatoms 28%, Thalassiosira_gravida 4% | Chaetoceros_spp 72%, Centric_diatoms 14%, Thalassiosira_gravida 7% | Centric_diatoms 71%, Chaetoceros_spp 23%, Scrippsiella_acuminata_like 3% | Chaetoceros_spp 60%, Thalassiosira_gravida 23%, Centric_diatoms 14% | Centric_diatoms 69%, Chaetoceros_spp 22%, Tenuicylindrus_belgicus 5% |

## Cohort and overlap removal

| Step | Dropped (all images) | Dropped (mapped) | Mapped remaining |
|---|---|---|---|
| Archive PNGs | | | 13,837 |
| 1. Byte copies of SYKE 2022 / Utö 2021 | 52,562 | 12,751 | 1,086 |
| 2. Pixel copies | 100 | 0 | 1,086 |
| 3. Run 099 Utö 2021 bins | 0 | 0 | 1,086 |
| 4. Duplicates inside 2025 | 3 | 3 | 1,083 |
| 5. Load failures | 0 | 0 | 1,083 |

Measurement failures at the feature stage: 0.

By bin year: 2016 56, 2017 4, 2018 32, 2019 2, 2023 793, 2024 196.
By IFCB unit: IFCB114 94, IFCB167 989.
Noise-gated share 0.0000; library NaN rate 0.00000; v3 and v3.1 differ on 136 crops.

## Checks

1. **Pipeline reproduction on 512 Utö 2021 crops: passed.** Direct measurements differ from the run 099 cache by at most 0.0e+00; gate flags equal: True. Agreement with run 123: V3 100.00%, V3_no_offsets 100.00%, IMG092_A6 100.00%, LIB_R4_v2 100.00%.
2. **Coverage:** v3 1,083, v3.1 1,083, IMG092+A6 1,083, LIB-R4 v2 1,083, IMG092 1,083 of 1,083.
3. **Hashes: passed.** Run 108 (12 files) and run 122 (67 files) recompute; the run 092 image head, the run 044 estimators, the three archive MD5 values and the MAPPING.csv SHA-256 match.
4. **Bootstrap code:** reproduces run 099's stored IMG092 − LIB-R4 comparison.

## Limits

- Baltic SYKE IFCB data from the same group and instrument type as Utö 2021; fresh images, not an unrelated site.
- SYKE 2022 file names carry no bin, so same-sample siblings of SYKE 2022 images cannot be removed; S2 is the guard against that.
- 3 classes, with a folder mapping made from file names. Keeping Skeletonema and T. levanderi in Centric_diatoms is a judgment call; S1 drops the class.
- The interval resamples IFCB bins and does not cover site-to-site variation.
- Comparisons across training sets do not isolate method changes: v3, v3.1 and IMG092+A6 were fitted on more crops than LIB-R4 v2 and IMG092.
- v3 was selected after seeing results on the Med pool (run 122); v3.1 was selected after seeing results on Utö 2021.

## Desktop verification (11 December 2026)

Recomputed independently from the archives and `predictions.csv` with a separate script; the run 125 code was not reused.

- **Cohort.**
  - Fresh MD5s of all three archives give 1,086 mapped 2025 images that are not byte copies of SYKE 2022 or Utö 2021. The cohort is those, minus the 3 conflicting-label duplicates: 1,083 crops in 79 bins.
  - Every cohort member is a non-copy. Every label matches `MAPPING.csv`.
  - By instrument and year: IFCB167 989 crops (2023: 793, 2024: 196); IFCB114 94 crops (2016–2019).
- **Scores.** Macro-F1 over the 3 eligible classes, with any other prediction counted wrong:

  | Model | Macro-F1 |
  |---|---:|
  | v3 | 61.78 |
  | v3.1 | 58.84 |
  | IMG092+A6 | 73.28 |
  | LIB-R4 v2 | 58.14 |
  | IMG092 | 72.28 |

  All five equal `metrics.json`.
- **Intervals.** Bin bootstrap, 2,000 draws, seed 42. All five comparisons reproduce to the second decimal:

  | Comparison | Difference (95% interval) |
  |---|---|
  | P1 | +0.71 (−0.73 to +2.73) |
  | P2 | −2.93 (−3.94 to −0.48) |
  | P3 | +3.64 (+1.25 to +5.44) |
  | P4 | +0.99 (+0.03 to +5.47) |
  | P5 | −13.44 (−18.83 to −7.27) |

- **Sign-rule inputs.** Per-class F1 differences in Centric / Chaetoceros / Cryptophyceae order:

  | Comparison | Centric | Chaetoceros | Cryptophyceae |
  |---|---:|---:|---:|
  | P2 | −8.01 | −2.20 | +1.41 |
  | P3 | +8.03 | +5.22 | −2.33 |
  | P4 | +2.78 | +0.21 | 0.00 |

  The "inconclusive" verdicts follow mechanically.
- **Reading.**
  - The Med offsets helped on this archive (P2 below 0), the opposite of Utö 2021. Their cross-site effect is site-dependent, so v3 stays and v3.1 stays a diagnostic, as the amendment decided.
  - v3 beats LIB-R4 v2 here (P3, interval above 0), but Cryptophyceae moves against it, so by the rule this is not a "better" verdict.
  - The image heads lead the glass boxes by 11 to 14 points. Nearly all of that gap is Centric_diatoms, a mapping the amendment flags as a judgment call. In S1 (Centric dropped; 2 classes, since Pyramimonas has only 10 crops) all five models score 90.8 to 93.4.
  - The cohort is small, and 91% of it comes from IFCB167, an instrument not seen before. The intervals are wide accordingly.
