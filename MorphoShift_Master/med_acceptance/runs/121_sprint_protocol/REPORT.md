# Run 121 stage 2: A0, A1a and A1b in 55-day cross-validation

**A1 is not adopted.** Neither sub-arm passes the section 5 rule; A1 is not adopted.

- A1a against A0: seed-42 gain +0.43 points (95% interval 0.17 to 0.82), seed-44 gain +0.22, fixes 553 against breaks 431. It fails: 5_noise03_drop_rise_le_0.50.
- A1b against A0: seed-42 gain +0.37 points (95% interval -0.11 to 1.29), seed-44 gain +0.09, fixes 932 against breaks 841. It fails: 5_noise03_drop_rise_le_0.50.

Scores are macro-F1 over 15 classes on pooled out-of-fold predictions of the 55 development-pool days (27,385 training plus 9,598 development crops). Seed 42 is the StratifiedGroupKFold assignment (primary); seed 44 is the random day split (Addendum A). Folds, rule and bootstrap follow `AMENDMENT.md`.

## Arms

| Arm | Seed | Macro-F1 | Accuracy | ECE | noise03 drop | Residual share |
|---|---|---|---|---|---|---|
| A0 | 42 | 92.58 | 92.79 | 0.005 | 1.85 | 6.2% |
| A1a | 42 | 93.01 | 93.12 | 0.005 | 8.19 | 6.1% |
| A1b | 42 | 92.95 | 93.04 | 0.004 | 11.33 | 7.4% |
| IMG090 | 42 | 96.31 | 96.87 | 0.013 | 2.35 (n=1000) | n/a |
| IMG092 | 42 | 96.44 | 97.00 | 0.012 | 0.99 (n=1000) | n/a |
| A0 | 44 | 92.75 | 92.92 | 0.007 | 1.67 | 6.5% |
| A1a | 44 | 92.97 | 93.06 | 0.004 | 8.42 | 6.3% |
| A1b | 44 | 92.84 | 92.95 | 0.005 | 12.46 | 7.4% |
| IMG090 | 44 | 96.39 | 96.97 | 0.012 | 3.12 (n=1000) | n/a |
| IMG092 | 44 | 96.45 | 97.05 | 0.012 | 1.19 (n=1000) | n/a |

The noise03 drop is clean minus noise03 macro-F1 on the crops that have a noise03 view: 27,385 training crops for A0, A1a and A1b (74.0% of the pool), and the 1,000-crop development panel of run 092 for the image heads. The two are not comparable with each other.

## Comparisons with A0

| Comparison | Seed | Gain | 95% interval | Fixes | Breaks |
|---|---|---|---|---|---|
| A1a_vs_A0 | 42 | +0.43 | 0.17 to 0.82 | 553 | 431 |
| A1b_vs_A0 | 42 | +0.37 | -0.11 to 1.29 | 932 | 841 |
| A1a_vs_A0 | 44 | +0.22 | -0.03 to 0.48 | 502 | 449 |
| A1b_vs_A0 | 44 | +0.09 | -0.43 to 0.58 | 901 | 889 |

## Rule outcomes (section 5, seed 42 unless stated)

| Rule | A1a | A1b |
|---|---|---|
| 1_seed42_gain_ge_0.30 | pass | pass |
| 2_seed44_gain_gt_0 | pass | pass |
| 3_seed42_lower_bound_gt_-0.25 | pass | pass |
| 4_fixes_gt_breaks_seed42 | pass | pass |
| 5_noise03_drop_rise_le_0.50 | fail | fail |
| 6_residual_share_le_10pct | pass | pass |

The noise03 drop rises by +6.34 points for A1a and +9.47 for A1b (seed 44: +6.75 and +10.78). A1a minus A1b at seed 42 is +0.07 points.

## A0 per-class F1

| Class | Seed 42 | Seed 44 |
|---|---|---|
| Asterionellopsis_cf._glacialis | 97.94 | 98.17 |
| Centric_diatoms | 92.46 | 93.07 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 58.86 | 58.55 |
| Chaetoceros_spp | 91.01 | 91.03 |
| Cryptophyceae | 97.08 | 96.95 |
| Haslea_silbo | 99.52 | 99.63 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 96.14 | 96.68 |
| Leptocylindrus_spp | 92.44 | 92.58 |
| Proboscia_spp._Rhizosolenia_spp | 90.71 | 90.42 |
| Prorocentrum_redfieldii | 99.25 | 99.15 |
| Pyramimonas_spp | 91.47 | 91.38 |
| Scrippsiella_acuminata_like | 92.53 | 93.37 |
| Tenuicylindrus_belgicus | 96.47 | 97.50 |
| Thalassionema_spp | 98.22 | 98.72 |
| Thalassiosira_gravida | 94.62 | 94.09 |

## Image heads and the gap

The A1 choice is none. IMG090 scores 96.31 (seed 42) and 96.39 (seed 44); IMG092 scores 96.44 and 96.45. The image heads do not enter the A1 decision.

| Arm | Gap to IMG090, seed 42 (95% interval) | Gap, seed 44 |
|---|---|---|
| A0 | +3.73 (2.91 to 5.42) | +3.64 |
| A1a | +3.29 (2.60 to 4.77) | +3.42 |
| A1b | +3.36 (2.86 to 4.48) | +3.55 |

Reference: the chosen configuration for the later arms is A0.

## Limits

- noise03 views exist only for training crops (arms) and for the 1,000-crop development panel (image heads); the development crops have no noise03 library, so the arms' noise03 numbers cover 74% of the pool.
- As in run 105, the noise03 view perturbs the library columns, the Feret swap column and, for A1a and A1b, the measured inputs; the concept estimates and the Swin residual input stay clean.
- The noise03 comparison is asymmetric by inheritance from run 105: A0's concept estimates stay clean under noise03, while A1a and A1b re-measure their inputs on the noisy pixels (255 of 27,385 noisy crops had no blob and take the fitting-row median). Part of A1's larger drop is therefore that A0 is not exposed to noise on those inputs. The rule is applied as written regardless.
- IMG092 here uses the run 044 noisy training views of the fitting crops that have one (a subset of the 5,000), since development crops have no such views. It is not the exact run 092 recipe. Views used per fold: 4869, 3466, 4271, 4011, 3383 (seed 42).
- No multiplicity correction; both A1 sub-arms were pre-declared (Addendum B). A1b's measured inputs follow the `ifcb-features` v1.0.0 definitions in `morphoshift/measure.py`, which match the recorded values for 7 of 16 inputs only.
- Seed 44 is a different fold assignment, not a different fitting seed; all fits use the fixed seeds of the reference recipe.
- No reserved, SYKE 2022, DAPlankton or WHOI crop was read.

## Desktop verification (2026-12-09)

Checked independently of the executor's Result:
- `oof_42.csv` and `oof_44.csv` hold 36,983 rows each, the same ROI set as the 55-day pool, no duplicates, and 0 reserved_test ROIs. Every row's fold matches `folds.json` for its seed.
- Macro-F1 recomputed from the OOF files with scikit-learn matches the table above for all five heads on both seeds. The noise03 drops recompute to 1.85 (A0), 8.19 (A1a) and 11.33 (A1b) at seed 42, so the rule 5 rises of +6.34 and +9.48 are reproduced.
- `unittest discover -s morphoshift/tests`: 18 tests OK. No file in runs 000-120 was modified during stage 2.

On the asymmetry caveat: the image-only heads, whose Swin features are recomputed on noisy pixels, drop 2.35 (IMG090) and 0.99 (IMG092) on the development panel at seed 42. A0's estimated inputs come from the same Swin features, so exposing them to noise would plausibly add a drop of the same order, not the 6.3 points needed to bring A1a within the 0.50 cap. The caveat does not change the decision, and the rule is not revisited after seeing the result.
