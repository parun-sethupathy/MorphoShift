# Run 121 stage 4: arm A3 (texture and ring-wedge families)

**A3 is not adopted.** Seed 44 not run (futility stop, Addendum D): fails 5_noise03_drop_rise_le_0.50.

A3 against A0, seed 42: gain +0.66 points (95% interval 0.41 to 1.10), fixes 641 against breaks 400. Seed 44: not run (futility stop, Addendum D).

Scores are macro-F1 over 15 classes on pooled out-of-fold predictions of the 55-day pool (36,983 crops). Seed 42 is the StratifiedGroupKFold assignment (primary); seed 44 is the random day split (Addendum A). The reference is A0 (stage 2); in a fold where no family is selected, A3's predictions are A0's.

## Rule outcomes (section 5)

| Rule | Outcome |
|---|---|
| 1_seed42_gain_ge_0.30 | pass |
| 2_seed44_gain_gt_0 | not run (seed 44 not run) |
| 3_seed42_lower_bound_gt_-0.25 | pass |
| 4_fixes_gt_breaks_seed42 | pass |
| 5_noise03_drop_rise_le_0.50 | **fail** |
| 6_residual_share_le_10pct | pass |

Decision: **not adopted**. Seed 44 not run (futility stop, Addendum D): fails 5_noise03_drop_rise_le_0.50.

The noise03 drop rises by +2.35 points (limit +0.50). The mean residual decision share is 5.28% (limit 10%).

## Selection by outer fold, seed 42

| Fold | Selected | Inner base | Inner +texture | Inner +ring-wedge | Inner +both | Gain texture | Gain ring-wedge | Step-2 gain |
|---|---|---|---|---|---|---|---|---|
| 0 | ringwedge | 90.63 | 90.72 | 91.18 | 91.28 | +0.09 | +0.54 | 0.10 |
| 1 | ringwedge | 92.27 | 92.33 | 92.84 | 92.84 | +0.06 | +0.57 | -0.01 |
| 2 | ringwedge | 93.10 | 93.01 | 93.45 | 93.38 | -0.09 | +0.35 | -0.07 |
| 3 | ringwedge | 91.98 | 91.91 | 92.76 | 92.65 | -0.07 | +0.78 | -0.11 |
| 4 | ringwedge | 92.59 | 92.54 | 93.21 | 93.10 | -0.05 | +0.62 | -0.11 |

Inner scores are pooled out-of-fold macro-F1 (points) over the three inner day-grouped folds of each outer fitting set, with the Addendum D approximation for the inner estimates. A family needs a gain of at least +0.30 over the inner A0 baseline (step 1) or over the first family (step 2).

## Arms

| Arm | Seed | Macro-F1 | Accuracy | ECE | noise03 drop | Residual share |
|---|---|---|---|---|---|---|
| A0 | 42 | 92.58 | 92.79 | 0.005 | 1.85 | 6.2% |
| A3 | 42 | 93.25 | 93.45 | 0.004 | 4.20 | 5.3% |
| IMG090 | 42 | 96.31 | 96.87 | 0.013 | 2.35 | n/a |
| IMG092 | 42 | 96.44 | 97.00 | 0.012 | 0.99 | n/a |

The noise03 drop is clean minus noise03 macro-F1 on the 27,385 training crops that have a noise03 view (image heads: the 1,000-crop development panel; not comparable). The 15 estimated concept inputs stay clean under noise03 and the family columns are re-measured on the noisy pixels, as for A1.

## Per-class F1 (A0 and A3)

| Class | A0 seed 42 | A3 seed 42 | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 97.94 | 98.49 | +0.55 |
| Centric_diatoms | 92.46 | 92.71 | +0.25 |
| **Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus** | 58.86 | 59.69 | +0.84 |
| Chaetoceros_spp | 91.01 | 91.57 | +0.55 |
| Cryptophyceae | 97.08 | 97.69 | +0.60 |
| Haslea_silbo | 99.52 | 99.72 | +0.20 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 96.14 | 96.88 | +0.74 |
| Leptocylindrus_spp | 92.44 | 93.56 | +1.12 |
| Proboscia_spp._Rhizosolenia_spp | 90.71 | 92.29 | +1.58 |
| Prorocentrum_redfieldii | 99.25 | 99.35 | +0.10 |
| Pyramimonas_spp | 91.47 | 92.67 | +1.20 |
| Scrippsiella_acuminata_like | 92.53 | 92.77 | +0.24 |
| Tenuicylindrus_belgicus | 96.47 | 97.21 | +0.74 |
| Thalassionema_spp | 98.22 | 99.14 | +0.93 |
| Thalassiosira_gravida | 94.62 | 94.94 | +0.32 |

Per-class F1 is for interpretation only; adoption follows the rule. *Chaetoceros curvisetus* is in bold.

## Fixes, breaks and residual share

| Seed | Fixes | Breaks | Net | Residual share A0 | Residual share A3 |
|---|---|---|---|---|---|
| 42 | 641 | 400 | +241 | 6.16% | 5.28% |

## noise03 drop

| Seed | A0 drop | A3 drop | Rise |
|---|---|---|---|
| 42 | 1.85 | 4.20 | +2.35 |

## Family measurement (NaN and failures)

- clean pool (36,983 crops): 0 measurement failures, 0 crops with at least one NaN value; per-column NaN count [0]. A crop with no blob is NaN in all 26 columns and takes the fitting-row median.
- noise03 training crops (27,385): 0 measurement failures, 255 crops with at least one NaN value; per-column NaN count [255]. A crop with no blob is NaN in all 26 columns and takes the fitting-row median.

## Gap to the image heads (image head minus our model; positive favours the image head)

| Head | Seed | Gap to A0 (95% interval) | Gap to A3 (95% interval) |
|---|---|---|---|
| IMG090 | 42 | +3.73 (2.91 to 5.42) | +3.06 (2.35 to 4.57) |
| IMG092 | 42 | +3.86 (3.04 to 5.60) | +3.19 (2.48 to 4.70) |

Image-head predictions are the stage-2 values; the heads were not refitted (Addendum D).

## Limits

- Texture columns are the `ifcb-features` v1.0.0 values, kept alongside the recorded schema texture inputs, which come from a different pipeline (Addendum B). Family columns have no recorded values, so fitting rows and assessment rows both carry the measured values.
- Inner selection uses the cross-fitted concept estimates of Addendum D, which were fitted partly on inner assessment rows' recorded concept values (never labels). This affects the inner baseline and every candidate alike and never the outer assessment.
- Selection can differ by fold; the reported A3 is the pooled predictions of whatever each fold selected, so it is not one fixed model.
- No monotone constraint is declared for any new column; ring-wedge columns carry main effects only and the EBM keeps A0's settings and 3 interactions.
- noise03 views exist only for training crops (74% of the pool); see stage 2 for the asymmetry inherited from run 105.
- Seed 44 is a different fold assignment, not a different fitting seed. No multiplicity correction. No reserved crop was read.
- Seed 44 was not run: the futility stop of Addendum D applied after seed 42, so rule 2 was not evaluated.

## Desktop verification (2026-12-09)

Checked independently of the executor's Result:
- `oof_a3_42.csv`: 36,983 rows, in the stage-2 ROI order, with 0 reserved_test ROIs. Every row's fold matches `folds.json`.
- `families.npz`: 36,983 × 26, with 0 reserved ROIs.
- Recomputed with scikit-learn: A3 93.25 against A0 92.58 macro-F1, with 641 fixes and 400 breaks. The noise03 drop is 4.20 against 1.85 on 27,385 crops, so rule 5 fails by +2.35, as reported.
- `unittest discover`: 37 tests OK. No run 000–120 file changed.
- Per-class F1 change from A0 to A3 is positive for all 15 classes (+0.1 to +1.6). The largest changes are Proboscia/Rhizosolenia +1.6, Pyramimonas +1.2 and Leptocylindrus +1.1. *C. curvisetus* gains +0.8.

Reading: ring-wedge was selected in every fold and gives a broad clean gain, but its bands are measured on the pixels and degrade under noise03. In the run 105 harness, A0's Swin-derived inputs and residual stay clean under noise03, while pixel-measured columns do not. That is the same asymmetry that decided A1. The image heads, whose Swin features do see the noise, drop 2.35 (IMG090) and 0.99 (IMG092) on the development panel. The decision stands as the rule gives it.
