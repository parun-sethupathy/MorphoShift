# Run 121 stage 5: arm A4 (stronger EBM fitting)

**A4 is not adopted.** Seed 44 not run (futility stop, Addendum E): fails 1_seed42_gain_ge_0.30.

A4 (`outer_bags=16`, `interactions=10`, allowed pairs only) against A0, seed 42: gain +0.2994 points (rule 1 needs at least +0.30; shown to 4 decimals because the gain sits at the threshold) (95% interval 0.18 to 0.63), fixes 314 against breaks 215. Seed 44: not run (futility stop, Addendum E).

Scores are macro-F1 over 15 classes on pooled out-of-fold predictions of the 55-day pool (36,983 crops). Seed 42 is the StratifiedGroupKFold assignment (primary); seed 44 is the random day split (Addendum A). The reference is A0 (stage 2, reused unchanged).

## Rule outcomes (section 5)

| Rule | Outcome |
|---|---|
| 1_seed42_gain_ge_0.30 | **fail** |
| 2_seed44_gain_gt_0 | not run (seed 44 not run) |
| 3_seed42_lower_bound_gt_-0.25 | pass |
| 4_fixes_gt_breaks_seed42 | pass |
| 5_noise03_drop_rise_le_0.50 | pass |
| 6_residual_share_le_10pct | pass |

Decision: **not adopted**. Seed 44 not run (futility stop, Addendum E): fails 1_seed42_gain_ge_0.30.

The noise03 drop rises by +0.02 points (limit +0.50). The mean residual decision share is 5.92% (limit 10%).

## Settings

A4 changes `outer_bags` 1 to 16 and `interactions` 3 to 10; all else as A0 (allowed group pairs only, monotonisation after fitting). `n_jobs` per fold: 42_0 12, 42_1 4, 42_2 4, 42_3 4, 42_4 4 (fold 0 ran at the checked value 12; folds 1-4 were rerun at the reference value 4 after a four-process attempt was killed for memory). The Addendum E check (3,000 rows, 1,000 predictions, `n_jobs` 4 against 12): identical predictions = True (max absolute probability difference 0.00e+00).

## Arms

| Arm | Seed | Macro-F1 | Accuracy | ECE | noise03 drop | Residual share |
|---|---|---|---|---|---|---|
| A0 | 42 | 92.58 | 92.79 | 0.005 | 1.85 | 6.2% |
| A4 | 42 | 92.88 | 93.06 | 0.006 | 1.88 | 5.9% |
| IMG090 | 42 | 96.31 | 96.87 | 0.013 | 2.35 | n/a |
| IMG092 | 42 | 96.44 | 97.00 | 0.012 | 0.99 | n/a |

The noise03 drop is clean minus noise03 macro-F1 on the 27,385 training crops that have a noise03 view (image heads: the 1,000-crop development panel; not comparable).

## Per-class F1 (A0 and A4)

| Class | A0 seed 42 | A4 seed 42 | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 97.94 | 97.98 | +0.05 |
| Centric_diatoms | 92.46 | 92.71 | +0.25 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 58.86 | 59.96 | +1.10 |
| Chaetoceros_spp | 91.01 | 91.32 | +0.31 |
| Cryptophyceae | 97.08 | 97.44 | +0.35 |
| Haslea_silbo | 99.52 | 99.61 | +0.08 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 96.14 | 96.25 | +0.11 |
| Leptocylindrus_spp | 92.44 | 92.70 | +0.26 |
| Proboscia_spp._Rhizosolenia_spp | 90.71 | 91.04 | +0.32 |
| Prorocentrum_redfieldii | 99.25 | 99.32 | +0.07 |
| Pyramimonas_spp | 91.47 | 92.46 | +0.99 |
| Scrippsiella_acuminata_like | 92.53 | 92.59 | +0.07 |
| Tenuicylindrus_belgicus | 96.47 | 96.84 | +0.37 |
| Thalassionema_spp | 98.22 | 98.17 | -0.05 |
| Thalassiosira_gravida | 94.62 | 94.83 | +0.21 |

Per-class F1 is for interpretation only; adoption follows the rule.

## Fixes, breaks and residual share

| Seed | Fixes | Breaks | Net | Residual share A0 | Residual share A4 |
|---|---|---|---|---|---|
| 42 | 314 | 215 | +99 | 6.16% | 5.92% |

## noise03 drop

| Seed | A0 drop | A4 drop | Rise |
|---|---|---|---|
| 42 | 1.85 | 1.88 | +0.02 |

## Terms and fit times by outer fold, seed 42

| Fold | Terms A4 | Pair terms A4 | Group pairs A4 | Terms A0 | A4 seconds | A0 seconds | Non-monotone |
|---|---|---|---|---|---|---|---|
| 0 | 60 | 10 | CHAIN+SHAPE, CHAIN+SIZE, CHAIN+TEXTURE, SHAPE+SIZE, SIZE+TEXTURE | 53 | 5113 | 251 | 0 |
| 1 | 60 | 10 | CHAIN+SHAPE, CHAIN+SIZE, CHAIN+TEXTURE, SHAPE+SIZE, SIZE+TEXTURE | 53 | 1782 | 213 | 0 |
| 2 | 60 | 10 | CHAIN+SHAPE, CHAIN+SIZE, CHAIN+TEXTURE, SHAPE+SIZE, SIZE+TEXTURE | 53 | 818 | 138 | 0 |
| 3 | 60 | 10 | CHAIN+SHAPE, CHAIN+SIZE, CHAIN+TEXTURE, SIZE+TEXTURE | 53 | 1785 | 148 | 0 |
| 4 | 60 | 10 | CHAIN+SHAPE, CHAIN+TEXTURE, SIZE+TEXTURE | 53 | 818 | 207 | 0 |

## Gap to the image heads (image head minus our model; positive favours the image head)

| Head | Seed | Gap to A0 (95% interval) | Gap to A4 (95% interval) |
|---|---|---|---|
| IMG090 | 42 | +3.73 (2.91 to 5.42) | +3.43 (2.61 to 5.05) |
| IMG092 | 42 | +3.86 (3.04 to 5.60) | +3.56 (2.77 to 5.23) |

Image-head predictions are the stage-2 values; the heads were not refitted (Addendum E).

## Limits

- Inputs, residual, weights, monotonisation and the allowed-pair restriction are A0's; only `outer_bags` and `interactions` differ.
- With `interactions=10`, the EBM may select fewer pair terms than 10 when few allowed pairs carry signal; the count is reported per fold.
- noise03 views exist only for training crops (74% of the pool); see stage 2 for the asymmetry inherited from run 105.
- Seed 44 is a different fold assignment, not a different fitting seed. No multiplicity correction. No reserved crop was read.
- Seed 44 was not run: the futility stop of Addendum E applied after seed 42, so rule 2 was not evaluated.

## Desktop verification (2026-12-10)

Checked independently, after the desktop app resumed folds 1–4 itself:
- `oof_a4_42.csv`: 36,983 rows, in the stage-2 ROI order, with 0 reserved_test ROIs. Every row's fold matches `folds.json`.
- Recomputed with scikit-learn: A0 92.5818 and A4 92.8812 macro-F1, a gain of +0.2994. Rule 1 needs at least +0.30, so it fails by 0.0006. The value is not rounded in the decision. The noise03 drop is 1.855 against 1.879, with 314 fixes and 215 breaks, as reported.
- `unittest discover`: tests OK. No run 000–120 file changed.
- Per-class F1 change from A0 to A4 is ≥ 0 for every class (within rounding). The largest changes are *C. curvisetus* +1.1 and Pyramimonas +1.0.

Run history: the executor ran fold 0 at `n_jobs=12` (5,114 s). It then started folds 1–4 as four parallel processes at `n_jobs=12`. All four were killed at 03:09 on 10 December, with "worker process unexpectedly terminated", and the machine restarted at 03:14. The killed logs are kept in `work/crashed_0310/`. The desktop app reran folds 1–4 as two processes at the reference `n_jobs=4`, which Addendum E always allows. Each fold took about 818 s, so the slow fold 0 was CPU oversubscription. Addendum E's check found identical predictions for `n_jobs` 4 and 12.

Reading: A4 gives a small, clean, noise-neutral gain whose 95% interval excludes zero (0.18 to 0.63). It sits 0.0006 below the pre-declared adoption threshold, and the rule is applied as written.
