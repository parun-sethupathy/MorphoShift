# Run 121 stage 3: arm A2 (outside training crops)

- **our model (LIB-R4 v2):** A2 is not adopted. Neither A2p nor A2r passes the section 5 rule; A2 is not adopted.
- **IMG090:** A2 is not adopted. Neither A2p nor A2r passes the section 5 rule; A2 is not adopted.
- **IMG092:** A2 is not adopted. Neither A2p nor A2r passes the section 5 rule; A2 is not adopted.

Outside crops enter every training fold at 0.5 times their class weight and are never scored. Scores are macro-F1 over 15 classes on pooled out-of-fold predictions of the 55-day pool (36,983 crops). Seed 42 is the StratifiedGroupKFold assignment (primary); seed 44 is the random day split (Addendum A). The reference for our model is A0 (stage 2); for the image heads it is IMG090 and IMG092. Rule 6 (residual share) does not apply to the image heads (Addendum C).

## Outside rows used

| Source | Mapped to | Sub-arm | In cache | `failed` dropped | Used | `gated` among used |
|---|---|---|---|---|---|---|
| syke2022 | Pyramimonas_spp | A2p | 1,224 | 0 | 1,224 | 0 |
| whoi_pyramimonas | Pyramimonas_spp | A2p | 595 | 0 | 595 | 275 |
| whoi_rhizosolenia | Proboscia_spp._Rhizosolenia_spp | A2r | 2,000 | 0 | 2,000 | 331 |

Run 110 kept `gated` rows for training (the flag only records that the 0.6-sigma smoothing was applied before the grid measurements) and dropped `failed` rows; the same is done here. Totals: A2p 1,819 rows, A2r 2,000 rows.

## Checks before scoring (`work/checks_a2.json`)

| Source | x max abs | direct max abs | L max abs | min cosine (x, direct, L) | gate flags differing | Passed |
|---|---|---|---|---|---|---|
| syke2022 | 0.0039 | 0 | 0 | 1.000000, 1.000000, 1.000000 | 0 | yes |
| whoi_pyramimonas | 0.002 | 0 | 0 | 1.000000, 1.000000, 1.000000 | 0 | yes |
| whoi_rhizosolenia | 0.031 | 0 | 0 | 1.000000, 1.000000, 1.000000 | 0 | yes |

Fifty crops per source (seed 42), recomputed with the project functions. The IMG090 sample-weight form reproduced the stage-2 predictions on seed 42 fold 0 for all 8,280 crops: identical (max probability difference 0). IMG092 in the same form: identical.

## Arms

| Arm | Seed | Macro-F1 | Accuracy | ECE | noise03 drop | Residual share |
|---|---|---|---|---|---|---|
| A0 | 42 | 92.58 | 92.79 | 0.005 | 1.85 | 6.2% |
| A2p | 42 | 88.10 | 89.42 | 0.017 | 2.02 | 5.9% |
| A2r | 42 | 90.40 | 90.97 | 0.007 | 1.60 | 6.0% |
| IMG090 | 42 | 96.31 | 96.87 | 0.013 | 2.35 | n/a |
| IMG092 | 42 | 96.44 | 97.00 | 0.012 | 0.99 | n/a |
| IMG090+A2p | 42 | 96.34 | 96.89 | 0.014 | 4.10 | n/a |
| IMG090+A2r | 42 | 96.25 | 96.85 | 0.013 | 3.92 | n/a |
| IMG092+A2p | 42 | 96.40 | 96.95 | 0.013 | 1.07 | n/a |
| IMG092+A2r | 42 | 96.37 | 96.95 | 0.012 | 0.79 | n/a |
| A0 | 44 | 92.75 | 92.92 | 0.007 | 1.67 | 6.5% |
| A2p | 44 | 88.55 | 89.75 | 0.015 | 1.91 | 6.2% |
| A2r | 44 | 90.57 | 91.16 | 0.007 | 1.09 | 6.3% |
| IMG090 | 44 | 96.39 | 96.97 | 0.012 | 3.12 | n/a |
| IMG092 | 44 | 96.45 | 97.05 | 0.012 | 1.19 | n/a |
| IMG090+A2p | 44 | 96.42 | 96.99 | 0.013 | 3.97 | n/a |
| IMG090+A2r | 44 | 96.32 | 96.92 | 0.013 | 4.96 | n/a |
| IMG092+A2p | 44 | 96.48 | 97.04 | 0.012 | 1.82 | n/a |
| IMG092+A2r | 44 | 96.41 | 97.02 | 0.012 | 1.73 | n/a |

The noise03 drop is clean minus noise03 macro-F1 on the crops that have a noise03 view: 27,385 training crops for our model, and the 1,000-crop development panel of run 092 for the image heads. The two are not comparable with each other.

## Rule outcomes (section 5)

### Our model against A0

| Rule | A2p | A2r |
|---|---|---|
| 1_seed42_gain_ge_0.30 | fail | fail |
| 2_seed44_gain_gt_0 | fail | fail |
| 3_seed42_lower_bound_gt_-0.25 | fail | fail |
| 4_fixes_gt_breaks_seed42 | fail | fail |
| 5_noise03_drop_rise_le_0.50 | pass | pass |
| 6_residual_share_le_10pct | pass | pass |
| all rules | **fail** | **fail** |

| Sub-arm | Seed-42 gain (95% interval) | Seed-44 gain (95% interval) | Fixes / breaks, seed 42 | Fixes / breaks, seed 44 | noise03 drop rise (42 / 44) |
|---|---|---|---|---|---|
| A2p | -4.48 (-5.80 to -3.47) | -4.20 (-5.77 to -3.08) | 267 / 1515 | 233 / 1405 | +0.16 / +0.24 |
| A2r | -2.18 (-3.48 to -1.31) | -2.18 (-3.95 to -1.31) | 359 / 1032 | 383 / 1033 | -0.26 / -0.59 |

Decision: **none**. Neither A2p nor A2r passes the section 5 rule; A2 is not adopted.

### IMG090 against IMG090

| Rule | A2p | A2r |
|---|---|---|
| 1_seed42_gain_ge_0.30 | fail | fail |
| 2_seed44_gain_gt_0 | pass | fail |
| 3_seed42_lower_bound_gt_-0.25 | fail | fail |
| 4_fixes_gt_breaks_seed42 | pass | fail |
| 5_noise03_drop_rise_le_0.50 | fail | fail |
| all rules | **fail** | **fail** |

| Sub-arm | Seed-42 gain (95% interval) | Seed-44 gain (95% interval) | Fixes / breaks, seed 42 | Fixes / breaks, seed 44 | noise03 drop rise (42 / 44) |
|---|---|---|---|---|---|
| A2p | +0.03 (-0.32 to 0.22) | +0.03 (-0.35 to 0.20) | 126 / 119 | 127 / 120 | +1.75 / +0.84 |
| A2r | -0.06 (-0.27 to 0.13) | -0.07 (-0.24 to 0.06) | 79 / 89 | 88 / 107 | +1.57 / +1.84 |

Decision: **none**. Neither A2p nor A2r passes the section 5 rule; A2 is not adopted.

### IMG092 against IMG092

| Rule | A2p | A2r |
|---|---|---|
| 1_seed42_gain_ge_0.30 | fail | fail |
| 2_seed44_gain_gt_0 | pass | fail |
| 3_seed42_lower_bound_gt_-0.25 | fail | fail |
| 4_fixes_gt_breaks_seed42 | fail | fail |
| 5_noise03_drop_rise_le_0.50 | pass | pass |
| all rules | **fail** | **fail** |

| Sub-arm | Seed-42 gain (95% interval) | Seed-44 gain (95% interval) | Fixes / breaks, seed 42 | Fixes / breaks, seed 44 | noise03 drop rise (42 / 44) |
|---|---|---|---|---|---|
| A2p | -0.04 (-0.44 to 0.13) | +0.04 (-0.33 to 0.21) | 101 / 121 | 116 / 121 | +0.08 / +0.63 |
| A2r | -0.07 (-0.29 to 0.13) | -0.03 (-0.18 to 0.15) | 82 / 102 | 70 / 80 | -0.20 / +0.54 |

Decision: **none**. Neither A2p nor A2r passes the section 5 rule; A2 is not adopted.

## Per-class F1 of the two target classes (interpretation only)

| Arm | Seed | Pyramimonas_spp | Proboscia_spp._Rhizosolenia_spp |
|---|---|---|---|
| A0 | 42 | 91.47 | 90.71 |
| A2p | 42 | 63.02 | 90.07 |
| A2r | 42 | 87.32 | 81.02 |
| IMG090 | 42 | 91.31 | 96.36 |
| IMG092 | 42 | 91.36 | 96.48 |
| IMG090+A2p | 42 | 91.77 | 96.39 |
| IMG090+A2r | 42 | 91.12 | 96.00 |
| IMG092+A2p | 42 | 91.67 | 96.42 |
| IMG092+A2r | 42 | 91.40 | 96.00 |
| A0 | 44 | 91.38 | 90.42 |
| A2p | 44 | 64.18 | 89.91 |
| A2r | 44 | 89.14 | 80.81 |
| IMG090 | 44 | 91.63 | 95.78 |
| IMG092 | 44 | 91.44 | 95.84 |
| IMG090+A2p | 44 | 92.08 | 95.90 |
| IMG090+A2r | 44 | 91.53 | 95.53 |
| IMG092+A2p | 44 | 92.20 | 95.83 |
| IMG092+A2r | 44 | 91.50 | 95.76 |

## Residual decision share

| Arm | Seed 42 mean share | Seed 44 mean share |
|---|---|---|
| A0 | 6.16% | 6.47% |
| A2p | 5.91% | 6.16% |
| A2r | 5.99% | 6.28% |

## Gap to the image heads (image head minus our model; positive favours the image head)

| Pair | Gap, seed 42 (95% interval) | Gap, seed 44 (95% interval) |
|---|---|---|
| A0 vs IMG090 | +3.73 (2.91 to 5.42) | +3.64 (2.93 to 4.93) |
| A2p vs IMG090+A2p | +8.24 (7.06 to 10.50) | +7.87 (6.35 to 10.24) |
| A2r vs IMG090+A2r | +5.84 (5.07 to 7.76) | +5.75 (4.90 to 7.97) |
| adopted: A0 vs IMG090 | +3.73 (2.91 to 5.42) | +3.64 (2.93 to 4.93) |
| A0 vs IMG092 | +3.86 (3.04 to 5.60) | +3.69 (2.99 to 5.00) |
| A2p vs IMG092+A2p | +8.30 (7.12 to 10.54) | +7.93 (6.41 to 10.33) |
| A2r vs IMG092+A2r | +5.96 (5.20 to 7.94) | +5.84 (5.04 to 8.02) |
| adopted: A0 vs IMG092 | +3.86 (3.04 to 5.60) | +3.69 (2.99 to 5.00) |

Max absolute difference between the assessment estimates re-predicted for this stage and the stage-2 cached `est_*` values (not a gate): seed 42 1.39e-05, seed 44 1.18e-05. Stage 3 scored with the stage-2 cached assessment estimates, so the reference comparison is unchanged.

## Limits

- **No rescaling.** No pixels-per-micron value is recorded for the Med, WHOI or SYKE instruments, so outside crops enter at their native pixel scale. The IFCB instruments differ in optics and the library's pixel-size measures (for example `qc_log_major_px`) are in native pixels, so a shift in scale between sources is a possible confound for any effect, in either direction.
- Outside rows carry estimated schema inputs (assessment treatment), not measured ones; Med fitting rows keep their recorded values. The head therefore learns from two input regimes.
- Outside rows come from other sites and years (WHOI 2006 to 2013, SYKE 2022) and, for Pyramimonas, from two label sets mapped to one Med class (`Pyramimonas_longicauda`, `Pyramimonas_sp` to `Pyramimonas_spp`); Rhizosolenia maps to the Proboscia/Rhizosolenia class.
- The image heads were refitted with per-row sample weights (class_weight=None). The standard scaler of the head is fitted on Med and outside rows together, unweighted; stage 2 had no outside rows. With no outside rows the form reproduces stage 2 exactly (check above).
- IMG092 uses the same partial set of run 044 noisy views as stage 2, with no noisy views for outside rows.
- The 15-class scope, folds, rule and bootstrap are those of stage 2; no multiplicity correction. Seed 44 is a different fold assignment, not a different fitting seed.
- No reserved crop, WHOI 2014 crop or Utö 2021 crop was read, and no outside crop was scored.

## Desktop verification (2026-12-09)

Checked independently of the executor's Result:
- `oof_a2_42.csv` and `oof_a2_44.csv` hold 36,983 rows each, in the same ROI order as stage 2, with 0 reserved_test ROIs. Every row's fold matches `folds.json`.
- Macro-F1 and target-class F1 recomputed with scikit-learn match the report. At seed 42: A2p 88.10 (Pyramimonas_spp 63.0, against 91.5 for A0), A2r 90.40 (Proboscia/Rhizosolenia 81.0, against 90.7). The image heads move by at most ±0.1 macro-F1.
- `unittest discover`: 26 tests OK. The `arms.py` changes only add an optional outside-row path, so the A0 path is unchanged when no outside rows are passed, and IMG090 and IMG092 reproduce stage 2 exactly (`checks_a2.json`). No run 000–120 file changed.
- Run 110's `direct` block is `measure(tile).image_values` (3 grid inputs) followed by `symmetry(image)` (4 contrast inputs), the schema order, so a column-order mix-up does not explain the A2p result.
- At seed 42, the Med crops newly predicted as Pyramimonas under A2p are mostly Centric_diatoms (503), Cryptophyceae (240) and Scrippsiella_acuminata_like (197).

Reading: the image heads, which see outside crops in the same feature space as Med crops, gain at most +0.5 Pyramimonas F1 and lose up to 0.4 on Rhizosolenia. The outside crops therefore add little class information. Our model's collapse is consistent with the mixed input regime that Addendum C fixed in advance: Med fitting rows carry recorded inputs, while outside rows carry estimates, which is what every assessment row carries. The head can then learn "estimate-like inputs" as a cue for the target class. The native pixel scale may add to this. Neither cause was tested, because doing so would be a post hoc arm.

For planning only (not a rule outcome): in 55-day cross-validation the A0 Pyramimonas F1 already equals IMG090's (91.5 against 91.3 at seed 42). The largest per-class gaps from A0 to IMG090 are Chaetoceros curvisetus (17.6 / 19.0 at seeds 42 / 44), then Proboscia/Rhizosolenia, Leptocylindrus, Scrippsiella and Chaetoceros spp. (4.5 to 5.6 each).
