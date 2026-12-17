# Run 121 stage 6: arm A5 (per-class offsets)

**Decisions:** our model (A0): **adopted**; IMG090: **not adopted**; IMG092: **not adopted**.

A5 adds per-class offsets to each head's log-probabilities. The offsets are chosen by coordinate ascent on pooled inner out-of-fold macro-F1 inside each outer fold (grid -2.0 to +2.0 in steps of 0.1, 3 passes, classes in sorted order, ties to the value nearest 0, then the lower value) and are applied unchanged to the outer assessment fold's clean and noise03 scores (Addendum F). Each head is judged by the section 5 rule against its own reference: A0, IMG090 and IMG092 (stage 2, reused unchanged). Gains are shown to 4 decimals.

Scores are macro-F1 over 15 classes on pooled out-of-fold predictions of the 55-day pool (36,983 crops). Seed 42 is the StratifiedGroupKFold assignment (primary); seed 44 is the random day split (Addendum A).

## Rule outcomes (section 5)

| Rule | our model (A0) | IMG090 | IMG092 |
|---|---|---|---|
| 1_seed42_gain_ge_0.30 | pass | **fail** | **fail** |
| 2_seed44_gain_gt_0 | pass | not run (seed 44 not run) | not run (seed 44 not run) |
| 3_seed42_lower_bound_gt_-0.25 | pass | pass | pass |
| 4_fixes_gt_breaks_seed42 | pass | pass | pass |
| 5_noise03_drop_rise_le_0.50 | pass | pass | pass |
| 6_residual_share_le_10pct | pass | n/a (our model only) | n/a (our model only) |

| Head | Seed-42 gain | 95% interval | Fixes | Breaks | Seed-44 gain | Decision |
|---|---|---|---|---|---|---|
| our model (A0) | +0.5342 | 0.0762 to 1.2324 | 958 | 460 | +0.5940 (-0.0805 to 1.6486) | **adopted** (passes all rules judged) |
| IMG090 | +0.2057 | -0.1446 to 0.7704 | 379 | 205 | not run (futility stop, Addendum F) | **not adopted** (seed 44 not run (futility stop, Addendum F): fails 1_seed42_gain_ge_0.30) |
| IMG092 | +0.2414 | -0.1297 to 0.7293 | 342 | 178 | not run (futility stop, Addendum F) | **not adopted** (seed 44 not run (futility stop, Addendum F): fails 1_seed42_gain_ge_0.30) |

For our model, the residual decision share is 6.16% (limit 10%); it is A0's, because offsets do not change term contributions.

## Arms

| Head | Seed | Version | Macro-F1 | Accuracy | ECE | noise03 drop |
|---|---|---|---|---|---|---|
| our model (A0) | 42 | reference | 92.5818 | 92.79 | 0.005 | 1.85 |
| our model (A0) | 42 | A5 | 93.1160 | 94.14 | 0.004 | 1.83 |
| IMG090 | 42 | reference | 96.3093 | 96.87 | 0.013 | 2.35 |
| IMG090 | 42 | A5 | 96.5150 | 97.34 | 0.011 | 2.62 |
| IMG092 | 42 | reference | 96.4396 | 97.00 | 0.012 | 0.99 |
| IMG092 | 42 | A5 | 96.6810 | 97.44 | 0.011 | 0.76 |
| our model (A0) | 44 | reference | 92.7525 | 92.92 | 0.007 | 1.67 |
| our model (A0) | 44 | A5 | 93.3465 | 94.27 | 0.006 | 1.81 |

The noise03 drop is clean minus noise03 macro-F1 on the 27,385 training crops that have a noise03 view (image heads: the 1,000-crop development panel; not comparable). ECE of A5 uses the softmax of the offset-adjusted log-probabilities.

## noise03 drop

| Head | Seed | Reference drop | A5 drop | Rise |
|---|---|---|---|---|
| our model (A0) | 42 | 1.85 | 1.83 | -0.03 |
| IMG090 | 42 | 2.35 | 2.62 | +0.28 |
| IMG092 | 42 | 0.99 | 0.76 | -0.23 |
| our model (A0) | 44 | 1.67 | 1.81 | +0.14 |

## Fixes and breaks (A5 against reference)

| Head | Seed | Fixes | Breaks | Net |
|---|---|---|---|---|
| our model (A0) | 42 | 958 | 460 | +498 |
| IMG090 | 42 | 379 | 205 | +174 |
| IMG092 | 42 | 342 | 178 | +164 |
| our model (A0) | 44 | 955 | 456 | +499 |

## Offsets and inner gains, our model (A0), seed 42

| Class | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | -0.9 | -0.1 | -0.7 | -0.8 | -0.1 |
| Centric_diatoms | +1.9 | +1.4 | +0.9 | +1.3 | +1.1 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -0.8 | -0.7 | -1.0 | -1.0 | -1.3 |
| Chaetoceros_spp | +0.6 | +0.5 | +0.3 | +0.3 | +0.1 |
| Cryptophyceae | -0.2 | +1.1 | -1.4 | +0.0 | +1.0 |
| Haslea_silbo | +0.1 | +0.6 | +1.5 | +0.0 | +0.1 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | -1.0 | -0.6 | -0.9 | -1.5 | -0.9 |
| Leptocylindrus_spp | +0.2 | +0.3 | +0.1 | +0.0 | -0.4 |
| Proboscia_spp._Rhizosolenia_spp | +0.0 | +0.1 | +0.0 | -0.2 | -0.9 |
| Prorocentrum_redfieldii | +1.6 | -0.5 | -1.0 | -1.4 | +0.0 |
| Pyramimonas_spp | -1.1 | +0.0 | +0.0 | -0.1 | +0.0 |
| Scrippsiella_acuminata_like | -0.1 | +0.0 | -0.1 | -1.2 | -0.8 |
| Tenuicylindrus_belgicus | -0.1 | -1.2 | -0.2 | +0.1 | -1.0 |
| Thalassionema_spp | -0.4 | -0.2 | -0.5 | -0.7 | -0.4 |
| Thalassiosira_gravida | +0.0 | +0.0 | -1.0 | -1.0 | -1.5 |

| Fold | Inner macro-F1 before | Inner after | Inner gain | Outer rows changed |
|---|---|---|---|---|
| 0 | 90.6324 | 92.0896 | +1.4572 | 347 of 8,280 |
| 1 | 92.2741 | 93.2084 | +0.9343 | 278 of 6,186 |
| 2 | 93.1043 | 94.1204 | +1.0161 | 243 of 8,147 |
| 3 | 91.9824 | 93.2083 | +1.2259 | 259 of 7,132 |
| 4 | 92.5896 | 93.8588 | +1.2692 | 359 of 7,238 |

## Offsets and inner gains, IMG090, seed 42

| Class | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | +0.0 | +0.6 | +1.9 | -0.4 | +0.7 |
| Centric_diatoms | +1.2 | -1.0 | +0.2 | -0.7 | -1.2 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -1.3 | -1.4 | -0.3 | -0.8 | -0.9 |
| Chaetoceros_spp | +2.0 | +1.0 | +1.9 | +1.3 | +1.7 |
| Cryptophyceae | -1.1 | -0.6 | +0.3 | -0.7 | -0.4 |
| Haslea_silbo | +0.0 | -0.3 | +0.5 | +0.5 | +1.6 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | +0.2 | +0.3 | -0.4 | -0.4 | -0.4 |
| Leptocylindrus_spp | +0.1 | +0.8 | -0.4 | +0.6 | -0.1 |
| Proboscia_spp._Rhizosolenia_spp | -0.1 | +1.3 | +0.0 | +0.0 | -0.2 |
| Prorocentrum_redfieldii | +0.2 | +0.0 | +0.0 | +0.3 | +1.0 |
| Pyramimonas_spp | -0.1 | +0.0 | +0.0 | -0.3 | -0.2 |
| Scrippsiella_acuminata_like | +0.6 | -0.6 | +0.8 | +0.0 | -0.4 |
| Tenuicylindrus_belgicus | -1.4 | -0.4 | +0.0 | -1.3 | +0.3 |
| Thalassionema_spp | -0.6 | +0.8 | -0.3 | +0.1 | +0.0 |
| Thalassiosira_gravida | +1.3 | -0.4 | +0.1 | -0.7 | +0.0 |

| Fold | Inner macro-F1 before | Inner after | Inner gain | Outer rows changed |
|---|---|---|---|---|
| 0 | 95.0861 | 96.0184 | +0.9322 | 164 of 8,280 |
| 1 | 96.2332 | 96.6152 | +0.3819 | 150 of 6,186 |
| 2 | 96.4243 | 96.9590 | +0.5346 | 90 of 8,147 |
| 3 | 95.5975 | 96.0593 | +0.4619 | 96 of 7,132 |
| 4 | 95.8590 | 96.5657 | +0.7067 | 97 of 7,238 |

## Offsets and inner gains, IMG092, seed 42

| Class | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | -1.1 | +0.8 | +0.6 | +1.0 | +1.6 |
| Centric_diatoms | +0.9 | -0.4 | +0.6 | +0.0 | -1.0 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -1.2 | -1.8 | -1.3 | -1.6 | -1.6 |
| Chaetoceros_spp | +0.9 | +0.7 | +1.3 | +0.3 | +1.8 |
| Cryptophyceae | -0.1 | +0.4 | -0.6 | +0.2 | +0.4 |
| Haslea_silbo | +0.0 | +0.0 | -1.0 | -0.7 | +0.7 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | +0.3 | +0.3 | -0.7 | -0.8 | -1.0 |
| Leptocylindrus_spp | +0.2 | +0.3 | +0.4 | +0.3 | +0.0 |
| Proboscia_spp._Rhizosolenia_spp | +0.0 | +0.5 | +0.0 | -0.3 | +0.0 |
| Prorocentrum_redfieldii | +0.0 | -0.5 | +0.0 | -0.4 | +0.4 |
| Pyramimonas_spp | +0.0 | +0.0 | -0.5 | +0.0 | +0.0 |
| Scrippsiella_acuminata_like | +0.3 | -0.4 | -0.8 | -1.1 | +0.4 |
| Tenuicylindrus_belgicus | -0.6 | -0.8 | +0.0 | -0.1 | -0.5 |
| Thalassionema_spp | -0.3 | +0.0 | -0.1 | +0.0 | +0.6 |
| Thalassiosira_gravida | +0.1 | -0.1 | -0.1 | -1.0 | -0.6 |

| Fold | Inner macro-F1 before | Inner after | Inner gain | Outer rows changed |
|---|---|---|---|---|
| 0 | 95.2390 | 95.9292 | +0.6902 | 98 of 8,280 |
| 1 | 96.4560 | 96.8456 | +0.3896 | 120 of 6,186 |
| 2 | 96.4226 | 96.9667 | +0.5441 | 111 of 8,147 |
| 3 | 95.6560 | 96.0192 | +0.3632 | 79 of 7,132 |
| 4 | 95.9419 | 96.5250 | +0.5831 | 123 of 7,238 |

## Offsets and inner gains, our model (A0), seed 44

| Class | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | -0.4 | -0.3 | -0.5 | -0.6 | -0.9 |
| Centric_diatoms | -0.2 | +0.8 | +1.6 | +1.2 | +1.8 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -1.0 | -0.5 | -0.7 | -0.9 | -1.2 |
| Chaetoceros_spp | +0.4 | +0.5 | +0.5 | +0.6 | +0.1 |
| Cryptophyceae | -1.0 | +1.3 | -0.8 | -1.7 | +0.6 |
| Haslea_silbo | +0.9 | +0.3 | +0.0 | +0.7 | +1.2 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | -1.3 | -1.2 | -1.2 | -0.9 | -1.4 |
| Leptocylindrus_spp | +0.4 | -0.2 | -0.1 | +0.1 | +0.2 |
| Proboscia_spp._Rhizosolenia_spp | +0.0 | -0.5 | -0.4 | +0.0 | -0.5 |
| Prorocentrum_redfieldii | -0.4 | +0.5 | -1.8 | -0.7 | -0.2 |
| Pyramimonas_spp | +0.3 | +0.0 | -0.5 | -1.5 | +0.0 |
| Scrippsiella_acuminata_like | -1.5 | -1.0 | -0.8 | -1.0 | +0.0 |
| Tenuicylindrus_belgicus | -0.7 | -2.0 | -0.1 | -0.2 | +0.8 |
| Thalassionema_spp | -0.4 | -0.1 | -0.3 | -0.4 | -1.0 |
| Thalassiosira_gravida | -1.2 | -0.9 | -0.9 | -0.4 | -0.5 |

| Fold | Inner macro-F1 before | Inner after | Inner gain | Outer rows changed |
|---|---|---|---|---|
| 0 | 91.9895 | 93.2221 | +1.2326 | 225 of 7,121 |
| 1 | 92.0262 | 92.9731 | +0.9469 | 316 of 8,065 |
| 2 | 91.8563 | 93.2289 | +1.3726 | 233 of 6,710 |
| 3 | 91.9872 | 93.3676 | +1.3804 | 468 of 8,096 |
| 4 | 91.6682 | 92.9145 | +1.2463 | 243 of 6,991 |

## Per-class F1, our model (A0), seed 42

| Class | Reference | A5 | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 97.94 | 97.95 | +0.01 |
| Centric_diatoms | 92.46 | 92.43 | -0.03 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 58.86 | 63.94 | +5.09 |
| Chaetoceros_spp | 91.01 | 93.88 | +2.87 |
| Cryptophyceae | 97.08 | 97.07 | -0.01 |
| Haslea_silbo | 99.52 | 99.61 | +0.08 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 96.14 | 96.81 | +0.67 |
| Leptocylindrus_spp | 92.44 | 92.65 | +0.21 |
| Proboscia_spp._Rhizosolenia_spp | 90.71 | 90.34 | -0.37 |
| Prorocentrum_redfieldii | 99.25 | 99.22 | -0.04 |
| Pyramimonas_spp | 91.47 | 89.88 | -1.59 |
| Scrippsiella_acuminata_like | 92.53 | 92.75 | +0.23 |
| Tenuicylindrus_belgicus | 96.47 | 96.61 | +0.14 |
| Thalassionema_spp | 98.22 | 98.19 | -0.03 |
| Thalassiosira_gravida | 94.62 | 95.41 | +0.79 |

## Per-class F1, IMG090, seed 42

| Class | Reference | A5 | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 99.60 | 99.62 | +0.02 |
| Centric_diatoms | 96.14 | 95.58 | -0.55 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 76.50 | 81.56 | +5.06 |
| Chaetoceros_spp | 96.16 | 97.40 | +1.24 |
| Cryptophyceae | 97.97 | 97.80 | -0.17 |
| Haslea_silbo | 99.92 | 99.83 | -0.08 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 99.48 | 99.43 | -0.05 |
| Leptocylindrus_spp | 97.88 | 98.07 | +0.19 |
| Proboscia_spp._Rhizosolenia_spp | 96.36 | 96.06 | -0.31 |
| Prorocentrum_redfieldii | 99.59 | 99.56 | -0.03 |
| Pyramimonas_spp | 91.31 | 89.83 | -1.48 |
| Scrippsiella_acuminata_like | 97.87 | 97.75 | -0.12 |
| Tenuicylindrus_belgicus | 98.00 | 97.51 | -0.48 |
| Thalassionema_spp | 99.39 | 99.48 | +0.09 |
| Thalassiosira_gravida | 98.49 | 98.25 | -0.24 |

## Per-class F1, IMG092, seed 42

| Class | Reference | A5 | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 99.61 | 99.62 | +0.01 |
| Centric_diatoms | 96.34 | 96.26 | -0.08 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 77.24 | 80.04 | +2.79 |
| Chaetoceros_spp | 96.31 | 97.28 | +0.97 |
| Cryptophyceae | 98.02 | 98.02 | -0.00 |
| Haslea_silbo | 99.92 | 99.89 | -0.03 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 99.50 | 99.57 | +0.07 |
| Leptocylindrus_spp | 98.15 | 98.14 | -0.01 |
| Proboscia_spp._Rhizosolenia_spp | 96.48 | 96.33 | -0.15 |
| Prorocentrum_redfieldii | 99.62 | 99.52 | -0.10 |
| Pyramimonas_spp | 91.36 | 90.96 | -0.40 |
| Scrippsiella_acuminata_like | 97.95 | 98.22 | +0.27 |
| Tenuicylindrus_belgicus | 98.28 | 98.21 | -0.07 |
| Thalassionema_spp | 99.59 | 99.64 | +0.04 |
| Thalassiosira_gravida | 98.21 | 98.52 | +0.30 |

## Per-class F1, our model (A0), seed 44

| Class | Reference | A5 | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 98.17 | 98.24 | +0.07 |
| Centric_diatoms | 93.07 | 93.84 | +0.77 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 58.55 | 63.48 | +4.94 |
| Chaetoceros_spp | 91.03 | 93.81 | +2.78 |
| Cryptophyceae | 96.95 | 96.40 | -0.54 |
| Haslea_silbo | 99.63 | 99.66 | +0.03 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 96.68 | 97.40 | +0.72 |
| Leptocylindrus_spp | 92.58 | 92.79 | +0.22 |
| Proboscia_spp._Rhizosolenia_spp | 90.42 | 89.50 | -0.92 |
| Prorocentrum_redfieldii | 99.15 | 99.15 | -0.00 |
| Pyramimonas_spp | 91.38 | 90.45 | -0.93 |
| Scrippsiella_acuminata_like | 93.37 | 94.60 | +1.23 |
| Tenuicylindrus_belgicus | 97.50 | 97.18 | -0.32 |
| Thalassionema_spp | 98.72 | 98.74 | +0.02 |
| Thalassiosira_gravida | 94.09 | 94.95 | +0.86 |

Per-class F1 is for interpretation only; adoption follows the rule.

## Gap to the image heads (image head minus our model; positive favours the image head)

| Head | Seed | Before (head vs A0) | After: head's best adopted configuration vs A5 model | Both with A5 (for information) |
|---|---|---|---|---|
| IMG090 | 42 | +3.7276 (2.9055 to 5.4236) | +3.1933 (2.4989 to 4.5050) | +3.3990 (2.7919 to 4.8060) |
| IMG092 | 42 | +3.8578 (3.0352 to 5.6005) | +3.3236 (2.6376 to 4.6566) | +3.5650 (2.9326 to 5.0110) |
| IMG090 | 44 | +3.6384 (2.9337 to 4.9322) | +3.0444 (2.4527 to 3.9289) | not run |
| IMG092 | 44 | +3.6944 (2.9883 to 5.0045) | +3.1004 (2.4814 to 4.0170) | not run |

The image heads' best adopted configuration (section 5): IMG090 reference, IMG092 reference.

## Reproduction check (Addendum F)

Every refit fold (20 checks) was compared with the stage-2 cache: clean-prediction differences in total 0; all passed = True (`work/checks_a5.json`).

## Limits

- Inner scores for our model use the Addendum D approximation (fit-side estimates for inner assessment rows, recorded values for inner fitting rows).
- Probabilities are floored at 1e-12 before the logarithm; the zero-offset arg-max equals the model's prediction up to float32 ties.
- noise03 views exist only for training crops (74% of the pool); image-head noise03 uses the 1,000-crop development panel.
- Seed 44 is a different fold assignment, not a different fitting seed. No multiplicity correction. No reserved crop was read.
- IMG090: seed 44 not run (futility stop, Addendum F); rule 2 not evaluated.
- IMG092: seed 44 not run (futility stop, Addendum F); rule 2 not evaluated.

## Desktop verification (2026-12-10)

Checked independently of the executor's Result:
- `oof_a5_42.csv` and `oof_a5_44.csv`: 36,983 rows each, in the stage-2 ROI order, with 0 reserved_test ROIs. Every row's fold matches `folds.json` for its seed.
- **Leakage:** offsets are chosen in `run_a5.py` from `inner_logp(..., a, ...)` over the three inner splits of the outer fitting rows only. The assessment rows `b` enter only after the offsets are fixed. `coordinate_ascent` follows Addendum F (grid −2.0 to +2.0 in steps of 0.1, 3 passes, sorted class order, ties to the value nearest 0 and then the lower value).
- **Recomputed with scikit-learn:**
  - Our model: A0+A5 gains +0.5342 at seed 42 (958 fixes against 460 breaks) and +0.5940 at seed 44 (955 against 456). The noise03 drop is 1.855 against 1.826 at seed 42, and 1.673 against 1.809 at seed 44.
  - Image heads: IMG090+A5 +0.2057 and IMG092+A5 +0.2414 at seed 42, so both fail rule 1.
  - The gap from IMG090 to our model narrows from 3.73 to 3.19 at seed 42.
- `unittest discover`: tests OK. No run 000–120 file changed.

Caveats for interpretation (the rule outcome stands):
- The seed-44 95% interval includes 0 (−0.08 to +1.65). Rule 2 needs only a positive gain.
- The effect is uneven across seed-44 folds, from −1.17 to +2.65.
- The gain is concentrated in two classes: *C. curvisetus* +5.1 and Chaetoceros spp. +2.9 at seed 42. Pyramimonas falls 1.6.
- Offsets move decision thresholds only. Term contributions and curves are untouched, so the glass-box explanations are unchanged apart from a per-class constant.

From here on, section 5 judges later arms for our model against A0+A5, and the image heads against IMG090 and IMG092 (A5 not adopted for them).
