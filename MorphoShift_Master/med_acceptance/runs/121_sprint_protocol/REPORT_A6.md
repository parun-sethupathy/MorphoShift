# Run 121 stage 7: arm A6 (test-time dihedral views)

**Decisions:** A0+A5+A6 against A0+A5: **not adopted**; IMG090+A6 against IMG090: **not adopted**; IMG092+A6 against IMG092: **adopted**.

A6 averages the 384 Swin-T embedding dimensions over the 8 rotations and flips of each crop (the two size dimensions stay those of the original crop). The averaged features enter the residual of our model and the image heads; the concept estimators, measured inputs and library inputs keep the original crop (Addendum G). Our model's A5 offsets are re-chosen on inner folds with the averaged features.

Scores are macro-F1 over 15 classes on pooled out-of-fold predictions of the 55-day pool (36,983 crops). Seed 42 is the primary assignment; seed 44 is the random day split (Addendum A).

## Rule outcomes (section 5)

| Rule | A0+A5+A6 | IMG090+A6 | IMG092+A6 |
|---|---|---|---|
| 1_seed42_gain_ge_0.30 | **fail** | pass | pass |
| 2_seed44_gain_gt_0 | not run | not run | pass |
| 3_seed42_lower_bound_gt_-0.25 | pass | pass | pass |
| 4_fixes_gt_breaks_seed42 | pass | pass | pass |
| 5_noise03_drop_rise_le_0.50 | pass | **fail** | pass |
| 6_residual_share_le_10pct | pass | n/a (our model only) | n/a (our model only) |

| Head | Seed-42 gain | 95% interval | Fixes | Breaks | Seed-44 gain | Decision |
|---|---|---|---|---|---|---|
| our model | +0.2749 | 0.0048 to 0.6877 | 460 | 339 | not run | **not adopted** (seed 44 not run (futility stop, Addendum G): fails 1_seed42_gain_ge_0.30) |
| IMG090 | +0.6798 | 0.5148 to 0.9488 | 534 | 318 | not run | **not adopted** (seed 44 not run (futility stop, Addendum G): fails 5_noise03_drop_rise_le_0.50) |
| IMG092 | +0.6667 | 0.4567 to 0.9569 | 533 | 321 | +0.7715 (0.5937 to 1.0604) | **adopted** (passes all rules judged) |

Residual decision share of A0+A5+A6 (seed 42): 7.81% (limit 10%); A0+A5: 6.16%.

## Arms

| Configuration | Seed | Macro-F1 | Accuracy | ECE | noise03 drop |
|---|---|---|---|---|---|
| A0+A5 | 42 | 93.1160 | 94.14 | 0.004 | 1.8260 |
| A0+A5+A6 | 42 | 93.3909 | 94.47 | 0.005 | 1.8027 |
| IMG090 | 42 | 96.3093 | 96.87 | 0.013 | 2.3460 |
| IMG090+A6 | 42 | 96.9891 | 97.46 | 0.009 | 5.1841 |
| IMG092 | 42 | 96.4396 | 97.00 | 0.012 | 0.9931 |
| IMG092+A6 | 42 | 97.1062 | 97.57 | 0.009 | 0.5992 |
| IMG092 | 44 | 96.4470 | 97.05 | 0.012 | 1.1909 |
| IMG092+A6 | 44 | 97.2185 | 97.68 | 0.008 | 0.0913 |

## noise03 drop

| Head | Seed | Reference drop | A6 drop | Rise |
|---|---|---|---|---|
| our model | 42 | 1.8260 | 1.8027 | -0.0233 |
| IMG090 | 42 | 2.3460 | 5.1841 | +2.8381 |
| IMG092 | 42 | 0.9931 | 0.5992 | -0.3939 |
| IMG092 | 44 | 1.1909 | 0.0913 | -1.0996 |

Our model's drop is on the 27,385 training crops with a noise03 view, where the residual features stay clean (run 105 harness). The image heads' drop is on the 1,000-crop development panel, re-encoded from noisy pixels. The two are not comparable.

## Fixes and breaks

| Head | Seed | Fixes | Breaks | Net |
|---|---|---|---|---|
| our model | 42 | 460 | 339 | +121 |
| IMG090 | 42 | 534 | 318 | +216 |
| IMG092 | 42 | 533 | 321 | +212 |
| IMG092 | 44 | 510 | 276 | +234 |

## Offsets per fold, our model, seed 42 (A0+A5+A6; A0+A5 in brackets)

| Class | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | -0.5 (-0.9) | -0.5 (-0.1) | -1.0 (-0.7) | -0.3 (-0.8) | -0.6 (-0.1) |
| Centric_diatoms | +1.7 (+1.9) | +0.7 (+1.4) | +0.2 (+0.9) | +1.1 (+1.3) | +1.5 (+1.1) |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -0.4 (-0.8) | -1.2 (-0.7) | -1.2 (-1.0) | -1.0 (-1.0) | -1.0 (-1.3) |
| Chaetoceros_spp | +0.8 (+0.6) | +0.1 (+0.5) | +0.3 (+0.3) | +0.2 (+0.3) | +0.3 (+0.1) |
| Cryptophyceae | -0.9 (-0.2) | +0.6 (+1.1) | -0.7 (-1.4) | +0.0 (+0.0) | +0.9 (+1.0) |
| Haslea_silbo | +1.3 (+0.1) | +0.0 (+0.6) | +1.4 (+1.5) | +0.0 (+0.0) | +1.3 (+0.1) |
| Hemiaulus_hauckii_Hemiaulus_sinensis | -0.4 (-1.0) | -0.8 (-0.6) | -0.8 (-0.9) | -1.8 (-1.5) | -1.1 (-0.9) |
| Leptocylindrus_spp | +0.8 (+0.2) | +0.2 (+0.3) | +0.0 (+0.1) | +0.0 (+0.0) | +0.2 (-0.4) |
| Proboscia_spp._Rhizosolenia_spp | +0.3 (+0.0) | +0.0 (+0.1) | -0.1 (+0.0) | -0.2 (-0.2) | -0.6 (-0.9) |
| Prorocentrum_redfieldii | +0.3 (+1.6) | -1.2 (-0.5) | -2.0 (-1.0) | -1.9 (-1.4) | +1.2 (+0.0) |
| Pyramimonas_spp | -1.7 (-1.1) | +0.0 (+0.0) | -1.0 (+0.0) | -0.2 (-0.1) | +0.0 (+0.0) |
| Scrippsiella_acuminata_like | +0.0 (-0.1) | -1.2 (+0.0) | -0.8 (-0.1) | -1.7 (-1.2) | -0.3 (-0.8) |
| Tenuicylindrus_belgicus | +0.0 (-0.1) | -1.4 (-1.2) | -0.3 (-0.2) | +0.0 (+0.1) | -0.2 (-1.0) |
| Thalassionema_spp | -0.1 (-0.4) | -0.1 (-0.2) | -0.5 (-0.5) | -0.6 (-0.7) | -0.3 (-0.4) |
| Thalassiosira_gravida | +0.2 (+0.0) | -0.2 (+0.0) | -0.7 (-1.0) | -1.2 (-1.0) | -1.2 (-1.5) |

| Fold | Inner macro-F1 before | Inner after | Inner gain | Outer rows changed by the offsets |
|---|---|---|---|---|
| 0 | 91.0616 | 92.6064 | +1.5448 | 296 of 8,280 |
| 1 | 92.5779 | 93.5328 | +0.9549 | 269 of 6,186 |
| 2 | 93.1910 | 94.2825 | +1.0915 | 276 of 8,147 |
| 3 | 92.2173 | 93.5795 | +1.3622 | 275 of 7,132 |
| 4 | 92.7626 | 94.0385 | +1.2759 | 376 of 7,238 |

## Per-class F1, our model, seed 42

| Class | A0+A5 | A0+A5+A6 | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 97.95 | 98.80 | +0.86 |
| Centric_diatoms | 92.43 | 92.51 | +0.08 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 63.94 | 65.03 | +1.09 |
| Chaetoceros_spp | 93.88 | 94.28 | +0.40 |
| Cryptophyceae | 97.07 | 97.33 | +0.26 |
| Haslea_silbo | 99.61 | 99.75 | +0.14 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 96.81 | 97.06 | +0.25 |
| Leptocylindrus_spp | 92.65 | 92.99 | +0.33 |
| Proboscia_spp._Rhizosolenia_spp | 90.34 | 90.53 | +0.18 |
| Prorocentrum_redfieldii | 99.22 | 99.12 | -0.10 |
| Pyramimonas_spp | 89.88 | 89.82 | -0.06 |
| Scrippsiella_acuminata_like | 92.75 | 92.65 | -0.10 |
| Tenuicylindrus_belgicus | 96.61 | 96.67 | +0.05 |
| Thalassionema_spp | 98.19 | 98.47 | +0.28 |
| Thalassiosira_gravida | 95.41 | 95.87 | +0.46 |

## Per-class F1, IMG090, seed 42

| Class | IMG090 | IMG090+A6 | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 99.60 | 99.68 | +0.09 |
| Centric_diatoms | 96.14 | 96.72 | +0.58 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 76.50 | 80.41 | +3.91 |
| Chaetoceros_spp | 96.16 | 96.80 | +0.64 |
| Cryptophyceae | 97.97 | 98.48 | +0.51 |
| Haslea_silbo | 99.92 | 99.92 | +0.00 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 99.48 | 99.66 | +0.18 |
| Leptocylindrus_spp | 97.88 | 98.46 | +0.58 |
| Proboscia_spp._Rhizosolenia_spp | 96.36 | 97.43 | +1.07 |
| Prorocentrum_redfieldii | 99.59 | 99.66 | +0.07 |
| Pyramimonas_spp | 91.31 | 92.43 | +1.13 |
| Scrippsiella_acuminata_like | 97.87 | 98.59 | +0.72 |
| Tenuicylindrus_belgicus | 98.00 | 98.56 | +0.56 |
| Thalassionema_spp | 99.39 | 99.64 | +0.25 |
| Thalassiosira_gravida | 98.49 | 98.40 | -0.09 |

## Per-class F1, IMG092, seed 42

| Class | IMG092 | IMG092+A6 | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 99.61 | 99.67 | +0.06 |
| Centric_diatoms | 96.34 | 97.04 | +0.69 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 77.24 | 80.83 | +3.59 |
| Chaetoceros_spp | 96.31 | 96.99 | +0.68 |
| Cryptophyceae | 98.02 | 98.65 | +0.63 |
| Haslea_silbo | 99.92 | 99.89 | -0.03 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 99.50 | 99.57 | +0.07 |
| Leptocylindrus_spp | 98.15 | 98.59 | +0.44 |
| Proboscia_spp._Rhizosolenia_spp | 96.48 | 97.44 | +0.96 |
| Prorocentrum_redfieldii | 99.62 | 99.76 | +0.14 |
| Pyramimonas_spp | 91.36 | 93.12 | +1.76 |
| Scrippsiella_acuminata_like | 97.95 | 98.55 | +0.60 |
| Tenuicylindrus_belgicus | 98.28 | 98.43 | +0.16 |
| Thalassionema_spp | 99.59 | 99.75 | +0.16 |
| Thalassiosira_gravida | 98.21 | 98.31 | +0.09 |

## Per-class F1, IMG092, seed 44

| Class | IMG092 | IMG092+A6 | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 99.62 | 99.73 | +0.11 |
| Centric_diatoms | 96.48 | 97.38 | +0.89 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 78.08 | 81.16 | +3.08 |
| Chaetoceros_spp | 96.56 | 97.14 | +0.58 |
| Cryptophyceae | 97.78 | 98.81 | +1.03 |
| Haslea_silbo | 99.94 | 99.92 | -0.03 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 99.50 | 99.57 | +0.07 |
| Leptocylindrus_spp | 97.77 | 98.55 | +0.77 |
| Proboscia_spp._Rhizosolenia_spp | 95.84 | 97.31 | +1.48 |
| Prorocentrum_redfieldii | 99.45 | 99.66 | +0.20 |
| Pyramimonas_spp | 91.44 | 93.55 | +2.11 |
| Scrippsiella_acuminata_like | 97.74 | 98.59 | +0.85 |
| Tenuicylindrus_belgicus | 98.28 | 98.65 | +0.37 |
| Thalassionema_spp | 99.66 | 99.75 | +0.09 |
| Thalassiosira_gravida | 98.55 | 98.52 | -0.03 |

Per-class F1 is for interpretation only; adoption follows the rule.

## Gap to the image heads (image head minus our model; positive favours the image head)

Configurations adopted so far: our model A0+A5; IMG090, IMG092+A6.

| Head | Seed | Before A6 (head against A0+A5) | Adopted configurations |
|---|---|---|---|
| IMG090 | 42 | +3.1933 (2.4989 to 4.5050) | +3.1933 (2.4989 to 4.5050) |
| IMG092 | 42 | +3.3236 (2.6376 to 4.6566) | +3.9903 (3.4335 to 5.2569) |
| IMG090 | 44 | +3.0444 (2.4527 to 3.9289) | +3.0444 (2.4527 to 3.9289) |
| IMG092 | 44 | +3.1004 (2.4814 to 4.0170) | +3.8720 (3.2844 to 4.8469) |

## Checks

- Identity view against the cached `x`, 200 pool crops: minimum cosine 0.9999998, passed = True.
- Identity view of the full extraction (36,983 crops): minimum cosine 0.9999990, 0 below 0.9999.
- Panel noise03: 1000 of 1000 crops byte-equal to run 044; minimum cosine to the run 092 features 1.0000000, passed = True.
- Run 044 augmentation, 20 crops: 20 regenerated features byte-equal to the cache (clean features differ by up to 1.516), passed = True.
- Identity view of the whole re-encoding against the cached noisy features: noise03 panel 1,000 crops, minimum cosine 0.9999997, 0 below 0.9999; augmentation 5,000 crops, minimum cosine 0.9999994, 0 below 0.9999.

## Extraction time

30.5 min of encoding in total: pool 24.4 min (36,983 crops), noise03 panel 61 s, augmentation 5.1 min (5,000 crops). 8 views per crop on an RTX 4050.

## Limits

- Run 044 kept no augmented pixels. Their regeneration is confirmed through byte-equal features on 20 crops before re-encoding, and by the identity view of all 5,000 afterwards (Checks).
- Our model's noise03 view keeps the residual features clean, so its drop does not measure the noise sensitivity of x8.
- Inner scores for our model use the Addendum D approximation (fit-side estimates for inner assessment rows).
- Inference with A6 costs 8 Swin-T passes per crop instead of 1.
- noise03 views exist only for training crops (our model) and the development panel (image heads).
- Seed 44 is a different fold assignment, not a different fitting seed. No multiplicity correction. No reserved crop was read.
- A0+A5 with A6: seed 44 not run (futility stop, Addendum G); rule 2 not evaluated.
- IMG090 with A6: seed 44 not run (futility stop, Addendum G); rule 2 not evaluated.

## Desktop verification (2026-12-10)

Checked independently of the executor's Result:
- `oof_a6_42.csv` and `oof_a6_44.csv`: 36,983 rows each, with 0 reserved_test ROIs. Every row's fold matches `folds.json`.
- The `A0_A5` column is identical to stage 6's.
- Recomputed with scikit-learn, seed 42:

  | Head | Macro-F1 | Reference | Gain |
  |---|---|---|---|
  | A0+A5+A6 | 93.3909 | A0+A5 93.1160 | +0.2749 |
  | IMG090+A6 | 96.9891 | IMG090 96.3093 | +0.6798 |
  | IMG092+A6 | 97.1062 | IMG092 96.4396 | +0.6667 |

  At seed 44, IMG092+A6 gains +0.7715. All match the report.
- `unittest discover`: tests OK. No run 000–120 file changed.

Reading: dihedral averaging helps the image heads more than our model. For our model the Swin features feed only the residual, and the gain falls 0.025 short of the +0.30 bar. A6 is adopted for IMG092 under the generic-arm clause of section 5. The best adopted image head is therefore IMG092+A6, at 97.11 (seed 42). The cross-validated gap from it to our model's adopted configuration (A0+A5, 93.12) is 3.99 points at seed 42 and 3.87 at seed 44, against 3.32 before A6. Section 5 requires this widening to be reported, because the image heads get the same generic improvements as our model.
