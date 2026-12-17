# Run 127 E2: random-forest baselines

**Our model beats a random forest on the dataset's features** (v3.2 - R1: both seeds' lower bounds are above 0).

Pooled out-of-fold scores on the Med pool (36,983 crops, 55 day groups, 15 classes). Forests: 500 trees, `max_features="sqrt"`, no class weights, no tuning, `random_state` = seed. Missing values take the training-fold median.

## Scores

| Model | What it is | Seed | Macro-F1 | Accuracy | Balanced accuracy |
|---|---|---|---|---|---|
| R1 | random forest on FeaturesV2, day-grouped folds | 42 | 92.3603 | 93.9783 | 91.4302 |
| R1 | random forest on FeaturesV2, day-grouped folds | 44 | 92.1276 | 93.7620 | 91.1471 |
| R2 | random forest on FeaturesV4, day-grouped folds | 42 | 86.4231 | 88.2757 | 85.8948 |
| R2 | random forest on FeaturesV4, day-grouped folds | 44 | 86.1226 | 87.9485 | 85.6108 |
| R3 | random forest on the A0 input matrix, day-grouped folds | 42 | 91.8661 | 93.7701 | 91.0836 |
| R3 | random forest on the A0 input matrix, day-grouped folds | 44 | 91.8597 | 93.7728 | 91.0303 |
| R4 | R1 under a **random stratified 5-fold split** (days ignored) | 42 | 93.6151 | 95.0545 | 92.6610 |
| v3 | v3 (run 121 A8, cached) | 42 | 93.7956 | 94.8219 | 93.8774 |
| v3 | v3 (run 121 A8, cached) | 44 | 93.8558 | 94.7787 | 94.0506 |
| v3.2 | v3.2 (run 121 A10, cached) | 42 | 94.4660 | 95.3600 | 94.4892 |
| v3.2 | v3.2 (run 121 A10, cached) | 44 | 94.1164 | 95.0139 | 94.3499 |

## Comparisons

Macro-F1 difference in points, paired by crop; 95% day-block bootstrap interval (2,000 draws, seed 42).

| Comparison | Fold seed | Difference | 95% interval | Fixes | Breaks |
|---|---|---|---|---|---|
| v3 - R1 | 42 | +1.4354 | +0.5203 to +2.3909 | 1,339 | 1,027 |
| v3 - R1 | 44 | +1.7282 | +0.8967 to +2.8894 | 1,436 | 1,060 |
| v3.2 - R1 | 42 | +2.1057 | +0.9200 to +3.3482 | 1,468 | 957 |
| v3.2 - R1 | 44 | +1.9888 | +0.9584 to +3.4626 | 1,529 | 1,066 |
| v3 - R3 | 42 | +1.9295 | +1.0972 to +2.9692 | 1,162 | 773 |
| v3 - R3 | 44 | +1.9961 | +1.2458 to +3.0289 | 1,153 | 781 |
| R4 - R1 | 42 | +1.2548 | +0.8322 to +1.9612 | 515 | 117 |

**R4 - R1 is only the inflation from a random split.** The R4 score is not comparable like for like with any day-grouped score in this table.

## Per-class F1

| Class | R1 seed 42 | R1 seed 44 | R2 seed 42 | R2 seed 44 | R3 seed 42 | R3 seed 44 | R4 seed 42 | v3 seed 42 | v3 seed 44 | v3.2 seed 42 | v3.2 seed 44 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | 95.19 | 94.95 | 87.96 | 87.45 | 96.74 | 97.14 | 95.98 | 98.75 | 98.81 | 98.77 | 98.81 |
| Centric_diatoms | 95.54 | 95.52 | 87.73 | 88.36 | 93.68 | 94.06 | 96.75 | 93.32 | 93.80 | 94.76 | 94.46 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 46.07 | 46.39 | 42.88 | 42.46 | 51.89 | 52.35 | 50.40 | 66.10 | 65.12 | 63.84 | 62.03 |
| Chaetoceros_spp | 93.22 | 93.13 | 90.29 | 90.05 | 94.29 | 94.29 | 94.15 | 94.56 | 94.37 | 94.61 | 94.29 |
| Cryptophyceae | 98.75 | 98.69 | 96.48 | 96.27 | 97.82 | 97.27 | 99.24 | 97.62 | 97.61 | 97.36 | 96.85 |
| Haslea_silbo | 99.44 | 99.35 | 97.30 | 97.18 | 99.18 | 99.18 | 99.58 | 99.69 | 99.63 | 99.75 | 99.83 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 96.62 | 96.39 | 87.56 | 87.05 | 97.06 | 97.24 | 97.31 | 97.27 | 97.32 | 97.66 | 97.70 |
| Leptocylindrus_spp | 92.63 | 92.07 | 82.60 | 81.37 | 89.97 | 89.44 | 94.95 | 93.37 | 93.21 | 95.78 | 95.14 |
| Proboscia_spp._Rhizosolenia_spp | 89.77 | 88.65 | 74.76 | 72.24 | 84.90 | 84.14 | 92.53 | 91.59 | 90.87 | 94.67 | 93.56 |
| Prorocentrum_redfieldii | 98.77 | 98.67 | 97.94 | 97.87 | 98.91 | 98.50 | 98.98 | 99.25 | 99.28 | 99.66 | 99.49 |
| Pyramimonas_spp | 93.63 | 92.78 | 89.36 | 89.29 | 92.29 | 92.04 | 94.43 | 90.71 | 91.70 | 91.98 | 90.63 |
| Scrippsiella_acuminata_like | 96.29 | 96.23 | 85.41 | 86.11 | 93.10 | 93.32 | 97.63 | 93.74 | 94.84 | 96.40 | 97.32 |
| Tenuicylindrus_belgicus | 96.90 | 97.06 | 95.77 | 95.67 | 96.00 | 96.84 | 98.15 | 96.37 | 97.45 | 98.65 | 99.12 |
| Thalassionema_spp | 98.52 | 98.48 | 92.79 | 93.21 | 97.66 | 98.29 | 98.75 | 98.51 | 98.94 | 98.85 | 99.00 |
| Thalassiosira_gravida | 94.07 | 93.55 | 87.53 | 87.26 | 94.52 | 93.79 | 95.39 | 96.08 | 94.88 | 94.26 | 93.52 |

## Inputs

- R1: 236 columns; missing assessment values by seed: 42: 0, 44: 0.
- R2: 27 columns; missing assessment values by seed: 42: 0, 44: 0.
- R3: 50 columns; missing assessment values by seed: 42: 0, 44: 0.
- R4: 236 columns; missing assessment values by seed: 42: 0.
- Dropped from FeaturesV2 and FeaturesV4: `ROIname`, `IFCB_category`, `Class_vector`, `roi_number` (crop identifiers, and the label as a string and as a number).
- Crops are matched to feature rows by `ROIname` (runs 020 and 097). Every pool crop has exactly one row.
- R3 reads the whole matrix the A0 EBM head reads (`arms.fold_matrices("A0", ...)`, cached estimates): 50 columns, of which 46 are measurements or concept estimates and 4 are residual components of the image features. As in A0, the fitting rows carry recorded concept values and the assessed rows carry estimates. The amendment calls these inputs "the library measurements the EBM head sees"; the residual components are included because the head sees them. It is A0, so it has no 8-view averaging (A6), unlike v3.
- v3 - R3 is therefore not a pure head swap: v3 also differs in its EBM settings (A4), view averaging (A6) and offsets (A5).

## Limits

- v3 and v3.2 were selected by cross-validation on these folds; the forests were not tuned.
- Seed 44 changes the fold assignment and the forest's random state.
- No multiplicity correction. No reserved row was kept.

## Desktop verification (11 December 2026)

The desktop recomputed R1, R3 and R4 macro-F1 with sklearn from `work/e2_<name>_<seed>.npz`, using labels from run 121 `oof_a10_<seed>.csv`. All match the report:
- seed 42: 92.36, 91.87 and 93.62;
- seed 44: R1 92.13 and R3 91.86.

**Checks on the inputs:**
- The seed 44 fold column matches run 121's folds on all 36,983 crops.
- No identifier or label column is among R1's 236 features. The six names that contain "id" or "class" are bounding-box widths and solidity.

**For the write-up.** R3 includes the 4 residual image components. It is therefore an opaque head on v3's own inputs, not a measurements-only forest.
