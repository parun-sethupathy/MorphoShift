# Run 127 E4: forward-in-time split (pool reused)

**Pool reused.** Every design choice of v3 and v3.2 was made by cross-validation over these 55 days, so this is **not a held-out test**. It measures how the models extrapolate forward in time.

Models were refitted on the 32 earliest day groups and scored on the 23 latest (18,133 crops, 15 classes).

## Scores on the test block

| Model | Macro-F1 | Accuracy |
|---|---|---|
| v3 | 89.61 | 92.92 |
| v3.2 | 91.58 | 95.11 |
| IMG092 | 93.20 | 95.49 |
| IMG092+A6 | 94.24 | 96.06 |
| IMG092 + A10 layer | 95.30 | 97.29 |
| IMG092+A6 + A10 layer | 95.92 | 97.53 |
| R1 | 87.60 | 90.32 |

The two rows with the A10 layer on the image head are measurements only. For `IMG092+A6 + A10 layer` the layer was fitted on inner probabilities without the 8-view averaging (the mismatch declared under E1).

## Comparisons (macro-F1 points)

Paired day-block bootstrap over the 23 test days, 2,000 resamples, seed 42.

| Comparison | Difference | 95% interval | Fixes | Breaks |
|---|---|---|---|---|
| v3.2 - v3 | +1.97 | 0.31 to 3.38 | 557 | 160 |
| v3.2 - IMG092+A6 | -2.66 | -4.39 to -1.80 | 466 | 638 |
| v3.2 - R1 | +3.98 | 1.12 to 7.29 | 1,294 | 425 |

## Per-class F1 on the test block

| Class | Test crops | v3 | v3.2 | IMG092 | IMG092+A6 | IMG092 + A10 layer | IMG092+A6 + A10 layer | R1 |
|---|---|---|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | 3,125 | 98.38 | 98.25 | 99.76 | 99.81 | 99.52 | 99.71 | 92.92 |
| Centric_diatoms | 459 | 89.72 | 91.77 | 94.73 | 94.93 | 97.09 | 97.72 | 92.91 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 396 | 54.11 | 56.64 | 69.37 | 73.23 | 71.62 | 78.44 | 36.68 |
| Chaetoceros_spp | 3,859 | 93.06 | 94.63 | 94.79 | 95.43 | 97.06 | 97.56 | 90.08 |
| Cryptophyceae | 595 | 93.33 | 95.43 | 97.38 | 97.62 | 98.76 | 98.59 | 96.75 |
| Haslea_silbo | 180 | 98.90 | 99.45 | 99.45 | 99.72 | 99.72 | 100.00 | 98.90 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 1,450 | 97.80 | 98.24 | 99.28 | 99.01 | 99.41 | 99.41 | 96.83 |
| Leptocylindrus_spp | 1,468 | 83.15 | 89.64 | 91.46 | 91.73 | 93.87 | 93.38 | 82.23 |
| Proboscia_spp._Rhizosolenia_spp | 1,476 | 81.69 | 91.14 | 90.19 | 91.94 | 94.48 | 94.25 | 77.12 |
| Prorocentrum_redfieldii | 945 | 99.20 | 99.58 | 99.79 | 99.95 | 99.58 | 99.47 | 99.31 |
| Pyramimonas_spp | 153 | 68.20 | 67.39 | 72.27 | 79.42 | 83.03 | 84.17 | 71.38 |
| Scrippsiella_acuminata_like | 641 | 98.45 | 98.99 | 99.38 | 99.61 | 99.22 | 99.38 | 97.59 |
| Tenuicylindrus_belgicus | 1,105 | 94.83 | 98.02 | 91.89 | 93.17 | 98.18 | 98.73 | 94.92 |
| Thalassionema_spp | 1,917 | 98.66 | 99.01 | 99.43 | 99.61 | 99.53 | 99.56 | 92.89 |
| Thalassiosira_gravida | 364 | 94.65 | 95.53 | 98.78 | 98.37 | 98.48 | 98.49 | 93.46 |

## Daily class-mix error on the test days (E1 metrics)

L1 distance between the estimated and true class proportions of each day. Pearson r is across the test days, per class.

| Estimator | Mean L1 | Median L1 | Median per-class r | Classes with r |
|---|---|---|---|---|
| v3: counts | 0.2036 | 0.0697 | 0.999 | 15 |
| v3.2: counts | 0.1408 | 0.0639 | 0.999 | 15 |
| IMG092: counts | 0.2806 | 0.0850 | 0.999 | 15 |
| IMG092+A6: counts | 0.2258 | 0.0645 | 0.998 | 15 |
| IMG092 + A10 layer: counts | 0.1955 | 0.0501 | 0.999 | 15 |
| IMG092+A6 + A10 layer: counts | 0.1137 | 0.0324 | 1.000 | 15 |
| R1: counts | 0.2817 | 0.1002 | 0.994 | 15 |
| v3.2: EM prior | 0.9225 | 0.5736 | 0.624 | 15 |
| IMG092 + A10 layer: EM prior | 0.5160 | 0.1048 | 0.829 | 15 |
| IMG092+A6 + A10 layer: EM prior | 0.5027 | 0.1043 | 0.827 | 15 |
| Training-block mix (null) | 1.4393 | 1.6119 | undefined | 0 |

Per-class mean absolute error of the daily proportion:

| Class | v3: counts | v3.2: counts | v3.2: EM prior | IMG092+A6: counts | R1: counts |
|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | 0.0049 | 0.0049 | 0.0867 | 0.0003 | 0.0122 |
| Centric_diatoms | 0.0016 | 0.0013 | 0.0553 | 0.0008 | 0.0013 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 0.0093 | 0.0073 | 0.0255 | 0.0046 | 0.0110 |
| Chaetoceros_spp | 0.0124 | 0.0076 | 0.1573 | 0.0075 | 0.0287 |
| Cryptophyceae | 0.0022 | 0.0020 | 0.0350 | 0.0007 | 0.0013 |
| Haslea_silbo | 0.0001 | 0.0000 | 0.0416 | 0.0000 | 0.0002 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 0.0042 | 0.0024 | 0.0621 | 0.0054 | 0.0072 |
| Leptocylindrus_spp | 0.0728 | 0.0529 | 0.0467 | 0.0612 | 0.0942 |
| Proboscia_spp._Rhizosolenia_spp | 0.0808 | 0.0550 | 0.2106 | 0.1015 | 0.0998 |
| Prorocentrum_redfieldii | 0.0004 | 0.0002 | 0.0183 | 0.0000 | 0.0002 |
| Pyramimonas_spp | 0.0026 | 0.0028 | 0.0269 | 0.0018 | 0.0026 |
| Scrippsiella_acuminata_like | 0.0004 | 0.0003 | 0.0172 | 0.0002 | 0.0007 |
| Tenuicylindrus_belgicus | 0.0083 | 0.0017 | 0.0180 | 0.0392 | 0.0060 |
| Thalassionema_spp | 0.0029 | 0.0020 | 0.0864 | 0.0009 | 0.0149 |
| Thalassiosira_gravida | 0.0006 | 0.0004 | 0.0350 | 0.0018 | 0.0012 |

## Split

- Day groups ordered by date, ties by station name. First test date: **20240206**; last training date: 20240205.
- Days: 32 training, 23 test. Crops: 18,850 training, 18,133 test.
- The amendment's cut is after 33 days. Its same-date rule moved 1 day(s) to the test block: LTER-MC|20240206.
- Stations, training: Ammontatura 2, Capri canyon 1, LTER-MC 21, Napoli Porto 1, Sarno river 4, Torre del Greco 3.
- Stations, test: Capri canyon 2, LTER-MC 16, Napoli Porto 2, Sarno river 1, Torre del Greco 2.
- Scored classes: 15 (at least 10 test crops). Excluded: none.

| Class | Training crops | Test crops |
|---|---|---|
| Asterionellopsis_cf._glacialis | 952 | 3,125 |
| Centric_diatoms | 1,993 | 459 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 750 | 396 |
| Chaetoceros_spp | 6,008 | 3,859 |
| Cryptophyceae | 1,046 | 595 |
| Haslea_silbo | 1,597 | 180 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 738 | 1,450 |
| Leptocylindrus_spp | 1,453 | 1,468 |
| Proboscia_spp._Rhizosolenia_spp | 224 | 1,476 |
| Prorocentrum_redfieldii | 520 | 945 |
| Pyramimonas_spp | 938 | 153 |
| Scrippsiella_acuminata_like | 593 | 641 |
| Tenuicylindrus_belgicus | 480 | 1,105 |
| Thalassionema_spp | 298 | 1,917 |
| Thalassiosira_gravida | 1,260 | 364 |

## What was refitted

- **Dropped components: none.** v3 (A0+A4+A6+A5 through the A8 path), v3.2, IMG092, IMG092+A6, the A10 layer on the image head, and R1 were all refitted.
- v3: 60 terms (10 pairs), 0 non-monotone declared curves, residual decision share on the test block 7.08%; inner macro-F1 91.73 before and 92.94 after the offsets.
- v3.2 layer: T 0.988, alpha 400.0.
- Image-head layer: T 1.421, alpha 25.0; 2,101 noisy training views.
- R1: 236 FeaturesV2 columns (ROIname, IFCB_category, Class_vector, roi_number dropped), 500 trees, `random_state` 42 (one seed; E4 has no fold seeds).

## Leakage audit

Was the component fitted or chosen on any test-block day?

| Component | On test-block days | Verdict | Note |
|---|---|---|---|
| Image feature backbone (`arms.head_x`, estimator input `x`): Swin-T | no | clean | torchvision ImageNet-1K weights, frozen; external data. The two size inputs are log1p of the crop's own width and height. |
| A6 views (`x8.npz`, `x8_aug.npz`): mean over 8 dihedral views | no | clean | The same frozen backbone, one crop at a time; nothing fitted. |
| Run 044 noisy training views (IMG092) | no | clean | Per-crop noise seeded by ROI, encoded by the frozen backbone. Only views of training-block crops enter a fit. Which crops have a view was a random sample drawn from days on both sides, without fitting. |
| Run 044 noise03 views and run 103 noise03 library | no | clean | Not scored in E4; no fit reads them. |
| Measurement library (`library.npz`, `library_dev.npz`) | no | clean | Per-crop pixel measurements. Fill values are medians of the fitting rows. |
| Library family pruning (topology, protrusion, qc), swap column, run 105 monotone list and allowed pairs | design choice | **leak (selection)** | Fixed in earlier runs from work on days that include test-block days. |
| Run 105 G8 swap table (`g8_corr.json`, copied into work/e4/) | yes | **leak (label-free)** | Correlations computed on run 105's 42 training days, 16 of them in the test block. It decides that one estimated input (FeretDiameter) is replaced by a library measurement. No labels enter. |
| Concept estimators | no | clean | Refitted on the training block, with inner cross-fitting inside it. |
| Recorded concept values, direct inputs, symmetry cues | no | clean | Per-crop values. |
| Run 105 residual (Ridge + PCA, 4 components) | no | clean | Refitted on the fitting rows inside the fold code. |
| EBM head, A5 offsets | no | clean | Fitted on the training block; offsets from its inner out-of-fold probabilities. `ref_ebm` is cloned (settings only). |
| EBM and estimator settings (run 022 base, A4, residual size 4), concept schema, choice of A6/A5/A10 and R1 inputs | design choice | **leak (selection)** | Chosen by cross-validation or earlier runs over days that include test-block days. This is the 'pool reused' label. |
| A10 layer (temperature, bias, alpha, offsets, source prior) | no | clean | Fitted on training-block inner out-of-fold probabilities. EM reads each test day's unlabelled crops (transductive). |
| Image heads (scaler and logistic regression) | no | clean | Fitted on the training block. |
| FeaturesV2 (R1) | no | clean | Per-crop features shipped with the dataset. Missing values are filled with training-block medians. |

No component was fitted earlier on all 55 days, and no model weights from an earlier fit on this pool enter a model scored here. The leaks are choices made on days that include test-block days, so the scores may be higher than those of a design fixed before the test block.

## Limits

- Pool reused; one split, one fit per model. The interval covers test-day sampling only, not the choice of cut.
- v3.2 is transductive within a day: a day's crops are classified as one batch.
- Inner scores of v3 use the Addendum D approximation (fit-side estimates for inner assessment rows).
- No multiplicity correction. No reserved crop was read.

## Desktop verification (11 December 2026)

The desktop recomputed E4 from `work/e4/*.npz`, with labels and day names taken from run 121 `oof_a10_42.csv`:
- **Split:** 23 test days and 32 training days. The last training date is 20240205 and the first test date is 20240206. Every crop is a pool crop.
- **Scores:** sklearn macro-F1 and accuracy match the report for all seven models to 2 decimals.
- **v3.2:** applying `prior_shift.predict_batch` with the stored v3.2 parameters (T 0.9876, α 400) to v3's `proba_base` gives 0 differences.
- **Intervals:** my own day bootstrap (1,000 draws, a different seed) agrees:
  - v3.2 − v3: +0.32 to +3.74;
  - v3.2 − IMG092+A6: −4.32 to −1.67;
  - v3.2 − R1: +0.95 to +7.18;
  - v3.2 − (IMG092+A6 + A10 layer): −7.09 to −3.47. This last comparison is not in the amendment and is reported as a measurement only.
