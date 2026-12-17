# Run 126: v3.2 frozen

v3.2 is **A10**: the run 122 v3 model, unchanged, followed by a post-processing layer. The layer is bias-corrected temperature scaling, then an EM correction of the class prior run separately on each day's crops, then per-class offsets. It is **selected after seeing results**. **There is no held-out number.** A first held-out number needs fresh labelled data and its own dated amendment.

**Transductive:** a crop's prediction depends on the other crops of the same day group, so a day's crops must be classified as one batch.

## Cross-validation on record (run 121 arm A10; copied, not recomputed)

| Seed | Model | Macro-F1 | Accuracy | Balanced accuracy | ECE |
|---|---|---|---|---|---|
| 42 | v3 | 93.80 | 94.82 | 93.88 | 0.0044 |
| 42 | v3.2 | 94.47 | 95.36 | 94.49 | 0.0070 |
| 44 | v3 | 93.86 | 94.78 | 94.05 | 0.0050 |
| 44 | v3.2 | 94.12 | 95.01 | 94.35 | 0.0090 |

Gain over v3: seed 42 +0.67 (95% interval -0.21 to +1.53), seed 44 +0.26 (-0.45 to +1.07). Both intervals include 0.

## The frozen layer (`v3_2_postproc.json`)

- Temperature T = 0.9644; alpha = 200.0; unit: day group (a day's crops are classified as one batch).
- Fitted by `prior_shift.fit_fold` on the seed-42 out-of-fold v3 probabilities before offsets (all 36,983 crops).

| Class | b | pi_s | Offset |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | +0.000 | 0.1102 | +0.1 |
| Centric_diatoms | +1.011 | 0.0663 | +0.2 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | -0.428 | 0.0310 | -0.1 |
| Chaetoceros_spp | +1.504 | 0.2668 | +0.0 |
| Cryptophyceae | -0.282 | 0.0444 | +0.9 |
| Haslea_silbo | +1.068 | 0.0480 | +0.0 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | -0.378 | 0.0592 | +0.3 |
| Leptocylindrus_spp | +0.582 | 0.0790 | +0.3 |
| Proboscia_spp._Rhizosolenia_spp | +0.108 | 0.0460 | +0.1 |
| Prorocentrum_redfieldii | -0.593 | 0.0396 | -1.6 |
| Pyramimonas_spp | +0.091 | 0.0295 | +0.0 |
| Scrippsiella_acuminata_like | -0.839 | 0.0334 | +0.1 |
| Tenuicylindrus_belgicus | -0.511 | 0.0429 | +0.8 |
| Thalassionema_spp | +0.607 | 0.0599 | +0.2 |
| Thalassiosira_gravida | +0.002 | 0.0439 | -1.0 |

Macro-F1 for each alpha on the out-of-fold probabilities the layer is fitted on (in-sample for the layer, used only to choose alpha):

| alpha | 0.0 | 25.0 | 50.0 | 100.0 | 200.0 | 400.0 | 800.0 | inf |
|---|---|---|---|---|---|---|---|---|
| macro-F1 | 94.85 | 94.89 | 94.90 | 94.93 | 94.95 | 94.94 | 94.91 | 94.38 |

## Checks

1. **Reproduction: passed.** The layer fitted as one fold (seed 42, fold 0, 8,280 crops) differs from the run 121 A10 predictions in 0 crops.
2. **Stored-model path: passed.** Run 122 hashes recompute (46 files, 21 inputs). v3's in-sample macro-F1 through run 122's `predict_v3` is 96.4764, equal to run 122's record. v3.2 in-sample 96.63 (sanity only, not a performance number); 853 crops change.
3. **Layer: passed.** T finite and positive; rescoring from the JSON matches the fit score (difference 0.0e+00). NLL 0.1801 before calibration, 0.1387 after.
4. **Hashes: passed.** `frozen.json` holds SHA-256 of 46 files, 4 run 122 model files and 13 inputs; all recompute.

## Limits

- Selected after seeing results; both seed intervals include 0; one fold per seed loses more than 1 point (run 121).
- The layer is fitted on out-of-fold probabilities of models fitted on about 80% of the pool and applied to the model fitted on all of it (as v3's offsets in run 122).
- Calibration error rises from v3 (run 121: ECE 0.0044 to 0.0070 at seed 42).
- v3 (run 122) stays frozen and its numbers stand. No reserved crop was read.
