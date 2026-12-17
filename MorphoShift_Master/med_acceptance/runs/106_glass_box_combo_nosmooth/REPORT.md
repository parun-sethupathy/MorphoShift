# Run 106: glass-box combination without smoothing (G1 + G4 + G8)

Date: 6 December 2026. Status: post hoc, exploratory. Amendment: `AMENDMENT.md` (written before any number).

## Outcome
**Passes the decision rule, provisionally.** The configuration was chosen after seeing run 105's results on the same folds, so this pass carries selection optimism. No freeze was made; freezing needs the user's decision.

## Gate
Fresh baseline refit: CV macro-F1 91.44 (expected 91.44), noise03 drop 1.62
(expected 1.62), prediction agreement with run 105's baseline 1.0000. Passed: True.

## Results (27,385 training crops, 42 days, GroupKFold(5))
| Model | Macro-F1 | Accuracy | noise03 drop | Residual share | Terms | Terms for 90% | Roughness native / grid | Non-monotonic declared curves |
|---|---|---|---|---|---|---|---|---|
| Baseline LIB-R4 | 91.44 | 91.96 | 1.62 | 0.0731 | 53 | 30 | 11.98 / 13.04 | 43 |
| G1 + G4 + G8 (this run) | 91.52 | 92.00 | 1.46 | 0.0655 | 53 | 29 | 12.44 / 12.84 | 0 |
| Run 105 combination (with G3 s3) | 91.48 | 91.86 | 2.48 | 0.0545 | 53 | 31 | 0.38 / 1.68 | 0 |

Change from baseline: +0.09 macro-F1, 95% day-clustered bootstrap interval [-0.24, +0.46];
per-fold changes [0.41, -1.11, -0.12, 0.23, 0.21]. Change in noise03 drop: {"diff_pp": -0.16, "lo_pp": -0.43, "hi_pp": 0.2}.

## Decision rule
- Within 0.5 macro-F1 of the baseline: True
- noise03 drop no worse than the baseline's: True
- Readability better: True (fewer terms False, smoother False,
  fewer non-monotonic declared curves True,
  estimated inputs 15 of 16)

## Per-class F1
| Class | Baseline | This run | Change |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 97.44 | 97.77 | +0.33 |
| Centric_diatoms | 91.26 | 91.58 | +0.32 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 55.75 | 55.43 | -0.32 |
| Chaetoceros_spp | 90.82 | 90.69 | -0.13 |
| Cryptophyceae | 95.31 | 95.51 | +0.20 |
| Haslea_silbo | 99.28 | 99.35 | +0.07 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 95.74 | 95.94 | +0.20 |
| Leptocylindrus_spp | 89.74 | 89.16 | -0.58 |
| Proboscia_spp._Rhizosolenia_spp | 88.02 | 88.09 | +0.07 |
| Prorocentrum_redfieldii | 98.34 | 98.61 | +0.27 |
| Pyramimonas_spp | 91.93 | 91.89 | -0.04 |
| Scrippsiella_acuminata_like | 90.13 | 90.95 | +0.82 |
| Tenuicylindrus_belgicus | 95.85 | 95.90 | +0.05 |
| Thalassionema_spp | 98.24 | 98.30 | +0.06 |
| Thalassiosira_gravida | 93.70 | 93.67 | -0.03 |

## Caveats
- Post hoc: G3 was dropped because run 105 showed it raised the noise03 drop, on these same folds. Treat any pass as a
  hypothesis for held-out data, not a confirmed result.
- noise03 perturbs the measurement library and the swapped-in measurement only; Swin features, estimates and the 7 direct
  inputs stay clean, so the drop is not a whole-pipeline noise drop.
- The decision step and the shape library are glass-box; the Swin-T estimator and the residual are not. The residual
  share above is the opaque part's mean share of each decision.
- No development, reserved, external or SYKE crop was read.
