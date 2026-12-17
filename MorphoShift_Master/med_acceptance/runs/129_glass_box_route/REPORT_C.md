# Run 129 C: cost of removing Swin-T from the prediction path (post hoc, pool reused)

**Measurement only; nothing adopted.** G1 = v3 without residual components (Swin-T only in the concept estimators). G2 = measured concept inputs and no residual: no Swin-T output enters any step. Both use the A4 EBM, A5 offsets from inner folds, and optionally the A10 layer. Run 121 seed-42 folds, pooled out of fold (36,983 crops).

| Model | Macro-F1 | Accuracy |
|---|---|---|
| v3 | 93.80 | 94.82 |
| v3.2 | 94.47 | 95.36 |
| IMG092+A6 | 97.11 | 97.57 |
| R1 | 92.36 | 93.98 |
| G2 | 92.30 | 93.02 |
| G2+layer | 92.88 | 93.57 |
| G1 | 92.80 | 93.38 |
| G1+layer | 93.16 | 93.70 |

## Comparisons (macro-F1 points; paired day-block bootstrap, 2,000 draws, seed 42)

| Comparison | Difference | 95% interval | Fixes | Breaks |
|---|---|---|---|---|
| G2 - v3 | -1.50 | -2.14 to -0.81 | 703 | 1,371 |
| G2+layer - v3.2 | -1.59 | -2.12 to -0.87 | 513 | 1,176 |
| G2+layer - IMG092+A6 | -4.23 | -5.38 to -3.24 | 548 | 2,030 |
| G2 - R1 | -0.06 | -1.05 to 1.03 | 1,196 | 1,552 |
| G2+layer - R1 | +0.52 | -0.57 to 2.07 | 1,298 | 1,450 |
| G1 - v3 | -1.00 | -1.35 to -0.65 | 387 | 922 |
| G1+layer - v3.2 | -1.30 | -1.89 to -0.86 | 243 | 856 |
| G1+layer - IMG092+A6 | -3.94 | -5.25 to -3.20 | 507 | 1,939 |
| G1 - R1 | +0.44 | -0.47 to 1.40 | 1,255 | 1,478 |
| G1+layer - R1 | +0.80 | -0.52 to 2.05 | 1,326 | 1,428 |

## Per-class F1

| Class | v3 | v3.2 | IMG092+A6 | R1 | G2 | G2+layer | G1 | G1+layer |
|---|---|---|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | 98.75 | 98.77 | 99.67 | 95.19 | 95.06 | 94.89 | 95.45 | 95.44 |
| Centric_diatoms | 93.32 | 94.76 | 97.04 | 95.54 | 91.34 | 91.74 | 93.29 | 94.01 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 66.10 | 63.84 | 80.83 | 46.07 | 59.30 | 56.74 | 59.13 | 55.30 |
| Chaetoceros_spp | 94.56 | 94.61 | 96.99 | 93.22 | 92.59 | 92.79 | 92.29 | 92.26 |
| Cryptophyceae | 97.62 | 97.36 | 98.65 | 98.75 | 97.98 | 97.39 | 97.01 | 97.37 |
| Haslea_silbo | 99.69 | 99.75 | 99.89 | 99.44 | 99.52 | 99.72 | 99.55 | 99.66 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 97.27 | 97.66 | 99.57 | 96.62 | 95.20 | 96.06 | 96.40 | 97.17 |
| Leptocylindrus_spp | 93.37 | 95.78 | 98.59 | 92.63 | 91.47 | 94.22 | 93.17 | 95.02 |
| Proboscia_spp._Rhizosolenia_spp | 91.59 | 94.67 | 97.44 | 89.77 | 90.95 | 95.82 | 91.10 | 94.31 |
| Prorocentrum_redfieldii | 99.25 | 99.66 | 99.76 | 98.77 | 99.59 | 99.73 | 99.29 | 99.56 |
| Pyramimonas_spp | 90.71 | 91.98 | 93.12 | 93.63 | 91.43 | 92.53 | 90.94 | 91.55 |
| Scrippsiella_acuminata_like | 93.74 | 96.40 | 98.55 | 96.29 | 93.08 | 95.16 | 94.22 | 95.52 |
| Tenuicylindrus_belgicus | 96.37 | 98.65 | 98.43 | 96.90 | 96.31 | 98.56 | 97.07 | 98.25 |
| Thalassionema_spp | 98.51 | 98.85 | 99.75 | 98.52 | 97.99 | 97.66 | 97.69 | 98.08 |
| Thalassiosira_gravida | 96.08 | 94.26 | 98.31 | 94.07 | 92.68 | 90.19 | 95.37 | 93.95 |

## G2 per fold

| Fold | Inner before | Inner after offsets | Terms | Pairs | Non-monotone | T | alpha |
|---|---|---|---|---|---|---|---|
| 0 | 90.74 | 91.64 | 56 | 10 | 0 | 1.011 | 100.0 |
| 1 | 91.20 | 92.18 | 56 | 10 | 0 | 0.994 | 50.0 |
| 2 | 92.07 | 92.92 | 56 | 10 | 0 | 1.000 | 400.0 |
| 3 | 91.19 | 91.95 | 56 | 10 | 0 | 1.026 | 25.0 |
| 4 | 91.47 | 92.39 | 56 | 10 | 0 | 1.009 | 25.0 |

## G1 per fold

| Fold | Inner before | Inner after offsets | Terms | Pairs | Non-monotone | T | alpha |
|---|---|---|---|---|---|---|---|
| 0 | 90.00 | 91.41 | 56 | 10 | 0 | 1.009 | 400.0 |
| 1 | 91.71 | 92.59 | 56 | 10 | 0 | 0.990 | 200.0 |
| 2 | 92.31 | 93.37 | 56 | 10 | 0 | 1.001 | 800.0 |
| 3 | 91.09 | 92.42 | 56 | 10 | 0 | 0.983 | 50.0 |
| 4 | 92.04 | 93.11 | 56 | 10 | 0 | 0.993 | 400.0 |

## Limits

- Pool reused; one split seed; post hoc. Not a held-out score.
- G2's measured inputs come from fixed pixel code; the 7 direct inputs and library columns are per-crop measurements too.
- noise03 not scored; adoption rules not applied. No reserved crop was read.
