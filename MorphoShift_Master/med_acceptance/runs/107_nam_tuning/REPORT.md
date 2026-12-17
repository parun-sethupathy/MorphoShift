# Run 107: neural additive model tuning under nested cross-validation (training days only)

Exploratory. Search space, selection and rule were declared in `AMENDMENT.md` before any number. 27,385 crops, 42 days, outer `GroupKFold(5)`, inner `GroupKFold(3)`. Intervals: day-clustered bootstrap, 2,000 draws, seed 42.

**Gate:** config 0, one seed, gave 91.85 (run 104: 91.85), 100.00% of predictions identical to run 104. noise03 drop 2.27.

## Verdict

nam_nested gains +0.73 [+0.32, +1.50] over EBM-3 (needs >= +1.0: **no**); noise03 drop 1.96 against EBM-3's 1.62 (must not be larger: **not met**). **A head switch is not supported.** Nothing was frozen or refitted on all 42 days.

Tuning effect beyond ensembling (nam_nested minus nam104_ens5): +0.41 [-0.07, +0.87].

## Models

| Model | CV macro-F1 | Accuracy | Δ vs EBM-3 [95%] | Folds Δ | noise03 F1 | noise03 drop | Drop change [95%] | Terms | Residual share |
|---|---|---|---|---|---|---|---|---|---|
| EBM-3 (run 105) | 91.44 | 91.96 | — | — | 89.82 | 1.62 | — | 53 | 7.3% |
| nam_nested (tuned, nested, 5 seeds) | 92.17 | 92.78 | +0.73 [+0.32, +1.50] | +1.48, -0.92, +1.22, +2.86, +2.35 | 90.21 | 1.96 | +0.34 [-0.29, +0.67] | 60 (50+10) / 70 (50+20) | 12.3% |
| nam104_ens5 (run 104 config, 5 seeds) | 91.76 | 92.44 | +0.32 [+0.01, +1.04] | +0.19, +0.12, +1.42, +1.29, +2.86 | 89.34 | 2.42 | +0.80 [-0.02, +1.35] | 60 (50+10) | 11.1% |
| nam_best_nonnested (OPTIMISTIC) | 92.46 | 93.2 | +1.02 [+0.74, +1.96] | +1.26, +1.09, +1.22, +3.53, +2.35 | 90.76 | 1.7 | +0.08 [-0.44, +0.40] | 70 (50+20) | 13.5% |

Terms are listed as total (mains + pairs).

## Chosen configuration per outer fold

| Fold | Config | width | depth | dropout | term_dropout | weight_decay | lr | penalty | batch | smoothing | pairs | jitter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 16 | 128 | 2 | 0.0 | 0.05 | 0.0001 | 0.001 | 0.0 | 1024 | 0.05 | 20 | 0.1 |
| 1 | 7 | 128 | 2 | 0.0 | 0.05 | 0.01 | 0.001 | 0.0001 | 512 | 0.05 | 10 | 0.0 |
| 2 | 9 | 128 | 3 | 0.1 | 0.1 | 0.01 | 0.001 | 0.001 | 512 | 0.0 | 20 | 0.1 |
| 3 | 14 | 64 | 3 | 0.2 | 0.0 | 0.0001 | 0.003 | 0.0 | 1024 | 0.0 | 20 | 0.0 |
| 4 | 9 | 128 | 3 | 0.1 | 0.1 | 0.01 | 0.001 | 0.001 | 512 | 0.0 | 20 | 0.1 |

## Selection optimism: inner against outer

Inner scores are means of 3 single-seed inner folds; outer scores are the 5-seed ensemble on the held-out fold. Levels differ because the days differ; compare the two gain columns.

| Fold | Inner chosen | Inner config 0 | Inner gain | Outer nested | Outer config 0 (ens5) | Outer gain |
|---|---|---|---|---|---|---|
| 0 | 88.13 | 86.13 | +2.00 | 88.33 | 87.04 | +1.29 |
| 1 | 87.72 | 86.67 | +1.05 | 89.11 | 90.15 | -1.04 |
| 2 | 88.37 | 87.75 | +0.62 | 91.96 | 92.16 | -0.20 |
| 3 | 91.35 | 90.72 | +0.63 | 77.87 | 76.3 | +1.57 |
| 4 | 89.33 | 88.79 | +0.54 | 87.27 | 87.78 | -0.51 |
| mean | | | +0.97 | | | +0.22 |

## All configurations on the outer folds (one seed; optimistic reference only)

Best pooled: config 9.

| Config | CV macro-F1 | noise03 F1 | noise03 drop | Mean inner F1 |
|---|---|---|---|---|
| 9 | 92.42 | 90.78 | 1.64 | 88.46 |
| 7 | 92.22 | 89.94 | 2.28 | 88.51 |
| 17 | 92.05 | 90.14 | 1.91 | 88.19 |
| 23 | 91.98 | 89.85 | 2.13 | 88.21 |
| 14 | 91.96 | 90.29 | 1.67 | 88.06 |
| 0 | 91.85 | 89.58 | 2.27 | 88.01 |
| 5 | 91.83 | 90.27 | 1.56 | 87.75 |
| 2 | 91.73 | 89.94 | 1.79 | 88.09 |
| 3 | 91.69 | 89.61 | 2.08 | 87.78 |
| 16 | 91.65 | 89.77 | 1.88 | 88.36 |
| 24 | 91.64 | 89.94 | 1.70 | 87.81 |
| 6 | 91.63 | 90.12 | 1.51 | 87.80 |
| 21 | 91.49 | 89.88 | 1.61 | 87.48 |
| 15 | 91.48 | 89.64 | 1.84 | 88.13 |
| 19 | 91.43 | 89.78 | 1.65 | 87.70 |
| 13 | 91.41 | 89.65 | 1.76 | 87.44 |
| 11 | 91.4 | 89.67 | 1.73 | 87.93 |
| 12 | 91.39 | 89.62 | 1.77 | 88.34 |
| 18 | 91.34 | 89.4 | 1.94 | 88.34 |
| 10 | 91.32 | 89.49 | 1.83 | 87.88 |
| 1 | 91.29 | 89.49 | 1.80 | 87.74 |
| 22 | 91.2 | 89.5 | 1.70 | 87.70 |
| 4 | 90.98 | 89.25 | 1.73 | 88.13 |
| 8 | 90.95 | 89.22 | 1.73 | 86.81 |
| 20 | 90.37 | 88.64 | 1.73 | 87.61 |

## Per-class F1 (clean / noise03)

| Class | EBM-3 clean | nam_nested | nam104_ens5 | nam_best_nonnested |
|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | 97.44 | 98.12 / 91.08 | 98.32 / 90.33 | 98.17 / 91.83 |
| Centric_diatoms | 91.26 | 93.07 / 92.43 | 91.06 / 89.95 | 93.21 / 93.02 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 55.75 | 57.94 / 56.41 | 57.12 / 55.92 | 60.74 / 58.76 |
| Chaetoceros_spp | 90.82 | 91.98 / 91.34 | 91.68 / 91.24 | 92.76 / 92.07 |
| Cryptophyceae | 95.31 | 96.14 / 96.11 | 95.53 / 95.94 | 96.22 / 96.27 |
| Haslea_silbo | 99.28 | 99.31 / 99.31 | 99.31 / 99.48 | 99.38 / 99.38 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 95.74 | 95.97 / 96.25 | 96.28 / 96.36 | 96.61 / 96.56 |
| Leptocylindrus_spp | 89.74 | 89.73 / 88.61 | 89.29 / 87.87 | 89.89 / 88.91 |
| Proboscia_spp._Rhizosolenia_spp | 88.02 | 88.2 / 85.49 | 88.55 / 83.62 | 87.99 / 86.47 |
| Prorocentrum_redfieldii | 98.34 | 97.74 / 97.73 | 97.67 / 97.45 | 98.28 / 98.12 |
| Pyramimonas_spp | 91.93 | 92.86 / 92.42 | 91.82 / 91.11 | 93.09 / 92.86 |
| Scrippsiella_acuminata_like | 90.13 | 92.23 / 91.59 | 90.95 / 89.72 | 91.32 / 91.13 |
| Tenuicylindrus_belgicus | 95.85 | 95.93 / 95.71 | 96.03 / 94.97 | 95.94 / 95.49 |
| Thalassionema_spp | 98.24 | 98.6 / 83.88 | 98.79 / 82.86 | 98.57 / 85.95 |
| Thalassiosira_gravida | 93.7 | 94.69 / 94.79 | 94.0 / 93.31 | 94.66 / 94.53 |

## Budget

375 inner fits, 1.99 h of fit time, mean 19.1 s, max 36.0 s. Projection after outer fold 0: 1.95 h, so all 25 configs ran.

## Limits

- Inner folds reuse the outer fold's interaction pairs (mild leak of pair choice into selection only).
- The 42 training days have been reused by many earlier runs, including the one that suggested trying the NAM. Nesting removes the optimism of this search, not that of the project's history.
- noise03 perturbs the measurement library only; Swin features and the 16 estimates stay clean.
- A NAM is additive and each term can be plotted like an EBM term, but its shape functions are small neural nets (here an average of five), not binned lookup tables. The inputs still include Swin-T estimates and four residual components, so this is a statement about the head only.
- Residual share uses uncentred term contributions, as in run 105; it is not directly comparable with the EBM's centred terms.
