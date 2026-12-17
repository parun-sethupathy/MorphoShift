
### FlowCam reserve (n = 17808)

| Model | Macro-F1 | 95% CI | Accuracy | 95% CI | Balanced acc. | ECE (15) | Brier | Bray-Curtis | Terms |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| V2 | 20.66 | [20.07, 21.21] | 21.38 | [20.79, 21.98] | 27.64 | 0.5872 | 1.3045 | 0.6659 | 53 |
| IMG | 22.78 | [22.22, 23.36] | 21.22 | [20.65, 21.82] | 31.77 | 0.7201 | 1.4747 | 0.6988 | - |
| R4 | 22.99 | [22.35, 23.57] | 22.28 | [21.68, 22.90] | 29.42 | 0.5511 | 1.2545 | 0.6488 | 53 |
| LIB_D | 27.10 | [26.47, 27.73] | 23.90 | [23.26, 24.51] | 33.07 | 0.5402 | 1.2162 | 0.6314 | 37 |

| Paired difference | Macro-F1 (points) | 95% CI (image bootstrap) | Accuracy (points) | Primary question |
|---|---:|---|---:|---|
| V2 minus IMG | -2.13 | [-2.86, -1.37] | +0.16 | yes |
| V2 minus LIB_D | -6.45 | [-7.14, -5.76] | -2.52 | yes |
| R4 minus IMG | +0.20 | [-0.59, +0.95] | +1.06 | no |
| LIB_D minus IMG | +4.32 | [+3.51, +5.09] | +2.68 | no |
| V2 minus R4 | -2.33 | [-2.80, -1.86] | -0.90 | no |

### CytoSense early stop (source check) (n = 1978)

| Model | Macro-F1 | 95% CI | Accuracy | 95% CI | Balanced acc. | ECE (15) | Brier | Bray-Curtis | Terms |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| V2 | 88.61 | [87.06, 89.88] | 88.78 | [87.26, 90.14] | 88.84 | 0.0183 | 0.1656 | 0.0283 | 53 |
| IMG | 97.00 | [96.25, 97.70] | 97.02 | [96.26, 97.72] | 97.05 | 0.0102 | 0.0434 | 0.0076 | - |
| R4 | 88.53 | [87.07, 89.78] | 88.68 | [87.21, 89.99] | 88.75 | 0.0215 | 0.1699 | 0.0228 | 53 |
| LIB_D | 80.69 | [78.94, 82.39] | 81.19 | [79.47, 82.86] | 81.10 | 0.0435 | 0.2663 | 0.0268 | 37 |

| Paired difference | Macro-F1 (points) | 95% CI (image bootstrap) | Accuracy (points) | Primary question |
|---|---:|---|---:|---|
| V2 minus IMG | -8.40 | [-9.99, -6.94] | -8.24 | yes |
| V2 minus LIB_D | +7.91 | [+6.19, +9.61] | +7.58 | yes |
| R4 minus IMG | -8.47 | [-10.07, -7.01] | -8.34 | no |
| LIB_D minus IMG | -16.31 | [-18.14, -14.48] | -15.82 | no |
| V2 minus R4 | +0.08 | [-0.88, +0.98] | +0.10 | no |

### Per-label F1 and recall on FlowCam (F1 / recall, percent)

| Label | Support | V2 | IMG | R4 | LIB_D |
|---|---:|---:|---:|---:|---:|
| Aphanizomenon_flosaquae | 1138 | 32.5 / 20.6 | 24.2 / 13.8 | 42.4 / 28.8 | 20.5 / 11.6 |
| Apocalathium_malmogiense | 1647 | 66.4 / 74.9 | 38.5 / 24.3 | 73.2 / 85.1 | 57.4 / 55.2 |
| Chrysotila_roscoffensis | 453 | 0.0 / 0.0 | 9.1 / 44.8 | 0.0 / 0.0 | 0.0 / 0.0 |
| Diatoma_tenuis | 939 | 33.7 / 20.7 | 72.4 / 57.0 | 26.9 / 15.7 | 59.5 / 86.2 |
| Gymnodinium_corollarium | 2618 | 7.8 / 4.0 | 16.4 / 8.9 | 0.7 / 0.3 | 2.8 / 1.4 |
| Kryptoperidium_foliaceum | 1030 | 15.5 / 42.9 | 21.6 / 80.7 | 12.5 / 22.5 | 20.7 / 22.2 |
| Levanderina_fissa | 867 | 11.3 / 21.1 | 6.6 / 3.8 | 15.2 / 49.4 | 14.4 / 96.0 |
| Melosira_arctica | 826 | 56.1 / 92.0 | 58.9 / 48.7 | 55.0 / 82.3 | 61.4 / 67.0 |
| Nephroselmis_pyriformis | 286 | 69.1 / 52.8 | 23.0 / 79.0 | 74.3 / 59.1 | 79.8 / 68.2 |
| Peridiniella_catenata | 585 | 15.3 / 84.3 | 31.5 / 57.6 | 15.8 / 78.3 | 55.0 / 68.2 |
| Pseudopedinella_sp | 1849 | 0.0 / 0.0 | 0.9 / 0.5 | 0.0 / 0.0 | 0.0 / 0.0 |
| Rhinomonas_nottbecki | 1394 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 8.5 / 4.5 |
| Rhodomonas_salina | 2232 | 0.3 / 0.2 | 12.8 / 7.6 | 1.9 / 1.1 | 2.4 / 1.3 |
| Teleaulax_acuta | 486 | 1.8 / 1.0 | 25.7 / 49.8 | 27.0 / 18.7 | 24.2 / 14.4 |
| Tetraselmis_sp | 1458 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |

### Predicted label histogram on FlowCam (column sums of the confusion matrix)

| Label | True | V2 | IMG | R4 | LIB_D |
|---|---:|---:|---:|---:|---:|
| Aphanizomenon_flosaquae | 1138 | 309 | 158 | 410 | 148 |
| Apocalathium_malmogiense | 1647 | 2070 | 437 | 2181 | 1519 |
| Chrysotila_roscoffensis | 453 | 3 | 4007 | 2 | 0 |
| Diatoma_tenuis | 939 | 214 | 540 | 156 | 1780 |
| Gymnodinium_corollarium | 2618 | 114 | 236 | 36 | 72 |
| Kryptoperidium_foliaceum | 1030 | 4658 | 6648 | 2677 | 1183 |
| Levanderina_fissa | 867 | 2359 | 129 | 4774 | 10687 |
| Melosira_arctica | 826 | 1884 | 538 | 1648 | 976 |
| Nephroselmis_pyriformis | 286 | 151 | 1683 | 169 | 203 |
| Peridiniella_catenata | 585 | 5842 | 1552 | 5229 | 865 |
| Pseudopedinella_sp | 1849 | 0 | 54 | 2 | 0 |
| Rhinomonas_nottbecki | 1394 | 0 | 1 | 1 | 69 |
| Rhodomonas_salina | 2232 | 133 | 410 | 336 | 214 |
| Teleaulax_acuta | 486 | 71 | 1394 | 187 | 92 |
| Tetraselmis_sp | 1458 | 0 | 21 | 0 | 0 |

Other: {"library_nan_rate_fc": 0.0, "noise_gated_share_fc": 0.0, "seconds": 1677} FC failures dropped: 0 split: {"cs_fit": 11209, "cs_early_stop": 1978, "fc_test": 17808, "train_sha_in_test": 0}
