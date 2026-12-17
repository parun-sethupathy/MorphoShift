### Scored cohort (n = 17652)

Classes scored: {"Centric_diatoms": 7290, "Chaetoceros_spp": 1595, "Cryptophyceae": 7543, "Pyramimonas_spp": 1224}  below minimum: {}

| Model | Macro-F1 | 95% CI image | 95% CI block | Accuracy | 95% CI image | 95% CI block | Balanced acc. | ECE (15) | Brier | Bray-Curtis | Predicted outside the 4 classes (%) | Descriptive only |
|---|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---|
| V2 | 67.14 | [66.35, 67.95] | [63.54, 69.76] | 60.03 | [59.31, 60.77] | [55.02, 65.07] | 64.38 | 0.2587 | 0.6403 | 0.3264 | 28.23 | no |
| LIB_R4 | 65.26 | [64.40, 66.10] | [61.86, 67.92] | 57.92 | [57.22, 58.63] | [53.04, 62.74] | 60.41 | 0.2630 | 0.6640 | 0.3346 | 29.71 | no |
| IMG092 | 64.80 | [63.95, 65.61] | [59.16, 68.91] | 61.20 | [60.50, 61.94] | [56.68, 65.75] | 70.05 | 0.2754 | 0.6406 | 0.3083 | 18.99 | no |
| F2 | 68.38 | [67.64, 69.14] | [64.80, 71.17] | 61.05 | [60.36, 61.78] | [55.89, 66.15] | 65.43 | 0.2435 | 0.6150 | 0.3181 | 27.87 | no |
| F2_TWIN | 58.24 | [57.43, 59.05] | [52.48, 62.85] | 57.54 | [56.84, 58.30] | [52.98, 62.09] | 67.21 | 0.3177 | 0.7201 | 0.3500 | 15.30 | no |
| REF044 | 57.09 | [56.20, 57.95] | [53.16, 59.86] | 50.52 | [49.82, 51.26] | [46.18, 54.76] | 53.68 | 0.3062 | 0.7877 | 0.3583 | 32.61 | yes |
| LIB_R0 | 63.46 | [62.59, 64.25] | [59.93, 66.10] | 55.97 | [55.21, 56.71] | [51.23, 60.70] | 60.24 | 0.2750 | 0.6903 | 0.3583 | 30.38 | yes |

### Comparisons (macro-F1 difference, points)

| Comparison | Rule | Difference | CI image | CI block | Governing interval | Per-class F1 differences (Centric_diatoms, Chaetoceros_spp, Cryptophyceae, Pyramimonas_spp) | Same-sign classes (+/-) | Accuracy diff | Verdict |
|---|---|---:|---|---|---|---|---|---:|---|
| V2 minus IMG092 | non_inferiority | +2.34 | [+1.45, +3.24] | [-0.05, +5.54] | [-0.05, +5.54] | -14.7, -6.3, +10.1, +20.2 | 2/2 | -1.17 | non-inferior |
| V2 minus LIB_R4 | superiority | +1.87 | [+1.30, +2.47] | [+0.87, +2.69] | [+0.87, +2.69] | -2.6, -1.5, +3.5, +8.1 | 2/2 | +2.11 | inconclusive |
| F2 minus F2_TWIN | non_inferiority | +10.14 | [+9.28, +10.99] | [+7.41, +13.41] | [+7.41, +13.41] | -10.1, +2.5, +14.1, +34.0 | 3/1 | +3.51 | non-inferior |
| F2 minus V2 | superiority | +1.24 | [+0.68, +1.80] | [+0.61, +1.89] | [+0.61, +1.89] | +2.2, -3.1, +0.5, +5.4 | 3/1 | +1.02 | better |
| LIB_R4 minus IMG092 | descriptive | +0.47 | [-0.54, +1.35] | [-2.05, +3.87] | [-2.05, +3.87] | -12.1, -4.8, +6.6, +12.2 | 2/2 | -3.28 | descriptive |
| V2 minus REF044 | descriptive | +10.05 | [+9.29, +10.82] | [+8.79, +11.72] | [+8.79, +11.72] | +1.5, +2.5, +11.7, +24.5 | 4/0 | +9.52 | descriptive |
| V2 minus LIB_R0 | descriptive | +3.67 | [+3.17, +4.20] | [+3.03, +4.21] | [+3.03, +4.21] | +1.5, +4.3, +4.2, +4.6 | 4/0 | +4.07 | descriptive |

### Per-class F1 and recall (F1 / recall, percent)

| Class | Support | V2 | LIB_R4 | IMG092 | F2 | F2_TWIN | REF044 | LIB_R0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Centric_diatoms | 7290 | 39.3 / 26.8 | 41.9 / 29.9 | 54.0 / 41.9 | 41.4 / 28.3 | 51.6 / 38.8 | 37.8 / 27.4 | 37.8 / 25.9 |
| Chaetoceros_spp | 1595 | 59.9 / 74.6 | 61.4 / 74.2 | 66.2 / 92.8 | 56.8 / 69.2 | 54.2 / 92.0 | 57.4 / 67.7 | 55.6 / 72.4 |
| Cryptophyceae | 7543 | 93.1 / 87.7 | 89.6 / 81.9 | 83.0 / 71.0 | 93.7 / 88.6 | 79.5 / 66.1 | 81.4 / 69.2 | 88.9 / 80.6 |
| Pyramimonas_spp | 1224 | 76.2 / 68.5 | 68.2 / 55.6 | 56.0 / 74.4 | 81.6 / 75.6 | 47.6 / 72.1 | 51.7 / 50.4 | 71.6 / 62.2 |

### Predicted label counts (columns of the confusion matrix with at least one prediction by any model)

| Predicted label | V2 | LIB_R4 | IMG092 | F2 | F2_TWIN | REF044 | LIB_R0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Centric_diatoms | 2651 | 3128 | 4029 | 2663 | 3669 | 3287 | 2697 |
| Chaetoceros_spp | 2373 | 2258 | 2878 | 2290 | 3815 | 2163 | 2557 |
| Cryptophyceae | 6670 | 6248 | 5362 | 6734 | 4986 | 5283 | 6135 |
| Pyramimonas_spp | 975 | 774 | 2031 | 1045 | 2481 | 1163 | 901 |
| Asterionellopsis_cf._glacialis | 74 | 42 | 20 | 127 | 22 | 69 | 66 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 233 | 261 | 436 | 316 | 362 | 211 | 233 |
| Haslea_silbo | 1 | 2 | 2 | 4 | 1 | 15 | 9 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 126 | 282 | 8 | 344 | 11 | 96 | 456 |
| Leptocylindrus_spp | 3166 | 2901 | 1494 | 2865 | 1082 | 3225 | 2500 |
| Proboscia_spp._Rhizosolenia_spp | 3 | 1 | 8 | 3 | 17 | 5 | 1 |
| Prorocentrum_redfieldii | 465 | 870 | 326 | 452 | 313 | 1157 | 969 |
| Scrippsiella_acuminata_like | 152 | 166 | 209 | 96 | 247 | 157 | 168 |
| Tenuicylindrus_belgicus | 374 | 404 | 771 | 333 | 511 | 503 | 612 |
| Thalassionema_spp | 0 | 4 | 3 | 2 | 1 | 2 | 0 |
| Thalassiosira_gravida | 389 | 311 | 75 | 378 | 134 | 316 | 348 |

### Tier B (macro-F1 at least 82.0)

- V2: 67.14, meets: no
- F2: 68.38, meets: no

### S1, three genus-level classes ['Chaetoceros_spp', 'Pyramimonas_spp', 'Cryptophyceae'] n = 10362 

- V2: 84.98
- LIB_R4: 81.25
- IMG092: 78.46
- F2: 85.81
- F2_TWIN: 74.35
- REF044: 71.24
- LIB_R0: 81.64

### Top 3 predictions by source folder

| Folder | V2 | LIB_R4 | IMG092 | F2 | F2_TWIN | REF044 | LIB_R0 |
|---|---|---|---|---|---|---|---|
| Centrales_sp | Centric_diatoms 60%; Scrippsiella_acuminata_like 20%; Thalassiosira_gravida 19% | Centric_diatoms 62%; Scrippsiella_acuminata_like 21%; Thalassiosira_gravida 18% | Centric_diatoms 80%; Thalassiosira_gravida 13%; Scrippsiella_acuminata_like 7% | Centric_diatoms 73%; Thalassiosira_gravida 16%; Scrippsiella_acuminata_like 10% | Centric_diatoms 77%; Thalassiosira_gravida 17%; Scrippsiella_acuminata_like 6% | Centric_diatoms 66%; Thalassiosira_gravida 18%; Scrippsiella_acuminata_like 15% | Centric_diatoms 64%; Scrippsiella_acuminata_like 19%; Thalassiosira_gravida 17% |
| Chaetoceros_sp | Chaetoceros_spp 77%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 10%; Leptocylindrus_spp 5% | Chaetoceros_spp 74%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 12%; Leptocylindrus_spp 4% | Chaetoceros_spp 93%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 4%; Pyramimonas_spp 1% | Chaetoceros_spp 72%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 12%; Leptocylindrus_spp 4% | Chaetoceros_spp 92%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 6%; Pyramimonas_spp 1% | Chaetoceros_spp 68%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 12%; Hemiaulus_hauckii_Hemiaulus_sinensis 5% | Chaetoceros_spp 72%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 12%; Leptocylindrus_spp 4% |
| Chaetoceros_sp_single | Chaetoceros_spp 60%; Asterionellopsis_cf._glacialis 25%; Hemiaulus_hauckii_Hemiaulus_sinensis 11% | Chaetoceros_spp 73%; Asterionellopsis_cf._glacialis 14%; Hemiaulus_hauckii_Hemiaulus_sinensis 12% | Chaetoceros_spp 94%; Asterionellopsis_cf._glacialis 3%; Hemiaulus_hauckii_Hemiaulus_sinensis 2% | Chaetoceros_spp 48%; Asterionellopsis_cf._glacialis 38%; Hemiaulus_hauckii_Hemiaulus_sinensis 8% | Chaetoceros_spp 93%; Asterionellopsis_cf._glacialis 4%; Hemiaulus_hauckii_Hemiaulus_sinensis 1% | Chaetoceros_spp 67%; Pyramimonas_spp 19%; Hemiaulus_hauckii_Hemiaulus_sinensis 6% | Chaetoceros_spp 72%; Asterionellopsis_cf._glacialis 13%; Hemiaulus_hauckii_Hemiaulus_sinensis 12% |
| Cryptomonadales | Cryptophyceae 48%; Prorocentrum_redfieldii 25%; Centric_diatoms 21% | Cryptophyceae 37%; Prorocentrum_redfieldii 35%; Centric_diatoms 25% | Prorocentrum_redfieldii 30%; Cryptophyceae 28%; Centric_diatoms 25% | Cryptophyceae 53%; Centric_diatoms 24%; Prorocentrum_redfieldii 22% | Prorocentrum_redfieldii 29%; Cryptophyceae 25%; Pyramimonas_spp 25% | Prorocentrum_redfieldii 40%; Cryptophyceae 30%; Centric_diatoms 24% | Prorocentrum_redfieldii 37%; Cryptophyceae 36%; Centric_diatoms 22% |
| Cryptophyceae-Teleaulax | Cryptophyceae 92%; Prorocentrum_redfieldii 4%; Centric_diatoms 3% | Cryptophyceae 87%; Prorocentrum_redfieldii 9%; Centric_diatoms 4% | Cryptophyceae 75%; Pyramimonas_spp 14%; Centric_diatoms 7% | Cryptophyceae 92%; Prorocentrum_redfieldii 4%; Centric_diatoms 3% | Cryptophyceae 70%; Pyramimonas_spp 20%; Centric_diatoms 5% | Cryptophyceae 73%; Prorocentrum_redfieldii 12%; Centric_diatoms 8% | Cryptophyceae 85%; Prorocentrum_redfieldii 10%; Centric_diatoms 3% |
| Cyclotella_choctawhatcheeana | Chaetoceros_spp 61%; Centric_diatoms 34%; Leptocylindrus_spp 2% | Centric_diatoms 68%; Chaetoceros_spp 30%; Leptocylindrus_spp 2% | Chaetoceros_spp 48%; Centric_diatoms 48%; Pyramimonas_spp 4% | Centric_diatoms 51%; Chaetoceros_spp 43%; Leptocylindrus_spp 3% | Chaetoceros_spp 51%; Centric_diatoms 47%; Pyramimonas_spp 2% | Centric_diatoms 57%; Chaetoceros_spp 36%; Leptocylindrus_spp 4% | Chaetoceros_spp 54%; Centric_diatoms 43%; Leptocylindrus_spp 1% |
| Melosira_arctica | Leptocylindrus_spp 40%; Chaetoceros_spp 30%; Centric_diatoms 14% | Chaetoceros_spp 33%; Leptocylindrus_spp 30%; Centric_diatoms 14% | Chaetoceros_spp 35%; Centric_diatoms 30%; Proboscia_spp._Rhizosolenia_spp 12% | Chaetoceros_spp 44%; Leptocylindrus_spp 26%; Centric_diatoms 14% | Chaetoceros_spp 35%; Centric_diatoms 16%; Proboscia_spp._Rhizosolenia_spp 16% | Leptocylindrus_spp 28%; Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 21%; Chaetoceros_spp 14% | Chaetoceros_spp 37%; Leptocylindrus_spp 28%; Centric_diatoms 14% |
| Pyramimonas_sp | Pyramimonas_spp 68%; Centric_diatoms 28%; Cryptophyceae 4% | Pyramimonas_spp 56%; Centric_diatoms 39%; Cryptophyceae 5% | Pyramimonas_spp 74%; Centric_diatoms 24%; Cryptophyceae 0% | Pyramimonas_spp 76%; Centric_diatoms 21%; Cryptophyceae 4% | Pyramimonas_spp 72%; Centric_diatoms 27%; Chaetoceros_spp 0% | Pyramimonas_spp 50%; Centric_diatoms 45%; Cryptophyceae 5% | Pyramimonas_spp 62%; Centric_diatoms 33%; Cryptophyceae 4% |
| Skeletonema_marinoi | Leptocylindrus_spp 75%; Chaetoceros_spp 12%; Tenuicylindrus_belgicus 9% | Leptocylindrus_spp 68%; Chaetoceros_spp 14%; Tenuicylindrus_belgicus 10% | Leptocylindrus_spp 36%; Chaetoceros_spp 29%; Tenuicylindrus_belgicus 18% | Leptocylindrus_spp 68%; Chaetoceros_spp 14%; Tenuicylindrus_belgicus 8% | Chaetoceros_spp 51%; Leptocylindrus_spp 26%; Tenuicylindrus_belgicus 11% | Leptocylindrus_spp 76%; Tenuicylindrus_belgicus 12%; Chaetoceros_spp 10% | Leptocylindrus_spp 59%; Chaetoceros_spp 16%; Tenuicylindrus_belgicus 15% |
| Thalassiosira_levanderi | Centric_diatoms 64%; Chaetoceros_spp 23%; Thalassiosira_gravida 10% | Centric_diatoms 71%; Chaetoceros_spp 17%; Thalassiosira_gravida 8% | Centric_diatoms 90%; Chaetoceros_spp 5%; Scrippsiella_acuminata_like 4% | Centric_diatoms 65%; Chaetoceros_spp 22%; Thalassiosira_gravida 10% | Centric_diatoms 87%; Chaetoceros_spp 7%; Scrippsiella_acuminata_like 3% | Centric_diatoms 64%; Chaetoceros_spp 24%; Thalassiosira_gravida 8% | Centric_diatoms 60%; Chaetoceros_spp 27%; Thalassiosira_gravida 9% |

Other: {"residual_share_mean": {"V2": 0.0682, "LIB_R4": 0.0704, "F2": 0.0393}, "library_nan_rate": 0.0, "noise_gated_share": 0.0, "seconds": 575, "load_or_measure_failures_dropped": 0}
