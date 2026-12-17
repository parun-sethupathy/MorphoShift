# Run 130: chain and setae measurements (selected after seeing results; pool reused)

Gate: families kept path, curvature, setae. The medial path follows the chain or colony in 28 of 30 crops; the two wanderings are compact Chaetoceros spp. crops where it cuts across a blob. Setae: faint setae of short Chaetoceros spp. chains are missed in 7 of 10 crops (setae_n 0 although thin lines are visible); one C. curvisetus crop with separated cells marks fragments near the cells. Spines of Asterionellopsis and setae of C. curvisetus are found. 8 of 30 is under the threshold of 10, so all three families are kept; the low sensitivity to faint setae is a stated weakness.

## Scores (run 121 seed-42 folds, pooled out of fold)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| v3 | 93.80 | 94.82 |
| v3.2 | 94.47 | 95.36 |
| G2 | 92.30 | 93.02 |
| G2+layer | 92.88 | 93.57 |
| G3 | 92.92 | 93.59 |
| G3+layer | 93.68 | 94.25 |
| A11 | 94.24 | 95.16 |

## Comparisons (paired day-block bootstrap, 2,000 draws, seed 42)

| Comparison | Difference | 95% interval | Fixes | Breaks |
|---|---|---|---|---|
| G3 - G2 | +0.62 | 0.43 to 1.05 | 584 | 371 |
| G3+layer - G2+layer | +0.80 | 0.22 to 1.38 | 552 | 301 |
| G3+layer - v3.2 | -0.78 | -1.25 to -0.19 | 596 | 1,008 |
| G3 - v3 | -0.87 | -1.38 to -0.13 | 772 | 1,227 |
| A11 - v3 | +0.44 | 0.13 to 0.81 | 446 | 320 |

Share of the residual's contribution recovered, (G3 - G2) / (v3 - G2): 41.7%.

End-to-end rule (lower bound of G3+layer - v3.2 above -1.0): lower bound -1.25, **fails**.

## A11 against v3 (run 121 §5): **not adopted** (seed 44 not run (futility stop, Addendum J): fails 5_noise03_drop_rise_le_0.50)

| Rule | Outcome |
|---|---|
| 1_seed42_gain_ge_0.30 | pass |
| 2_seed44_gain_gt_0 | not run |
| 3_seed42_lower_bound_gt_-0.25 | pass |
| 4_fixes_gt_breaks_seed42 | pass |
| 5_noise03_drop_rise_le_0.50 | **fail** |
| 6_residual_share_le_10pct | pass |

Seed-42 gain +0.44 (0.13 to 0.81); noise03 drop rise +0.68; residual share 6.29%.

## Per-class F1

| Class | v3 | v3.2 | G2 | G2+layer | G3 | G3+layer | A11 |
|---|---|---|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | 98.75 | 98.77 | 95.06 | 94.89 | 95.08 | 95.26 | 98.55 |
| Centric_diatoms | 93.32 | 94.76 | 91.34 | 91.74 | 92.33 | 93.95 | 94.15 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 66.10 | 63.84 | 59.30 | 56.74 | 61.56 | 59.16 | 68.35 |
| Chaetoceros_spp | 94.56 | 94.61 | 92.59 | 92.79 | 93.04 | 93.24 | 94.91 |
| Cryptophyceae | 97.62 | 97.36 | 97.98 | 97.39 | 98.09 | 97.91 | 97.49 |
| Haslea_silbo | 99.69 | 99.75 | 99.52 | 99.72 | 99.47 | 99.75 | 99.72 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 97.27 | 97.66 | 95.20 | 96.06 | 96.38 | 96.93 | 97.34 |
| Leptocylindrus_spp | 93.37 | 95.78 | 91.47 | 94.22 | 92.20 | 94.61 | 93.81 |
| Proboscia_spp._Rhizosolenia_spp | 91.59 | 94.67 | 90.95 | 95.82 | 91.50 | 95.67 | 91.95 |
| Prorocentrum_redfieldii | 99.25 | 99.66 | 99.59 | 99.73 | 99.45 | 99.76 | 99.25 |
| Pyramimonas_spp | 90.71 | 91.98 | 91.43 | 92.53 | 90.88 | 93.21 | 91.82 |
| Scrippsiella_acuminata_like | 93.74 | 96.40 | 93.08 | 95.16 | 94.34 | 95.33 | 94.14 |
| Tenuicylindrus_belgicus | 96.37 | 98.65 | 96.31 | 98.56 | 96.86 | 98.34 | 97.05 |
| Thalassionema_spp | 98.51 | 98.85 | 97.99 | 97.66 | 98.47 | 98.76 | 98.85 |
| Thalassiosira_gravida | 96.08 | 94.26 | 92.68 | 90.19 | 94.20 | 93.35 | 96.21 |

## Spearman ρ of each measurement with run 129's residual components

| Measurement | residual_0 | residual_1 | residual_2 | residual_3 |
|---|---|---|---|---|
| mp_iprof_acf_peak | -0.018 | +0.029 | -0.028 | -0.011 |
| mp_iprof_period_rel | -0.028 | -0.004 | -0.046 | -0.015 |
| mp_wprof_acf_peak | +0.002 | -0.018 | -0.029 | -0.023 |
| mp_cells_est | -0.020 | +0.043 | -0.011 | +0.009 |
| curv_total_abs | +0.003 | +0.007 | +0.038 | -0.023 |
| curv_sign_consistency | -0.046 | +0.035 | -0.012 | +0.023 |
| curv_radius_rel | +0.071 | -0.038 | -0.004 | +0.002 |
| setae_len_rel | +0.003 | -0.038 | +0.025 | -0.237 |
| setae_n | +0.019 | -0.029 | +0.054 | -0.218 |
| setae_mean_len_rel | -0.024 | -0.030 | -0.005 | -0.214 |
| setae_straightness | -0.004 | +0.015 | -0.002 | +0.024 |
| setae_angle_to_axis | -0.083 | -0.044 | +0.089 | -0.081 |

## Limits

- Every model here is selected after seeing results; pool reused; G3 on one split seed.
- New columns enter as main effects only (group outside run 105's allowed pairs).
- No reserved crop was read.
