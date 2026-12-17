# Run 115: Phase F2 augmentation on the 42 training days

Pre-registered in `AMENDMENT.md` (6 December 2026) before any augmented view was computed for fitting. 27,385 crops, 42 days, `GroupKFold(5)`, intervals are paired day-clustered bootstrap (2,000 draws). **Verdict under the pre-registered rule: F2 passes the adoption rule (replacement candidate for SYKE).**

## Gate (recorded after the amendment)
LIB-R4 v2 reproduced 91.52 macro-F1 and harness noise03 drop 1.46 (targets 91.52 and 1.46); this run's matrices were array-identical to run 105's. Refit estimators reproduced run 094's cached clean estimates exactly. Encoder check against run 008 features: max abs difference 0.015625 (half precision rounding). One estimator refit took about 18 to 28 s (17,000 to 20,000 rows). Baseline image-only head: 95.88 clean, full-pipeline noise03 drop 7.18; baseline LIB-R4 v2 full-pipeline noise03 drop 5.98.

## Macro-F1 by view (95% day interval)

| Model | clean | noise03 (harness: library only) | noise03 (full pipeline) | defocus r=1 | motion 5 px |
|---|---|---|---|---|---|
| LIB-R4 v2 (baseline) | 91.52 [87.23, 92.22] | 90.06 [85.46, 90.76] | 85.54 [79.98, 87.01] | 90.71 [86.32, 91.43] | 90.12 [85.91, 90.69] |
| LIB-R4 v2 + F2 | 91.92 [88.11, 92.51] | 91.21 [87.08, 91.95] | 90.63 [86.19, 91.38] | 92.01 [87.86, 92.64] | 91.09 [87.38, 91.61] |
| Image-only (run 092 recipe, clean rows) | 95.88 [93.09, 96.37] | n/a | 88.70 [82.25, 90.81] | 93.58 [89.53, 94.68] | 88.31 [83.82, 89.14] |
| Image-only twin (F2 rows) | 96.05 [93.83, 96.45] | n/a | 94.45 [91.48, 94.88] | 96.01 [93.33, 96.43] | 91.52 [87.75, 92.76] |

## Drop from clean (points, 95% interval of the drop)

| Model | noise03 (harness: library only) | noise03 (full pipeline) | defocus r=1 | motion 5 px |
|---|---|---|---|---|
| LIB-R4 v2 (baseline) | 1.46 [0.60, 2.45] | 5.98 [3.93, 8.24] | 0.81 [0.17, 1.70] | 1.40 [0.89, 2.12] |
| LIB-R4 v2 + F2 | 0.71 [0.13, 1.34] | 1.29 [0.97, 2.16] | -0.09 [-0.40, 0.35] | 0.83 [0.30, 1.52] |
| Image-only (run 092 recipe, clean rows) | n/a | 7.18 [5.05, 11.07] | 2.30 [0.94, 5.07] | 7.57 [6.74, 10.21] |
| Image-only twin (F2 rows) | n/a | 1.60 [1.35, 2.57] | 0.04 [-0.27, 0.83] | 4.53 [3.32, 6.58] |

## Other metrics (clean view)

| Model | Accuracy | Balanced accuracy | ECE (15 bins) | Bray-Curtis | Mean residual share |
|---|---|---|---|---|---|
| LIB-R4 v2 (baseline) | 92.0 | 93.45 | 0.0063 | 0.0401 | 0.0655 |
| LIB-R4 v2 + F2 | 91.97 | 93.92 | 0.0071 | 0.0479 | 0.0424 |
| Image-only (run 092 recipe, clean rows) | 96.52 | 96.59 | 0.0156 | 0.0126 | n/a |
| Image-only twin (F2 rows) | 96.68 | 96.83 | 0.0145 | 0.0133 | n/a |

Accuracy, balanced accuracy, ECE and Bray-Curtis for every view, and per-class F1, are in `metrics.json`.

## Paired differences, F2 minus baseline (macro-F1 points, 95% day interval)

| View | Glass-box (F2 - v2) | Twin (F2 rows - clean rows) | Glass-box gain minus twin gain |
|---|---|---|---|
| clean | +0.40 [-0.03, +1.29] | +0.17 [-0.17, +0.95] | +0.23 [-0.36, +1.06] |
| noise03 (full pipeline) | +5.09 [+3.28, +6.99] | +5.75 [+3.53, +9.43] | -0.66 [-4.20, +1.46] |
| defocus r=1 | +1.30 [+0.59, +2.64] | +2.43 [+1.13, +5.11] | -1.13 [-3.35, +0.22] |
| motion 5 px | +0.97 [+0.33, +1.96] | +3.21 [+1.83, +5.95] | -2.24 [-4.82, -0.70] |
| noise03 (harness: library only) | +1.15 [+0.71, +2.28] | n/a | n/a |

Gap to the image-only model (glass-box minus image-only, same training rows): 

| View | Baseline gap | F2 gap |
|---|---|---|
| clean | -4.36 [-6.41, -3.60] | -4.13 [-6.07, -3.45] |
| noise03 (full pipeline) | -3.16 [-5.85, -0.29] | -3.82 [-5.75, -3.05] |
| defocus r=1 | -2.87 [-4.81, -1.08] | -4.00 [-5.94, -3.36] |
| motion 5 px | +1.81 [+0.10, +4.05] | -0.43 [-2.32, +0.85] |

## Change of the drop, F2 minus baseline (points; negative means F2 is more robust)

| View | F2 drop | v2 drop | Change [95%] |
|---|---|---|---|
| harness_noise03 | 0.71 | 1.46 | -0.75 [-1.45, -0.22] |
| full_noise03 | 1.29 | 5.98 | -4.69 [-6.52, -2.52] |
| defocus | -0.09 | 0.81 | -0.90 [-1.80, -0.09] |
| motion | 0.83 | 1.40 | -0.57 [-1.26, +0.06] |

## Adoption check (pre-registered, item by item)

| Item | Result | Pass |
|---|---|---|
| 1_clean_within_0.5_of_baseline_or_above | {"diff_pp": 0.4, "interval": [-0.03, 1.29]} | True |
| 2a_harness_noise03_drop_not_larger | {"f2": 0.71, "baseline": 1.46, "limit_1.46": 1.46} | True |
| 2b_full_pipeline_noise03_drop_not_larger | {"f2": 1.29, "baseline": 5.98} | True |
| 3a_terms_at_most_53_every_fold | {"terms_by_fold": [53, 53, 53, 53, 53]} | True |
| 3b_zero_non_monotonic_declared_curves | {"count": 0, "of": 50} | True |
| 3c_mean_residual_share_at_most_0.0655 | {"f2": 0.0424, "baseline": 0.0655} | True |

Switch threshold (+1.0 with the lower bound above 0): False.

Configurations tried: {'f2_glass_box': 1, 'f2_twin': 1, 'baseline_v2': 1, 'baseline_image_only': 1}. No search, no second configuration.

## Reading
- **F2 passes the pre-registered adoption rule** and is a replacement candidate for the one-shot SYKE 2022 pass. It does not reach the switch threshold: the clean gain is +0.40 with an interval reaching -0.03, so on clean crops F2 is equivalent to LIB-R4 v2, not better.
- The gain is robustness. The full-pipeline noise03 drop falls from 5.98 to 1.29 points, and the drops under defocus and motion also shrink. The residual share falls from 0.0655 to 0.0424, so the glass-box part carries more of each decision. Bray-Curtis (0.040 to 0.048) and ECE (0.0063 to 0.0071) are slightly worse.
- **The image-only twin gains as much or more from the same views.** The glass-box gain minus the twin gain is negative on every degraded view, and under motion (the untrained degradation) the difference, -2.24, excludes zero. Before F2, LIB-R4 v2 was ahead of the image-only head under motion (+1.81); after F2 on both, it is behind (-0.43). The one stress condition where the glass-box model led disappears once the comparator gets the same augmentation. The clean gap to image-only is unchanged at about 4 points.

## Limits
- Absolute macro-F1 intervals sit mostly below the point estimate because a day resample can miss a class, which then scores 0. Paired differences share the draws and are less affected.
- Development evidence on the 42 training days only; no held-out confirmation. SYKE 2022 is untouched.
- The harness noise03 view perturbs only the library (runs 105 and 106); the full-pipeline view is the realistic one and the only one the image-only models can be scored on.
- Motion blur was not trained. Noise03 (SD 0.03) and defocus (r=1) lie inside the training ranges, so they are in-family checks.
- Estimator leak shared by baseline and F2: Ridge and PCA are fitted on estimates whose estimators saw the held-out days (identical in both arms).
- The baseline LIB-R4 v2 uses run 094's cached estimates for the clean view (identical to refit) and refit estimators for the other views.
