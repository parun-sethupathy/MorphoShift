# Run 116: Phase F1 last-stage fine-tuning on the 42 training days

Pre-registered in `AMENDMENT.md` (7 December 2026) before the first backbone fit. 27,385 crops, 42 days, `GroupKFold(5)`; intervals are paired day-clustered bootstrap (2,000 draws). **Verdict under the pre-registered rule: no F1 model.**

## Checks before any F1 number
- Run 115 baseline predictions reloaded: LIB-R4 v2 91.52, image-only 95.88 (targets 91.52 and 95.88).
- Sanity step (glass-box backbone, outer fold 0, 9944 held-out crops): training loss 0.26513 (epoch 1) to 0.16911 (epoch 3); held-out standardised concept MSE 0.1914 against 0.20164 for the frozen backbone's run 094 estimators (ratio 0.9492, limit 1.10). Passed: True.

## Training curves (mean loss per epoch)

| Backbone | Epoch 1 | Epoch 2 | Epoch 3 | Fit crops | Minutes |
|---|---|---|---|---|---|
| glass_0 | 0.26513 | 0.19422 | 0.16911 | 17441 | 10 |
| glass_1 | 0.25399 | 0.18368 | 0.159 | 19782 | 11 |
| glass_2 | 0.30026 | 0.2171 | 0.19022 | 17547 | 9 |
| twin_0 | 0.26553 | 0.06803 | 0.03993 | 17441 | 8 |
| twin_1 | 0.2454 | 0.06338 | 0.03662 | 19782 | 9 |
| twin_2 | 0.26464 | 0.0709 | 0.04477 | 17547 | 8 |

Glass-box backbones: MSE on standardised concepts. Twin backbones: cross-entropy.

## Macro-F1 by view (95% day interval)

| Model | clean | noise03 (harness) | noise03 (full pipeline) | defocus r=1 | motion 5 px |
|---|---|---|---|---|---|
| LIB-R4 v2 (baseline) | 91.52 [87.23, 92.22] | 90.06 [85.46, 90.76] | 85.54 [79.98, 87.01] | 90.71 [86.32, 91.43] | 90.12 [85.91, 90.69] |
| LIB-R4 v2 + F1 | 91.74 [87.39, 92.57] | 90.18 [85.28, 91.12] | 84.47 [78.40, 86.63] | 91.81 [87.76, 92.61] | 91.20 [86.86, 91.95] |
| Image-only (run 092 recipe) | 95.88 [93.09, 96.37] | n/a | 88.70 [82.25, 90.81] | 93.58 [89.53, 94.68] | 88.31 [83.82, 89.14] |
| Image-only twin (F1 backbone) | 96.38 [94.37, 96.82] | n/a | 89.89 [84.48, 91.66] | 94.89 [91.35, 95.77] | 94.08 [90.35, 94.85] |
| LIB-R4 v2 + F2 (run 115, descriptive) | 91.92 [88.11, 92.51] | 91.21 [87.08, 91.95] | 90.63 [86.19, 91.38] | 92.01 [87.86, 92.64] | 91.09 [87.38, 91.61] |
| Image-only F2 twin (run 115, descriptive) | 96.05 [93.83, 96.45] | n/a | 94.45 [91.48, 94.88] | 96.01 [93.33, 96.43] | 91.52 [87.75, 92.76] |

## Drop from clean (points, 95% interval)

| Model | noise03 (harness) | noise03 (full pipeline) | defocus r=1 | motion 5 px |
|---|---|---|---|---|
| LIB-R4 v2 (baseline) | 1.46 [0.60, 2.45] | 5.98 [3.93, 8.24] | 0.81 [0.17, 1.70] | 1.40 [0.89, 2.12] |
| LIB-R4 v2 + F1 | 1.56 [0.46, 2.80] | 7.27 [4.71, 9.67] | -0.07 [-0.82, 0.47] | 0.54 [-0.10, 1.16] |
| Image-only (run 092 recipe) | n/a | 7.18 [5.05, 11.07] | 2.30 [0.94, 5.07] | 7.57 [6.74, 10.21] |
| Image-only twin (F1 backbone) | n/a | 6.49 [4.82, 10.16] | 1.49 [0.59, 3.32] | 2.30 [1.71, 4.20] |
| LIB-R4 v2 + F2 (run 115, descriptive) | 0.71 [0.13, 1.34] | 1.29 [0.97, 2.16] | -0.09 [-0.40, 0.35] | 0.83 [0.30, 1.52] |
| Image-only F2 twin (run 115, descriptive) | n/a | 1.60 [1.35, 2.57] | 0.04 [-0.27, 0.83] | 4.53 [3.32, 6.58] |

## Other metrics (clean view)

| Model | Accuracy | Balanced accuracy | ECE (15 bins) | Bray-Curtis | Mean residual share |
|---|---|---|---|---|---|
| LIB-R4 v2 (baseline) | 92.0 | 93.45 | 0.0063 | 0.0401 | 0.0655 |
| LIB-R4 v2 + F1 | 92.18 | 93.58 | 0.0061 | 0.0396 | 0.0927 |
| Image-only (run 092 recipe) | 96.52 | 96.59 | 0.0156 | 0.0126 | n/a |
| Image-only twin (F1 backbone) | 97.02 | 97.02 | 0.0132 | 0.0106 | n/a |
| LIB-R4 v2 + F2 (run 115, descriptive) | 91.97 | 93.92 | 0.0071 | 0.0479 | 0.0424 |
| Image-only F2 twin (run 115, descriptive) | 96.68 | 96.83 | 0.0145 | 0.0133 | n/a |

Every metric for every view, and per-class F1, are in `metrics.json`.

## Paired differences, F1 minus baseline (macro-F1 points, 95% day interval)

| View | Glass-box (F1 - v2) | Twin (F1 backbone - frozen) | Glass-box gain minus twin gain |
|---|---|---|---|
| clean | +0.22 [-0.50, +0.96] | +0.50 [-0.10, +1.50] | -0.28 [-1.69, +0.74] |
| noise03 (full pipeline) | -1.07 [-2.81, +1.02] | +1.19 [-0.52, +3.51] | -2.26 [-4.84, +0.28] |
| defocus r=1 | +1.10 [+0.18, +2.51] | +1.31 [-0.21, +4.07] | -0.21 [-2.53, +1.54] |
| motion 5 px | +1.08 [+0.10, +2.07] | +5.77 [+4.67, +8.17] | -4.69 [-7.28, -3.35] |
| noise03 (harness) | +0.12 [-0.74, +0.98] | n/a | n/a |

Gap to the image-only model (glass-box minus image-only, same backbone treatment):

| View | Baseline gap | F1 gap |
|---|---|---|
| clean | -4.36 [-6.41, -3.60] | -4.64 [-7.34, -3.53] |
| noise03 (full pipeline) | -3.16 [-5.85, -0.29] | -5.42 [-8.32, -2.11] |
| defocus r=1 | -2.87 [-4.81, -1.08] | -3.08 [-5.28, -1.76] |
| motion 5 px | +1.81 [+0.10, +4.05] | -2.88 [-5.07, -1.49] |

## Change of the drop, F1 minus baseline (negative means F1 is more robust)

| View | F1 drop | v2 drop | Change [95%] |
|---|---|---|---|
| harness_noise03 | 1.56 | 1.46 | +0.10 [-0.48, +0.60] |
| full_noise03 | 7.27 | 5.98 | +1.29 [-0.72, +2.93] |
| defocus | -0.07 | 0.81 | -0.88 [-2.01, -0.30] |
| motion | 0.54 | 1.40 | -0.86 [-1.68, -0.21] |

## Descriptive only: F1 minus F2 (run 115); no selection between them

| View | Glass-box F1 - F2 | Twin F1 - F2 |
|---|---|---|
| clean | -0.18 [-1.37, +0.52] | +0.33 [-0.44, +1.02] |
| noise03 (harness) | -1.03 [-2.45, -0.33] | n/a |
| noise03 (full pipeline) | -6.16 [-8.49, -3.79] | -4.56 [-7.60, -2.79] |
| defocus r=1 | -0.20 [-1.22, +0.53] | -1.12 [-2.51, -0.25] |
| motion 5 px | +0.11 [-0.99, +0.79] | +2.56 [+1.25, +3.95] |

## Adoption check (pre-registered, item by item)

| Item | Result | Pass |
|---|---|---|
| 1_clean_within_0.5_of_baseline_or_above | {"diff_pp": 0.22, "interval": [-0.5, 0.96]} | True |
| 2a_harness_noise03_drop_not_larger | {"f1": 1.56, "baseline": 1.46, "limit_1.46": 1.46} | False |
| 2b_full_pipeline_noise03_drop_not_larger | {"f1": 7.27, "baseline": 5.98} | False |
| 3a_terms_at_most_53_every_fold | {"terms_by_fold": [53, 53, 53, 53, 53]} | True |
| 3b_zero_non_monotonic_declared_curves | {"count": 0, "of": 50} | True |
| 3c_mean_residual_share_at_most_0.0655 | {"f1": 0.0927, "baseline": 0.0655} | False |

Switch threshold (+1.0 with the lower bound above 0): False.

Configurations tried: {'f1_glass_box': 1, 'f1_twin': 1, 'baseline_v2': 1, 'baseline_image_only': 1}. No search, no second configuration.

## Reading
- **No F1 model.** F1 fails three of the six adoption items: the harness noise03 drop (1.56 against the 1.46 limit), the full-pipeline noise03 drop (7.27 against 5.98) and the residual share (0.0927 against 0.0655). Clean macro-F1 is within the margin (+0.22 [-0.50, +0.96]), and it holds 53 terms with no non-monotonic declared curve. Nothing is retried.
- Fine-tuning on concepts did what it was asked on clean crops: the held-out concept error fell (sanity ratio 0.95, all three training curves fell). That did not turn into classification gain, and the head leaned more on the unnamed residual (share up by about 40 percent), which is the wrong direction for a glass-box model. The backbone became more sensitive to full-pipeline noise (drop +1.29 [-0.72, +2.93]) while defocus and motion drops shrank.
- **The image-only twin profits more from the same fine-tuning.** Its motion drop falls from 7.57 to 2.30, and the glass-box gain minus the twin gain is negative on every view, with -4.69 [-7.28, -3.35] under motion. As with F2, the one stress condition where LIB-R4 v2 led the image-only head (motion, +1.81) turns into a deficit (-2.88), and the clean gap stays at about 4.5 points.
- Descriptively, F2 (run 115) is far more robust to noise than F1 (full-pipeline noise03 -6.16 for F1 against F2) and equal on clean crops. Nothing is selected between them here; F2 remains the only Phase F candidate that passed its rule.

## Limits
- Development evidence on the 42 training days only; SYKE 2022 untouched.
- Absolute macro-F1 intervals sit mostly below the point estimate because a day resample can miss a class, which then scores 0. Paired differences share the draws and are less affected.
- Fold structure leak shared in kind with the baseline: a crop's features come from the backbone that held its day out, but the estimators and the 5-fold head of other folds are trained on features from backbones that saw that day.
- The harness noise03 view perturbs only the library. Noise03, defocus and motion were never trained in F1 (clean crops only).
