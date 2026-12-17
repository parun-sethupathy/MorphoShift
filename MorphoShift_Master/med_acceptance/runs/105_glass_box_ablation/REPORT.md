# Run 105: glass-box ablation G1-G9 (phase B2, training days only)

Exploratory. Items, settings and keep rules were declared in `AMENDMENT.md` before any number. 27,385 crops, 42 days, `GroupKFold(5)`. Intervals: day-clustered bootstrap, 2,000 draws, seed 42. The claim concerns a glass-box decision: the Swin-T estimator and the residual stay opaque.

**Outcome: the combination is NOT adopted; LIB-R4 stays the model.**

Baseline gate: 91.44 (expected 91.44), prediction agreement with run 103 `base` 1.0.

## Summary, including the negative results

- The combination (G1, G3 s3, G4, G8) kept accuracy and is smoother with no non-monotonic declared curves, but its noise03 drop grew from 1.62 to 2.48, so it fails the declared rule. No subset was retried.
- G2: no pruned model came within 0.5 macro-F1; even 30 terms lost about 1.1. A decision still needs a median of 30 of the 53 terms to reach 90%, and no kept item shortened that by more than one term.
- G3: s3 smoothed the curves strongly, but its own noise03 drop is 2.19 against 1.62; s1 and s2 did not smooth enough on both scores.
- G1 cost 0.12 macro-F1 (interval just excluding a gain) to make all 50 declared curves monotone.
- G5: no NAM form reached the +1.0 head rule; the monotone and 20-term forms fell below the plain NA2M.
- G6: every five-class points scorecard was well below the full model (13 to 54 F1 points).
- G8: only FeretDiameter reached abs r 0.9 (with `qc_log_major_px`); the other 15 inputs stay estimated. The saliency check is mixed: Grad-CAM mass sits inside the mask above chance, gradient x input below it.
- G9: no residual component correlates with any measurement above abs r 0.17; the names rest on montages and one component is left effectively unnamed.

## Accuracy configurations

| Config | CV macro-F1 | Acc. | Δ vs base [95%] | noise03 F1 | Drop | Residual share | Terms | Terms for 90% (margin) | Roughness bins / grid | Declared curves non-monotonic |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline LIB-R4 | 91.44 | 91.96 | — | 89.82 | 1.62 | 7.3% | 53 | 30 (31) | 12 / 13 | 43/50 |
| G1 monotone (post-processed) | 91.32 | 91.79 | -0.12 [-0.25, -0.00] | 89.72 | 1.6 | 7.3% | 53 | 30 (31) | 12 / 13 | 0/50 |
| G2 ranked top 10 | 85.68 | 85.48 | -5.76 [-9.12, -4.61] | 84.82 | 0.86 | 0.0% | 10 | 7 (7) | 19 / 18.5 | 31/34 |
| G2 ranked top 15 | 86.94 | 86.93 | -4.50 [-7.27, -3.53] | 86.2 | 0.74 | 1.1% | 15 | 10 (10) | 16.4 / 18.1 | 33/37 |
| G2 ranked top 20 | 88.43 | 88.68 | -3.01 [-5.02, -2.46] | 87.4 | 1.03 | 4.3% | 20 | 13 (13) | 15.5 / 16.8 | 34/39 |
| G2 ranked top 30 | 90.34 | 90.79 | -1.09 [-2.34, -0.86] | 88.84 | 1.5 | 6.2% | 30 | 18 (19) | 14.8 / 15.5 | 42/48 |
| G2 L1 10 | 85.67 | 85.52 | -5.77 [-9.23, -4.59] | 84.51 | 1.16 | 0.0% | 10 | 7 (7) | 18.2 / 17.9 | 27/30 |
| G2 L1 15 | 87.26 | 87.42 | -4.18 [-6.76, -3.46] | 86.61 | 0.65 | 3.2% | 15 | 10 (10) | 15.8 / 15.8 | 30/34 |
| G2 L1 20 | 88.73 | 89.07 | -2.71 [-4.76, -2.23] | 87.83 | 0.9 | 6.2% | 20 | 12 (13) | 16.2 / 16.3 | 32/36 |
| G2 L1 30 | 90.34 | 90.66 | -1.10 [-2.50, -0.76] | 89.69 | 0.65 | 6.8% | 30 | 18 (19) | 14.5 / 15.2 | 36/40 |
| G3 s1 | 91.4 | 91.92 | -0.03 [-0.31, +0.23] | 90.04 | 1.36 | 7.3% | 53 | 30 (31) | 13.1 / 13.9 | 40/50 |
| G3 s2 | 91.42 | 91.84 | -0.01 [-0.34, +0.38] | 90.03 | 1.39 | 7.3% | 53 | 30 (31) | 12.4 / 21.4 | 35/50 |
| G3 s3 | 91.64 | 92.03 | +0.21 [-0.14, +0.80] | 89.45 | 2.19 | 6.9% | 53 | 31 (32) | 0.383 / 1.69 | 40/50 |
| G4 allowed pairs | 91.43 | 91.94 | -0.01 [-0.16, +0.11] | 89.84 | 1.59 | 7.0% | 53 | 30 (30) | 12 / 13 | 43/50 |
| G5 NA2M reference | 91.85 | 92.58 | +0.42 [-0.04, +1.05] | 89.58 | 2.27 | 11.3% | 60 | 30 (31) | — | — |
| G5 NA2M + G1 | 91.36 | 91.66 | -0.08 [-0.69, +0.54] | 88.98 | 2.38 | 11.3% | 60 | 30 (31) | — | 0 on the declared pairs by construction |
| G5 NA2M top-20 terms | 89.19 | 89.65 | -2.25 [-4.10, -1.69] | 88.07 | 1.12 | 5.3% | 20 | 12 (12) | — | — |
| G8 swap | 91.58 | 92.12 | +0.15 [-0.23, +0.55] | 90.13 | 1.45 | 6.8% | 53 | 29 (30) | 12.5 / 12.9 | 44/50 |
| combination | 91.48 | 91.86 | +0.05 [-0.42, +0.61] | 89.0 | 2.48 | 5.5% | 53 | 31 (32) | 0.383 / 1.68 | 0/50 |

![F1 against terms](f1_vs_terms.png)

NAM roughness and monotonicity are not scored on the EBM bin scales, so they are left blank.

## Keep rules

| Item | Rule | Result | Kept |
|---|---|---|---|
| G1 monotone | loss <= 0.3 and fewer non-monotonic curves | -0.12; non-monotonic 43 -> 0 of 50 | True |
| G2 pruning | smallest model within 0.5 has >= 30% fewer terms | within 0.5: none; picked None | False |
| G3 smoothing | loss <= 0.3 and both roughness scores >= 30% lower | s1: -0.03, roughness cut -9% / -7%; s2: -0.01, roughness cut -4% / -64%; s3: +0.21, roughness cut 97% / 87% | True |
| G4 allowed pairs | within 0.3 of automatic pairs | -0.01 | True |
| G8 swap | >= 1 input replaced, loss <= 0.3 | 1 replaced, +0.15 | True |
| G5 NAM | head switch only at >= +1.0 | nam +0.42, nam_g1 -0.08, nam_top20 -2.25 | False |

Run 104 NA2M reproduced here: 91.85 (run 104 91.85, prediction agreement 1.0000).

Pairs chosen per fold (automatic vs allowed):

- fold 0: FeretDiameter & sym_mirror_best_angle; texture_entropy & skel_width_cv; grid_edge_alignment & grid_repetition_strength  **vs**  texture_entropy & skel_width_cv; grid_edge_alignment & grid_repetition_strength; grid_repetition_strength & efd_h5
- fold 1: texture_entropy & residual_3; grid_edge_density & grid_repetition_strength; grid_edge_alignment & grid_repetition_strength  **vs**  grid_edge_density & grid_repetition_strength; grid_edge_alignment & grid_repetition_strength; grid_repetition_strength & efd_h4
- fold 2: MinorAxisLength & efd_entropy; grid_edge_alignment & grid_repetition_strength; efd_h2 & efd_h7  **vs**  Area & efd_entropy; MinorAxisLength & efd_entropy; grid_edge_alignment & grid_repetition_strength
- fold 3: FeretDiameter & residual_3; texture_average_gray_level & gray_level_skew; grid_edge_alignment & grid_repetition_strength  **vs**  Area & efd_h7; MinorAxisLength & efd_entropy; grid_edge_alignment & grid_repetition_strength
- fold 4: FeretDiameter & sym_mirror_best_angle; MinorAxisLength & efd_entropy; grid_edge_alignment & grid_repetition_strength  **vs**  MinorAxisLength & efd_entropy; grid_edge_alignment & grid_repetition_strength; grid_repetition_strength & efd_h4

## Combination and decision

Kept items: G1, G3, G4, G8. Combined model (`combo`): CV macro-F1 91.48 (+0.05 [-0.42, +0.61]), noise03 drop 2.48 (baseline 1.62), 53 terms (baseline 53), median terms for 90% 31 (baseline 30), residual share 5.5% (baseline 7.3%).

- Within 0.5 of the baseline: **True**
- noise03 drop no worse: **False**
- More readable: **True** ({'fewer_terms': False, 'smoother': True, 'fewer_non_monotonic_declared_curves': True, 'fewer_estimated_inputs': True, 'estimated_inputs': 15})

**Combination adopted: False.**

## G6. Points scorecard (figure only, `work/g6_scorecard.png`)

| Class (one-vs-rest) | Scorecard CV F1 | Full model CV F1 | Gap | Conditions |
|---|---|---|---|---|
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 28.3 | 55.75 | -27.45 | 5 |
| Chaetoceros_spp | 75.67 | 90.82 | -15.15 | 4 |
| Leptocylindrus_spp | 51.2 | 89.74 | -38.54 | 6 |
| Thalassiosira_gravida | 39.73 | 93.7 | -53.97 | 7 |
| Tenuicylindrus_belgicus | 82.74 | 95.85 | -13.11 | 3 |

## G7. Nearest real training crop (display only, `work/g7_examples.png`)

| Measure | Overall | Mean over classes |
|---|---|---|
| top1_same_label | 84.95% | 82.17% |
| top5_any_same_label | 94.56% | 92.77% |
| top5_same_label_share | 81.1% | 77.82% |

Lowest top-1 classes: Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus 38.04%, Proboscia_spp._Rhizosolenia_spp 55.97%, Thalassionema_spp 75.96%.

## G8. Estimated inputs against direct measurements

102 candidate measurements.

| Estimated input | Best measurement | r with estimate | r with recorded | estimate vs recorded r | >= 0.9 |
|---|---|---|---|---|---|
| Area | eq_area | 0.7373 | 0.7261 | 0.9537 | False |
| Eccentricity | eq_eccentricity | 0.8747 | 0.8308 | 0.9003 | False |
| Solidity | eq_mirror_mismatch | -0.8038 | -0.7737 | 0.9322 | False |
| numBlobs | rob_skel_end_pts | 0.6759 | 0.576 | 0.7976 | False |
| FeretDiameter | qc_log_major_px | 0.9416 | 0.9156 | 0.9645 | True |
| MinorAxisLength | eq_minor_axis | 0.7446 | 0.7319 | 0.9513 | False |
| Extent | eq_extent | 0.8259 | 0.7899 | 0.9341 | False |
| Area_over_PerimeterSquared | eq_area_over_perim2 | 0.8293 | 0.7935 | 0.9499 | False |
| texture_entropy | qc_thr | 0.6125 | 0.6577 | 0.9446 | False |
| texture_average_contrast | qc_area_frac_crop | -0.7246 | -0.6915 | 0.9225 | False |
| texture_average_gray_level | eq_grey_skew | -0.6614 | -0.6957 | 0.899 | False |
| mirror_asymmetry_over_span | eq_mirror_mismatch | 0.7702 | 0.6385 | 0.7379 | False |
| half_turn_asymmetry_over_span | eq_half_turn_mismatch | 0.6066 | 0.5632 | 0.8476 | False |
| quarter_turn_asymmetry_over_span | contrast_quarter_turn_difference | 0.7608 | 0.6236 | 0.7979 | False |
| gray_level_skew | eq_grey_skew | 0.7204 | 0.7231 | 0.8326 | False |
| estimated_biovolume | tex_cor_d4 | 0.5075 | 0.3861 | 0.7816 | False |

Swapped: FeretDiameter -> qc_log_major_px.

Saliency sanity check (500 of 500 crops; not an interpretability claim). The mask covers 8.1% of the input on average. Grad-CAM mass inside it: mean 23.2% (median ratio to area 3.004, above chance on 100% of crops). With the mask dilated by 16 px (21.0% of the input): 41.3%. Gradient x input: 3.6% inside (ratio 0.414), 15.1% dilated.

## G9. Residual components (names are analyst-proposed)

| PC | Analyst-proposed name | Strongest correlations (Pearson) | Confidence note |
|---|---|---|---|
| residual_0 | separated cells strung along a thread (high) against close-up short chains with setae (low) | log_crop_height -0.13, set_angle_mean -0.12, qc_touches_border -0.10, set_thin_count +0.08 | analyst-proposed, low to moderate confidence: high end is 17/25 Thalassiosira gravida; low end is 18/25 Chaetoceros spp, mixed with Thalassionema and Rhizosolenia-type crops; no measurement above abs r 0.13 |
| residual_1 | no clear single trait; bright-centred or ringed cells appear more at the high end | tex_cor_d1 +0.08, eq_grey_mean +0.08, eq_grey_std +0.07, tex_ring_low +0.06 | analyst-proposed, very low confidence: both ends mix several classes; no measurement above abs r 0.09. Treat as unnamed |
| residual_2 | long straight chain with hair-fine setae (high) against flared colony of triangular cells with stout spines (low) | tex_cor_d1 -0.17, tex_cor_d4 -0.16, tex_con_d1 +0.13, set_thin_count +0.11 | analyst-proposed, moderate confidence: high end 20/25 Chaetoceros spp, low end 20/25 Asterionellopsis; no measurement above abs r 0.17 |
| residual_3 | needle-like, very elongated crop (high) against broad-celled chain with setae (low) | eq_feret +0.12, eq_area +0.10, grid_edge_density +0.01, eq_ellipsoid_volume +0.10 | analyst-proposed, moderate confidence: high end 21/25 Proboscia/Rhizosolenia, low end 19/25 Chaetoceros spp; no measurement above abs r 0.13 |

Residual variance explained by PCs 0-3: [0.0901, 0.0522, 0.0449, 0.0391]. Montages: `work/g9_pc<k>_high.png` and `_low.png`.

## Limits

- Training-day CV only. Keep rules were applied on the folds that report the results, so any kept item carries selection optimism. Nothing is confirmed on held-out data; no development crop was scored.
- noise03 perturbs the measurement library (and swapped-in measurements) only; Swin features, estimates and the direct inputs stay clean. For G8 this charges the swap with noise the estimates are spared.
- A swapped measurement replaces recorded-value correction for that input: it cannot be intervened on with the instrument value.
- The terms-for-90% measure uses the predicted class's contributions; the margin version is in brackets.
