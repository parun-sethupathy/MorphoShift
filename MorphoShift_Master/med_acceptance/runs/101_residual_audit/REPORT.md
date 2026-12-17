# Run 101: residual audit of the frozen LIB-R4

Exploratory, development-only. Nothing here is confirmatory. Rules and metrics were fixed in `AMENDMENT.md` before computing,
except Addendum 1, which is post hoc and labelled below. The frozen LIB-R4 is unchanged and stays the model of record. The
spent reserved test, the sealed reserve and SYKE 2022 were not read. Development gate: LIB-R4, LIB-R4 intervened, LIB-R0,
REF044, IMG090 and IMG092 reproduce the saved predictions for all 9,598 crops.

## Summary

| Question | Result | Pre-declared rule |
|---|---|---|
| Is the residual a minor channel? | mean share 7.1%; 5.06% / 5.39% of decisions change | met |
| Do decisions run through named inputs? | C− -65.61 pp; R− -4.20 pp | met (R− interval reaches past 5 pp) |
| Is uncertainty-ordered intervention better than random? | AUC 92.777 vs 92.693 | met, by a negligible margin |
| Does the residual carry label information beyond named inputs? | declared estimator diverged; stabilised (post hoc) 0.01665 nats [0.0059, 0.03206] | declared: not interpretable; post hoc: yes, small |
| Do named inputs leak into the residual? | 7 of 46 inputs with R² ≥ 0.10, max 0.154 | leakage flagged |
| Sufficiency (true vs shuffled PCs) | dev +4.20 [+3.87, +6.46]; train CV +1.00 [+0.37, +1.47] | met |
| Localisation | Spearman 0.938 and 0.968 | met |

## 1. Per-decision residual share (development, 9,598 crops)

| mean | 5th | 50th | 95th | 99th | max | crops above 10% |
|---|---|---|---|---|---|---|
| 7.1% | 3.4% | 6.5% | 12.6% | 15.5% | 22.5% | 15.2% |

Residual-decisive rate: 5.06% when every residual term is removed (macro-F1 89.87 against 91.47), 5.39% when the 4 PCs are set to their training mean. The average is small, but about one crop in seven has a share above 10%.

| Class | share (true class) | share (predicted class) | decisions changed, terms removed (%) |
|---|---|---|---|
| Asterionellopsis_cf._glacialis | 7.7% | 7.7% | 5.98 |
| Centric_diatoms | 4.5% | 4.5% | 3.37 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | 7.7% | 7.9% | 8.26 |
| Chaetoceros_spp | 8.8% | 8.9% | 9.47 |
| Cryptophyceae | 6.1% | 6.1% | 0.23 |
| Haslea_silbo | 5.1% | 5.1% | 0.0 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | 7.3% | 7.3% | 1.55 |
| Leptocylindrus_spp | 6.0% | 6.1% | 6.87 |
| Proboscia_spp._Rhizosolenia_spp | 7.3% | 7.3% | 6.21 |
| Prorocentrum_redfieldii | 6.4% | 6.5% | 0.0 |
| Pyramimonas_spp | 6.2% | 6.2% | 4.35 |
| Scrippsiella_acuminata_like | 4.8% | 4.8% | 0.56 |
| Tenuicylindrus_belgicus | 6.0% | 5.9% | 2.26 |
| Thalassionema_spp | 6.5% | 6.6% | 1.29 |
| Thalassiosira_gravida | 7.4% | 7.4% | 1.3 |

## 2. Intervention triplet (frozen LIB-R4: macro-F1 91.47, accuracy 92.37)

| Variant | macro-F1 | Δ macro-F1, pp [95% day-clustered] | Δ accuracy, pp | fixes | breaks |
|---|---|---|---|---|---|
| C+ recorded values for the 16 estimated inputs | 93.52 | +2.05 [+0.51, +4.54] | +1.27 | 277 | 155 |
| C− class-mean vector of a wrong class | 25.86 | -65.61 [-69.43, -61.99] | -53.55 | 241 | 5381 |
| R− residual PCs shuffled across crops | 87.27 | -4.20 [-6.46, -3.87] | -5.11 | 130 | 620 |
| R0 residual PCs at training mean | 89.49 | -1.98 [-3.27, -1.41] | -3.04 | 82 | 374 |

C+ reproduces run 096: +2.05 pp here against +2.05 pp (within ±0.05). Replacing the 16 estimated inputs (of 46 named) with another class's values destroys the decision; shuffling the residual costs a few points. R− is worse than R0, because a wrong residual misleads more than a missing one.

### Intervention curve (correct the k most uncertain of the 16 concepts)

| order | k=0 | k=2 | k=4 | k=6 | k=8 | k=10 | k=12 | k=14 | k=16 | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| uncertainty | 91.47 | 92.04 | 92.4 | 92.79 | 92.82 | 93.09 | 93.16 | 93.42 | 93.52 | 92.777 |
| random | 91.47 | 91.77 | 92.05 | 92.46 | 92.83 | 93.17 | 93.25 | 93.52 | 93.52 | 92.693 |

The uncertainty order beats the random order by 0.084 AUC points. This meets the rule as written, but there is one random seed and no interval, and random is ahead at some k. Do not claim that seed disagreement is a useful guide for which concept to correct.

## 3. Conditional information test (27,385 training crops, 42 days, grouped 5-fold)

| classifier | NLL named (46) | NLL named + residual (50) | Δ nats per crop | 95% day-clustered | valid in all folds |
|---|---|---|---|---|---|
| declared | 2.93391 | 1.5092 | 1.42471 | [0.01551, 3.336] | no |
| stabilised (Addendum 1, post hoc) | 0.23991 | 0.22326 | 0.01665 | [0.0059, 0.03206] | yes |

| fold | prior-only NLL | declared named | declared named+res | stabilised named | stabilised named+res | stabilised Δ |
|---|---|---|---|---|---|---|
| 1 | 2.92051 | 0.3057 | 0.28979 | 0.25299 | 0.24588 | 0.00712 |
| 2 | 2.50512 | 0.19815 | 0.18365 | 0.18228 | 0.16663 | 0.01565 |
| 3 | 2.21632 | 0.11354 | 0.10929 | 0.11574 | 0.10954 | 0.0062 |
| 4 | 3.39293 | 7.09811 | 2.53672 | 0.38633 | 0.34923 | 0.03711 |
| 5 | 2.85957 | 6.94795 | 4.42201 | 0.26217 | 0.24501 | 0.01716 |

The classifier declared in the amendment (default `HistGradientBoostingClassifier`) diverged during boosting in folds 4 and 5. Its pooled named-input loss (2.93391) is worse than guessing from class frequencies, so its ΔNLL of 1.42471 nats is not an information estimate. Under the one stabilised setting (`learning_rate=0.05, l2_regularization=1.0`), fixed in Addendum 1 before it was run, all folds pass the validity check and the residual lowers the loss by 0.01665 nats per crop (0.02402 bits), positive in every fold. That is about 7% of the loss left after the named inputs. The estimate depends on this classifier and is post hoc.

Held-out accuracy per fold, stabilised classifier:

| fold | named (46) | named + residual (50) |
|---|---|---|
| 1 | 92.09 | 92.6 |
| 2 | 94.03 | 94.36 |
| 3 | 96.0 | 96.42 |
| 4 | 90.3 | 91.01 |
| 5 | 92.18 | 92.85 |

### Leakage probe (cross-fitted R² of each named input from the 4 PCs)

| input (top 10) | nonlinear R² | linear R² |
|---|---|---|
| skel_end_pts | 0.154 | -0.025 |
| contrast_horizontal_reflection_difference | 0.1278 | -0.025 |
| numBlobs | 0.1199 | -0.0249 |
| contrast_vertical_reflection_difference | 0.1183 | -0.0332 |
| skel_branch_pts | 0.1109 | -0.0193 |
| mirror_asymmetry_over_span | 0.1099 | -0.0477 |
| grid_edge_alignment | 0.1096 | -0.0443 |
| chain_wprof_acf_peak | 0.0883 | -0.0316 |
| grid_edge_density | 0.0796 | -0.0378 |
| sym_rot_best_iou | 0.076 | -0.0348 |

7 inputs reach the 0.10 flag (max 0.154, skel_end_pts). Linear R² is near or below zero, as expected after the Ridge step; the leakage that remains is nonlinear and modest. So the residual is not strictly independent of the named inputs.

## 4. Benign-leakage tests

The source (Espinosa Zarlenga 2026) gives no formula. These are the closest operational versions, defined in `AMENDMENT.md`.

| sufficiency test | Δ macro-F1, true minus shuffled PCs, pp [95%] | passes |
|---|---|---|
| (a) frozen model, development | +4.20 [+3.87, +6.46] | True |
| (b) refitted k=4 head, training grouped CV | +1.00 [+0.37, +1.47] | True |

(a) is the R− comparison of section 2 with the sign reversed, so it is not independent evidence. (b) refits both heads.

### Localisation: single-concept intervention effects (mean Δ log p of the true class; Δ macro-F1 pp)

| concept | LIB-R4 | LIB-R0 | LIB-R4, PCs at mean | ΔF1 R4 | ΔF1 R0 | ΔF1 R4 mean |
|---|---|---|---|---|---|---|
| Area | 0.0057 | 0.005 | 0.0063 | 0.39 | 0.42 | 0.43 |
| Eccentricity | 0.0052 | 0.004 | 0.0043 | 0.47 | 0.21 | 0.24 |
| Solidity | 0.0023 | 0.0008 | 0.0001 | 0.0 | 0.12 | 0.12 |
| numBlobs | 0.0 | -0.0008 | -0.0002 | 0.05 | 0.01 | -0.03 |
| FeretDiameter | 0.0121 | 0.0131 | 0.013 | 0.17 | 0.21 | 0.42 |
| MinorAxisLength | 0.0053 | 0.0047 | 0.0049 | 0.22 | 0.18 | 0.16 |
| Extent | 0.0006 | 0.0013 | 0.0004 | 0.02 | -0.16 | 0.0 |
| Area_over_PerimeterSquared | 0.0009 | 0.0011 | 0.0012 | 0.05 | 0.09 | 0.1 |
| texture_entropy | 0.0081 | 0.0075 | 0.0089 | 0.07 | 0.09 | 0.16 |
| texture_average_contrast | -0.0011 | -0.0005 | -0.0006 | 0.03 | 0.15 | -0.01 |
| texture_average_gray_level | -0.0041 | -0.0023 | -0.0048 | -0.17 | 0.05 | -0.08 |
| mirror_asymmetry_over_span | 0.0065 | 0.0067 | 0.0076 | 0.25 | 0.22 | 0.19 |
| half_turn_asymmetry_over_span | 0.0258 | 0.0281 | 0.024 | 1.17 | 1.18 | 1.12 |
| quarter_turn_asymmetry_over_span | 0.0026 | 0.0005 | 0.0006 | 0.45 | 0.14 | 0.24 |
| gray_level_skew | 0.001 | 0.001 | 0.0001 | -0.06 | 0.02 | -0.04 |
| estimated_biovolume | -0.002 | -0.0011 | -0.004 | 0.02 | 0.06 | 0.05 |

Spearman ρ of the log-probability effects: 0.938 (LIB-R4 vs LIB-R0) and 0.968 (vs PCs at mean); both pass 0.7. On macro-F1 effects the R4/R0 ρ is 0.784. Single-concept effects are small, so small rank changes are not meaningful.

## 5. Residual budget curve (training days, grouped 5-fold; diagnostic refits only)

| config | grouped-CV macro-F1 | accuracy | mean residual share |
|---|---|---|---|
| k0 | 90.5 | 90.74 | 0.0% |
| k1 | 90.73 | 91.16 | 2.4% |
| k2 | 90.82 | 91.25 | 3.6% |
| k4 | 91.44 | 91.96 | 7.3% |
| k6 | 91.68 | 92.23 | 9.6% |
| k8 | 91.89 | 92.52 | 12.5% |
| k4_shuffled_pcs | 90.44 | 90.73 | 1.0% |

No budget point was dropped. Macro-F1 rises from 90.5 (k=0) to 91.44 (k=4) and 91.89 (k=8). The mean share rises with it and passes 10% at k=8. The shuffled k=4 control (90.44) sits at the k=0 level. No interval was computed between budget points other than k=4 against its shuffled control.

## What can be said

- The residual is a small channel on average and the named inputs drive most of each decision.
- It is not empty: it adds a little label information and decides about 5% of crops. Removing or shuffling it in the frozen
  model costs 2.0 to 4.2 points of macro-F1. When the head is refitted, the 4 PCs are worth only about 1 point (training
  CV: k=0 90.50, k=4 shuffled 90.44, k=4 91.44).
- It is not clean: several skeleton, contrast and asymmetry inputs can be partly predicted from it.
- All of this is on development and training days from the same Mediterranean source. It says nothing about other sites.

## Deviations

- The first execution (4 December) was stopped when the machine ran out of memory with three parallel jobs. On 5 December the
  remaining stages ran one at a time. `work/dev.json` and the k=0 budget point were reused after integrity checks.
- Metric 3: Addendum 1 (post hoc). The declared result is kept in `metrics.json`. Correction to the addendum text: in folds 4
  and 5 the internal validation loss reached minima of about 0.15 to 0.20 (not "about 1.1") before ending between 16 and 93.
  The addendum is left as written.
- `run.py` was extended on 5 December with stage `ci2`, per-tag budget runs and memory release between folds.

## Files

`AMENDMENT.md`, `run.py`, `devdata.py`, `make_report.py`, `metrics.json`, `run_log.txt`, `work/`.
