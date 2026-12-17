# Run 105: glass-box ablation G1-G9, phase B2 (amendment, 5 December 2026, written about 23:40 IST)

Written before any number of this run was computed. Specification: `research/glass_box_ablation_ideas.md`.
Brief: `research/glass_box_ablation_brief.md`.

## Current model, data, harness
- Run 103 failed W1 and no LIB-R4 v2 was frozen. The current model is **LIB-R4** (run 096): 16 Swin-estimated inputs,
  7 direct inputs, 23 library columns, 4 residual PCs, EBM with 3 interactions (53 terms).
- Development only on the **27,385 run 094 training crops (42 days)**. No development, reserved, external or SYKE crop is
  read. No hash-locked file or earlier run folder is edited. Status: exploratory.
- Harness: copy of run 103 `fit_config` (`GroupKFold(5)` over days; per fold library NaNs filled with fitting-fold medians,
  Ridge(alpha=1) on (estimates + library) -> image features, PCA(4), head `pilots.ebm` trained on recorded values +
  library + PCs and assessed on run 094 out-of-fold estimates + library + PCs). noise03 perturbs the measurement library
  only (and, for G8, swapped-in measurements); Swin features, estimates and the 7 direct inputs stay clean.
- **Gate:** a fresh refit of the baseline must give CV macro-F1 **91.44 +/- 0.02**; otherwise the run stops.

## Reported for every accuracy configuration
CV macro-F1, accuracy, change from baseline with a day-clustered bootstrap interval (2,000 draws, seed 42), noise03
macro-F1 and drop (clean minus noise03), mean residual share, number of terms (mean over folds), and the **median number of
terms explaining 90% of a decision**: for each held-out crop, the absolute term contributions to the predicted class score
(intercept excluded) are sorted, and the smallest count reaching 90% of their sum is taken; the median over all 27,385
crops. Secondary: the same on the margin contributions (predicted minus runner-up class).

## G1. Monotonic constraints
interpret's `monotone_constraints` is per feature, not per class, so each fitted baseline fold model is **post-processed**:
for the listed class only, the term's scores over its ordinary bins (missing and unseen bins untouched) are replaced by a
weighted isotonic regression (weights `bin_weights_`). Direction "+" means a higher value never lowers that class score.

| # | Measurement | Class | Direction | Reason |
|---|---|---|---|---|
| 1 | skel_end_pts | Chaetoceros_spp | + | setae add free skeleton ends |
| 2 | skel_end_pts | Chaetoceros curvisetus group | + | setae add free skeleton ends |
| 3 | Solidity | Chaetoceros_spp | - | spreading setae lower solidity |
| 4 | chain_width_minima | Chaetoceros curvisetus group | + | more cells in a chain give more width minima |
| 5 | FeretDiameter | Pyramimonas_spp | - | small flagellate |
| 6 | Area | Cryptophyceae | - | small flagellate |
| 7 | Eccentricity | Leptocylindrus_spp | + | long thin cylindrical chain |
| 8 | Eccentricity | Centric_diatoms | - | round valve view |
| 9 | Eccentricity | Proboscia_spp._Rhizosolenia_spp | + | needle-like cell |
| 10 | Solidity | Scrippsiella_acuminata_like | + | compact convex cell |

A curve is non-monotonic if any adjacent ordinary-bin step goes against its direction (tolerance 1e-12). Count: 10 pairs
x 5 folds = 50 curves.
**Keep rule (spec):** macro-F1 drops by no more than 0.3 and fewer curves are non-monotonic.

## G2. Sparse model (term pruning)
- **Ranking variant** (`top10/15/20/30`): per fold, terms of the fold's full model are ranked by the mean over fitting crops
  of the absolute contribution summed over classes; the top K are refitted (main effects not chosen are excluded;
  chosen pairs are passed explicitly). Ridge and PCA still use all inputs.
- **L1 variant** (`l1_10/15/20/30`): per fold, on the full model's fitting-crop term contributions, a non-negative weight per
  term is fitted by weighted multinomial cross-entropy with an L1 penalty on the weights (non-negative garrote, proximal
  gradient); the penalty is bisected until K weights remain (the K largest if K cannot be hit exactly), then the EBM is
  refitted on those terms as above.
- Plot of macro-F1 against number of terms.
- **Keep rule (spec):** the smallest model within 0.5 macro-F1 of the full model has at least 30% fewer terms (<= 37).
  If kept, the kept size is the smallest K within 0.5; between variants at that K, the higher macro-F1.

## G3. Smoother shape functions (EBM parameters only; pyGAM is not installed)
- `s1`: min_samples_leaf 50, max_bins 64.
- `s2`: min_samples_leaf 200, max_bins 32, max_interaction_bins 16.
- `s3`: min_samples_leaf 50, max_bins 128, outer_bags 8, smoothing_rounds 500, interaction_smoothing_rounds 200.
- **Roughness (primary):** for each main-effect term, sum over classes of the squared second differences of its scores over
  its ordinary bins; mean over main-effect terms, then over folds. Interaction terms are not scored.
- **Roughness (common grid):** the same on each shape function evaluated at the 64 quantiles k/65 of the fold's fitting
  values, so configurations with different bin counts are compared at the same points.
- **Keep rule (spec):** macro-F1 drops by no more than 0.3 and roughness falls clearly. "Clearly" is set here as at least
  30% lower on **both** roughness scores. If several settings pass, the one with the lowest primary roughness.

## G4. Physically sensible interactions (`g4`)
Groups of named inputs:
- SIZE: Area, FeretDiameter, MinorAxisLength, estimated_biovolume.
- SHAPE: Eccentricity, Solidity, Extent, Area_over_PerimeterSquared, efd_h2..efd_h8, efd_entropy, the three
  `*_turn/mirror_asymmetry_over_span`, sym_rot_best_iou, sym_mirror_best_iou.
- CHAIN: numBlobs, every `skel_*`, every `chain_*`, grid_repetition_strength.
- TEXTURE: texture_entropy, texture_average_contrast, texture_average_gray_level, gray_level_skew, grid_edge_density,
  grid_edge_alignment, the four `contrast_*_difference`.
- In no group (no pairs): residual PCs, sym_rot_best_angle, sym_mirror_best_angle.

**Allowed pairs:** SIZE x SHAPE, SIZE x CHAIN, SIZE x TEXTURE, SHAPE x CHAIN, CHAIN x TEXTURE. All other pairs are passed in
`exclude`; the EBM's own FAST search picks 3 among the allowed ones.
**Keep rule (spec):** macro-F1 within 0.3 of the automatic pairs (change >= -0.3).

## G5. NAM follow-up
Eligible: run 104 found NA2M 91.85, within 0.5 of the EBM. Run 104 code (NA2M, 10 pairs per fold as saved by run 104,
same training recipe) in three forms: `nam` (reference, all inputs), `nam_g1` (the same fitted net with the G1 pairs made
monotone by weighted isotonic regression of that main net's output for that class on the fitting crops), `nam_top20`
(NA2M restricted to the fold's top-20 terms of the G2 ranking).
The spec gives no keep rule for G5. Run 104's declared head rule applies: a NAM replaces the EBM only if it gains >= +1.0
macro-F1 over the baseline. Otherwise G5 is reported only and does not enter the combination.

## G6. Points scorecard (figure only)
Classes (one-vs-rest): Chaetoceros curvisetus group, Chaetoceros_spp, Leptocylindrus_spp, Thalassiosira_gravida,
Tenuicylindrus_belgicus (Skeletonema is not a Med class). Conditions "x > q" on the 46 named inputs at fitting quantiles
0.1, 0.25, 0.5, 0.75, 0.9. Class-balanced L1 logistic, strongest penalty path value giving the most conditions not above 8;
points = round(5 x coef / max |coef|); integer score threshold chosen for best F1 on fitting crops. Fit on recorded values,
assessed on estimates, same 5 folds. Reported next to the baseline's per-class F1. Figure card fitted on all 42 days.

## G7. Nearest real training crop (display only)
Space: the 46 named inputs (16 estimates, 7 direct, 23 library), per fold standardised by fitting-crop median and IQR,
clipped to +/-10, Euclidean. Query = held-out crop, neighbours = fitting-fold crops. Report top-1 same-label rate, top-5
hit rate (any of 5) and top-5 same-label share, overall and as a class mean, plus an example montage.

## G8. More transparent image-network part
**Part 1.** For each of the 16 estimated inputs, absolute Pearson r (pooled over the 27,385 crops, no labels) between the
estimate and every candidate measurement: the 33 step3 library columns, the 7 direct inputs, the run 103 `library_v3`
columns, and mask-based direct equivalents of the 16 computed in this run from the frozen `make_mask` (area, eccentricity,
solidity, component count, maximum Feret diameter, minor axis, extent, area / perimeter^2, grey entropy, grey standard
deviation, grey mean, grey skew, ellipsoid volume proxy, mirror / half-turn / quarter-turn mismatch). Spearman r and r with
the recorded value are also listed. Where max |r| >= 0.9, the best candidate is swapped in: the head and Ridge use the
measurement for that column (both fitting and assessment); if the candidate is already a model input, the estimated input is
simply removed. Config `g8` swaps all qualifying inputs together.
The spec gives no keep rule for the swap; set here: keep if at least one input is replaced and macro-F1 drops by no more
than 0.3.

**Part 2 (sanity check only, never used for training).** 500 training crops (`default_rng(42)`), the frozen run 044
estimator ensemble on frozen Swin-T. Hand-written Grad-CAM on the output of `features[:6]` (14 x 14): per estimated output,
ReLU of the gradient-weighted channels, normalised to sum 1, averaged over the 16 outputs. Mask: the frozen `make_mask`
envelope, put through the same pad / resize / centre crop as the image. Report the share of saliency inside the mask, the
mask's area share (chance) and their ratio; secondary: mask dilated by 16 px, and gradient x input on pixels.

## G9. Naming the residual PCs (descriptive)
Frozen LIB-R4 Ridge/PCA scores on the training crops. Pearson and Spearman r of each of the 4 PCs with every measurement
above (recorded, estimated, direct, library, v3, equivalents). Montages of the 25 highest and 25 lowest crops per PC in
`work/`. One-line names labelled "analyst-proposed"; no vision-language model and no paid API.

## Combination and decision rule (spec)
- Kept items among G1, G2, G3, G4, G8 (G5 only if it passes its head rule; G6, G7, G9 never enter) are combined in one model
  and run through the same CV. Order: G8 swaps -> G4 allowed pairs -> G3 settings -> G2 (ranked or L1 selection redone on the
  combined fold model, then refit) -> G1 post-processing. A G1 pair whose term was pruned drops out; a swapped measurement
  keeps the direction of the input it replaces. With one kept item the combination is that item.
- **Adopt only if** the combination is within 0.5 macro-F1 of the baseline (>= baseline - 0.5), its noise03 drop is no larger
  than the baseline's, and it improves readability: fewer terms, smoother (both roughness scores >= 30% lower) or fewer
  non-monotonic declared curves, or fewer estimated inputs. The rule is applied to the one combination only; no alternative
  subset is chosen after seeing results.
- If adopted: dated freeze amendment, final refit on all 42 days in run 106 with `frozen.json`. No development crop is scored.
- Selection of kept items uses the same folds that report the combination, so a pass carries selection optimism.

## Outputs
`run.py`, `equiv.py`, `chain.sh`, `metrics.json`, `REPORT.md`, `run_log.txt`, `work/`.
