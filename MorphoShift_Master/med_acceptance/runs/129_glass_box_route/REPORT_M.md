# Run 129 M: residual map of the frozen v3 (post hoc, measurement only)

The four residual components of the run 122 frozen v3 carry **6.4%** of the EBM's term importance (`term_importances()`, mean absolute contribution).

Explainability is the day-grouped 5-fold cross-validated R² (run 121 seed-42 folds) of a ridge regression from named per-crop measurements to the component. Candidates: library_v1 33, measured 23, featuresv2 236 columns.

| Component | R² all | R² library v1 | R² measured | R² FeaturesV2 | Verdict | Best single |ρ| | Best column |
|---|---|---|---|---|---|---|---|
| residual_0 | 0.318 | -0.004 | -0.004 | 0.267 | unnamed | 0.210 | fv2:HOG03 |
| residual_1 | 0.136 | -0.003 | 0.008 | 0.088 | unnamed | 0.111 | fv2:Ring05 |
| residual_2 | 0.276 | 0.018 | 0.025 | 0.185 | unnamed | 0.122 | fv2:Ring48 |
| residual_3 | 0.402 | 0.010 | 0.086 | 0.306 | unnamed | 0.248 | fv2:Ring03 |

Reading rules (amendment): nameable R² ≥ 0.80; partly 0.50 to 0.80; unnamed below 0.50; maps to one measurement if the best single |ρ| ≥ 0.80.

## Top Spearman correlations

**residual_0:** fv2:HOG03 +0.210; fv2:HOG21 +0.207; fv2:HOG12 +0.163; fv2:HOG27 -0.163; fv2:HOG05 -0.163; fv2:HOG19 -0.160; fv2:Wedge21 +0.133; fv2:Wedge28 +0.133; fv2:Wedge22 +0.127; fv2:HOG35 +0.126

**residual_1:** fv2:Ring05 +0.111; fv2:Wedge21 -0.088; fv2:Wedge22 -0.080; fv2:Wedge20 -0.074; fv2:Ring30 +0.069; meas:texture_average_gray_level +0.069; meas:gray_level_skew -0.068; fv2:Ring29 +0.066; fv2:Ring31 +0.065; fv2:Ring04 +0.065

**residual_2:** fv2:Ring48 +0.122; fv2:Ring44 +0.122; fv2:Ring49 +0.121; fv2:Ring47 +0.121; fv2:Ring45 +0.120; fv2:Ring40 +0.118; fv2:Ring43 +0.117; fv2:Ring50 +0.117; fv2:Ring46 +0.116; fv2:Ring39 +0.116

**residual_3:** fv2:Ring03 +0.248; fv2:Ring04 +0.231; meas:texture_average_contrast +0.179; meas:texture_smoothness +0.179; fv2:Solidity +0.157; lib:prot_frac_removed -0.124; fv2:rotated_BoundingBox_solidity +0.122; fv2:HOG56 +0.120; fv2:Wedge20 +0.119; fv2:HOG14 -0.115

## Class profile (mean score per class, in pooled SD units)

| Class | residual_0 | residual_1 | residual_2 | residual_3 |
|---|---|---|---|---|
| Asterionellopsis_cf._glacialis | +0.29 | -0.38 | -0.98 | -0.14 |
| Centric_diatoms | +0.04 | +0.09 | -0.22 | +0.15 |
| Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus | +0.22 | -0.26 | +0.47 | +0.21 |
| Chaetoceros_spp | -0.34 | -0.03 | +0.30 | +0.00 |
| Cryptophyceae | +0.28 | -0.12 | +0.31 | +0.41 |
| Haslea_silbo | +0.33 | -0.48 | -0.25 | +0.60 |
| Hemiaulus_hauckii_Hemiaulus_sinensis | +0.27 | -0.27 | +0.31 | -0.27 |
| Leptocylindrus_spp | +0.28 | +0.49 | +0.00 | -0.19 |
| Proboscia_spp._Rhizosolenia_spp | -0.35 | -0.14 | -0.26 | +0.45 |
| Prorocentrum_redfieldii | +0.03 | +0.38 | -0.33 | +0.51 |
| Pyramimonas_spp | +0.46 | -0.04 | +0.78 | +0.16 |
| Scrippsiella_acuminata_like | -0.06 | +0.08 | -0.06 | -0.36 |
| Tenuicylindrus_belgicus | -0.25 | +0.03 | +0.03 | -0.76 |
| Thalassionema_spp | -0.04 | +0.52 | +0.40 | -0.00 |
| Thalassiosira_gravida | -0.01 | +0.35 | -0.33 | -0.42 |

## Residual terms in the frozen EBM (share of total importance)

| Term | Share |
|---|---|
| residual_2 | 2.05% |
| residual_3 | 1.93% |
| residual_0 | 1.39% |
| residual_1 | 1.01% |

Galleries: `gallery_residual_<i>.png` (10 highest, 10 lowest, 10 highest *C. curvisetus*).

## Limits

- In-sample for the residual's Ridge and PCA (description, not prediction).
- Correlation with a measurement does not show the network uses that property; it shows the property could stand in for it.
- No reserved crop was read.

## Reading (added after the run, 12 December 2026)

- **Verdict: all four components are unnamed** (cross-validated R² 0.14 to 0.40; best single |ρ| 0.11 to 0.25). No component maps to one measurement.
- **R² near 0 for the library and measured sets is partly by construction.** The residual is what is left of the Swin-T features after a linear regression on the named inputs and library columns, so it is linearly uncorrelated with them in-sample. The informative set is FeaturesV2 (not in that regression): its ring-wedge and HOG texture features explain 9 to 31%.
- **Visual reading of the galleries:**
  - residual_2, the largest at 2.05% of importance, runs from straight, regular chains of box-shaped cells with fine setae (*Chaetoceros* spp.; *C. curvisetus* also scores high) to zigzag or star colonies of dark triangular cells (*Asterionellopsis*).
  - This is a chain-regularity and setae axis. No current column measures it.
- **Consequence for G3.** No existing measurement can replace a component. A named replacement would need new fixed-code measurements:
  - cell periodicity along the chain axis, the autocorrelation of the intensity profile;
  - seta count and length, by thin-line detection.

  These need their own addendum. Until then, G2 (no residual) is the end-to-end glass-box number.
