# Phase C summary: external benchmarks of LIB-R4 v2 (runs 110, 111, 112)

Date: 6 December 2026. Sources: `runs/110_whoi2014_temporal/metrics.json`, `runs/111_zoolake/metrics.json`, `runs/112_whoi22/metrics.json` (primary direction), copied by `make_table.py` and checked against those files; reports in the same folders. Every benchmark was pre-registered in a dated amendment before any evaluation image was decoded, and each was scored once.

## Result in one paragraph

LIB-R4 v2 did not reach any of its Phase C targets, and on all four evaluation sets it scored below the image-only Swin-T head, with paired intervals that exclude zero. The gap to the image-only head is 4.5 points on the exact WHOI22 split, 9.3 on ZooLake, 17 on ZooLake2.0 and 12 out of dataset, and 13.5 points of daily macro-F1 on the WHOI 2014 temporal test. The W5 kill rule in the roadmap therefore holds: LIB-R4 v2 did not beat the feature baselines on WHOI 2014 (its daily macro-F1 lower bound, 0.259, is below 0.27) and did not beat 0.768 on ZooLake (0.698, upper bound 0.726). The claim narrows to: **the first glass-box IFCB classifier with cross-site evidence**, where the cross-site evidence is a loss against the image-only head, stated as such.

## Table

Each row is one model on one benchmark. Headline metric: daily macro-F1 (D1) on WHOI 2014; macro-F1 on ZooLake, ZooLake2.0 and WHOI22; macro-OOD F1 (mean over the 10 cells) on ZooLake2 out of dataset. Intervals: day bootstrap (WHOI 2014), image bootstrap (ZooLake, ZooLake2.0, WHOI22), cell bootstrap (OOD). ECE on the OOD row is the micro-OOD ECE. Paired difference is the model minus the image-only head on the same images.

| Benchmark | Model | Headline | 95% interval | Paired difference vs image-only | Accuracy | ECE |
|---|---|---|---|---|---|---|
| WHOI 2014 (D1, 27 days) | LIB-R4 v2 | 0.288 | [0.259, 0.316] | -0.135 [-0.156, -0.114] | 0.657 | 0.040 |
| WHOI 2014 (D1, 27 days) | LIB-R4 | 0.289 | [0.259, 0.318] | -0.133 [-0.153, -0.114] | 0.652 | 0.036 |
| WHOI 2014 (D1, 27 days) | LIB-D | 0.234 | [0.207, 0.258] | -0.189 [-0.213, -0.167] | 0.561 | 0.047 |
| WHOI 2014 (D1, 27 days) | Image-only | 0.422 | [0.383, 0.459] | - | 0.761 | 0.086 |
| ZooLake test (macro-F1) | LIB-R4 v2 | 0.698 | [0.660, 0.726] | -0.093 [-0.137, -0.065] | 0.836 | 0.095 |
| ZooLake test (macro-F1) | LIB-R4 | 0.682 | [0.648, 0.720] | -0.110 [-0.141, -0.079] | 0.819 | 0.103 |
| ZooLake test (macro-F1) | LIB-D | 0.602 | [0.576, 0.631] | -0.189 [-0.237, -0.142] | 0.758 | 0.102 |
| ZooLake test (macro-F1) | Image-only | 0.791 | [0.753, 0.834] | - | 0.920 | 0.033 |
| ZooLake2.0 test (macro-F1) | LIB-R4 v2 | 0.611 | [0.576, 0.633] | -0.170 [-0.209, -0.128] | 0.710 | 0.071 |
| ZooLake2.0 test (macro-F1) | LIB-R4 | 0.612 | [0.577, 0.634] | -0.169 [-0.208, -0.128] | 0.708 | 0.074 |
| ZooLake2.0 test (macro-F1) | LIB-D | 0.537 | [0.506, 0.558] | -0.244 [-0.283, -0.203] | 0.638 | 0.083 |
| ZooLake2.0 test (macro-F1) | Image-only | 0.781 | [0.742, 0.806] | - | 0.849 | 0.056 |
| ZooLake2 OOD (macro-OOD F1) | LIB-R4 v2 | 0.272 | [0.242, 0.298] | -0.121 [-0.142, -0.100] | 0.565 | 0.024 |
| ZooLake2 OOD (macro-OOD F1) | LIB-R4 | 0.264 | [0.236, 0.289] | -0.129 [-0.154, -0.106] | 0.556 | 0.023 |
| ZooLake2 OOD (macro-OOD F1) | LIB-D | 0.226 | [0.206, 0.244] | -0.167 [-0.198, -0.136] | 0.495 | 0.028 |
| ZooLake2 OOD (macro-OOD F1) | Image-only | 0.393 | [0.351, 0.433] | - | 0.703 | 0.140 |
| WHOI22 (macro-F1) | LIB-R4 v2 | 0.887 | [0.877, 0.897] | -0.045 [-0.055, -0.035] | 0.888 | 0.011 |
| WHOI22 (macro-F1) | LIB-R4 | 0.888 | [0.877, 0.898] | -0.044 [-0.055, -0.034] | 0.888 | 0.013 |
| WHOI22 (macro-F1) | LIB-D | 0.862 | [0.851, 0.873] | -0.069 [-0.081, -0.059] | 0.863 | 0.019 |
| WHOI22 (macro-F1) | Image-only | 0.932 | [0.923, 0.940] | - | 0.932 | 0.025 |

## Targets and kill rule

| Benchmark | Target | Result for LIB-R4 v2 | Met |
|---|---|---|---|
| WHOI 2014 temporal (plankton-only) | D1 at least 0.42; minimum claim: lower bound above 0.27 | 0.288 [0.259, 0.316] | no, no |
| ZooLake test | macro-F1 at least 0.86; minimum claim: lower bound above 0.768 | 0.698 [0.660, 0.726] | no, no |
| ZooLake2 out of dataset | macro-OOD F1 at least 0.61, zero OOD data in training | 0.272 [0.242, 0.298] | no |
| WHOI22 (exact supplement split) | macro-F1 at least 0.91; minimum claim: lower bound above 0.900 and accuracy above 0.88 | 0.887 [0.877, 0.897], accuracy 0.888 | no; accuracy yes, lower bound no |

Kill rule (W5): not beating the feature baselines on WHOI 2014 and ZooLake together narrows the claim. Both conditions hold. Superiority over image-only was reported but never required, and it was not shown anywhere.

## What holds up

- **Calibration where it is better.** LIB-R4 v2 has the lower ECE on WHOI 2014 (0.040 against 0.086), on the ZooLake2 out-of-dataset cells (0.024 against 0.140) and on WHOI22 (0.011 against 0.025). The image-only head is better calibrated on ZooLake (0.033 against 0.095) and on the ZooLake2.0 in-distribution test (0.056 against 0.071). So the calibration advantage is not general, and it comes with lower accuracy and F1.
- **The estimates add value over LIB-D.** The estimated named inputs, even applied zero-shot to a different camera, improve the estimator-free LIB-D on every benchmark: +0.054 daily macro-F1 on WHOI 2014, +0.096 on ZooLake, +0.075 on ZooLake2.0, +0.046 macro-OOD, +0.025 on WHOI22 (intervals in each `metrics.json`, none includes zero). LIB-D alone, which has only measurements with honest names, is the weakest model everywhere, 6.9 to 24 points under image-only.
- **Little difference between v2 and LIB-R4.** The paired difference between LIB-R4 v2 and LIB-R4 is at most 0.2 points where it was tested with an interval (WHOI 2014 daily macro-F1: -0.001 [-0.008, +0.005]; WHOI22: -0.001 [-0.007, +0.006]); on the ZooLake2.0 test and the OOD cells the point values differ by 0.1 and 0.8 points. The one larger gap is the ZooLake test, where v2 is 1.6 points ahead (0.698 against 0.682; the two image-bootstrap intervals overlap and the paired interval was not computed). The run 108 changes (Feret swap, allowed pairs, monotone curves) therefore cost nothing outside the training days and add little; the G1 variant changed no result. Their value is readability, not accuracy.
- **Named terms.** Every decision of LIB-R4 v2 remains a sum of named per-measurement terms and a small residual (residual share about 6.3% on WHOI 2014, 53 terms). The residual still helps: dropping it (k = 0) costs 1.7 points on WHOI22. The explanation is a property of the head; the Swin-T estimators and the residual stay opaque.
- **Size of the cost.** The loss against image-only is smallest where the data resemble the training sites (WHOI22, 4.5 points) and largest under shift to a different camera or time (ZooLake2 OOD, 12 points; WHOI 2014, 13.5 points of daily F1). That fits the roadmap's own finding that missing information in the named inputs, not estimation error, drives the gap.

## Caveats

- **Estimates only for the heads.** No recorded feature files were used for training or test (the WHOI 2014, ZooLake and WHOI22 comparisons use estimates for the named inputs). The published feature models use real features, so comparisons with their numbers are indicative.
- **Grayscale.** The frozen front end converts to grey. ZooLake images are colour, and the published ZooLake feature model uses colour features.
- **Estimators never validated off IFCB.** On ZooLake the 15 estimated inputs carry IFCB feature names and were never validated on that camera. LIB-D is the cleaner test of the named-measurement claim.
- **WHOI22 train label unverified.** Which supplement zip is the training set could not be confirmed from the paper; the swapped direction gives the same result (v2 0.888, image-only 0.935). Two damaged files in sup-0002 and 22 conflicting-label duplicate images were dropped, so the exact published test list is not reproduced. 37 of 40 sample days occur in both zips, so image-level intervals are optimistic.
- **Plankton-only WHOI 2014.** `mix` and `detritus` were excluded and 78 classes were scored, so Orenstein's 0.27, 0.36, 0.42 and 90.8% are indicative only.
- **BEsT comparison.** The OOD numbers of Chen et al. were, according to a secondary copy of the paper (the PDF could not be fetched), obtained on cells that were also used for selection; the run used no OOD data at all. This is unverified against the PDF.
- **Optimistic in-distribution splits.** ZooLake and ZooLake2.0 splits are class-stratified random splits with probable same-day overlap, and 2,183 ZooLake test images are in ZooLake2.0 training, so the two in-distribution tests are not independent.
- **Interval note.** The cell bootstrap of the micro-OOD F1 is biased low; use the macro-OOD intervals and the paired differences.
- **Wording.** These runs support "a glass-box decision with named terms" (the Swin-T estimators and the residual remain opaque), and they do not support a claim of parity with black-box models under shift.

## What remains open

SYKE 2022 and the DAPlankton FlowCam reserve are untouched. Draft protocols are in `PROTOCOL_D_SYKE2022.md` and `PROTOCOL_D_DAPLANKTON.md`; the optimisation phase and the ordering question are in `PHASE_F_PLAN.md`; the decisions are listed in `SUMMARY.md`.
