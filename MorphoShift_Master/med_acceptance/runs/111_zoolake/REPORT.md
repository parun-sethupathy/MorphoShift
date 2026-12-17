# Run 111 report: ZooLake and ZooLake2 (in distribution and out of dataset)

Date: 6 December 2026. Protocol: `AMENDMENT.md` (15:27, before the first evaluation feature file at 15:44 and `metrics.json` at 16:00). All numbers are in `metrics.json`; per-image predictions in `predictions_*.csv`; script hash in `config.json`. The chain took 1,727 s. Lines in `run_log.txt` before 15:31 come from a dry run of the fit and scoring code on 600 training-only pilot crops in a scratch folder (nonsense numbers, ignore them); the real chain starts at the second "frozen checks" line.

## What was run
Each arm is fitted on its own official training split only: ZooLake (12,558 train, 2,692 test) and ZooLake2.0 (23,599 train, 4,425 test, plus 9,522 images in 10 OOD cells that were never used for fitting or selection). No cap was needed (pilot projected 2 h). No duplicates were found inside or between the matching splits. Colour is dropped by the frozen front end (a declared disadvantage). G1 is off.
- **Q1 = LIB-R4 v2** (frozen run 044 estimators applied zero-shot to the lake camera, head and residual refitted). The 15 estimated inputs carry IFCB feature names that were never validated on this camera.
- **Q2 = LIB-D** (7 direct measurements, 23 library columns, 4 residual components; no estimates). This is the cleaner test of the named-measurement claim.
- Image-only (Swin-T and logistic regression) is the paired comparator. LIB-R4 and square-root-weight variants are secondary.

## ZooLake test (2,692 images, image bootstrap, 95%)
| Model | macro-F1 | accuracy | balanced acc. | ECE | Bray-Curtis |
|---|---|---|---|---|---|
| Q1 LIB-R4 v2 | 0.698 [0.660, 0.726] | 0.836 | 0.742 | 0.095 | 0.052 |
| Q2 LIB-D | 0.602 [0.576, 0.631] | 0.758 | 0.656 | 0.102 | 0.068 |
| LIB-R4 | 0.682 [0.648, 0.720] | 0.819 | 0.736 | 0.103 | 0.054 |
| Image-only | **0.791** [0.753, 0.834] | 0.920 | 0.805 | 0.033 | 0.020 |
| Q1, sqrt weights | 0.726 [0.683, 0.761] | 0.864 | 0.722 | 0.066 | 0.027 |
| Q2, sqrt weights | 0.644 | 0.795 | 0.650 | 0.062 | 0.030 |
| Image-only, sqrt weights | 0.793 | 0.921 | 0.799 | 0.036 | 0.018 |

Paired macro-F1: Q1 minus image-only -0.093 [-0.137, -0.065]; Q2 minus image-only -0.189 [-0.237, -0.142]; Q1 minus Q2 +0.096 [+0.060, +0.123]. Same sign for accuracy and balanced accuracy.

## ZooLake2.0 test (4,425 images)
Q1 macro-F1 0.611 [0.576, 0.633]; Q2 0.537 [0.506, 0.558]; image-only 0.781 [0.742, 0.806]; Q1 minus image-only -0.170 [-0.209, -0.128]; Q2 minus image-only -0.244 [-0.283, -0.203]. Accuracy 0.710 / 0.638 / 0.849. With square-root weights Q1 reaches 0.670 and image-only 0.789 (difference -0.118 [-0.171, -0.073]).

## ZooLake2 out-of-dataset cells (9,522 images, no OOD data used in fitting or selection)
| Model | macro-OOD F1 (cell bootstrap) | micro-OOD F1 | accuracy (macro / micro) | Bray-Curtis (macro-OOD) | NMAE (macro-OOD) | micro ECE |
|---|---|---|---|---|---|---|
| Q1 LIB-R4 v2 | 0.272 [0.242, 0.298] | 0.402 | 0.565 / 0.564 | 0.290 | 0.580 | 0.024 |
| Q2 LIB-D | 0.226 [0.206, 0.244] | 0.336 | 0.495 / 0.495 | 0.340 | 0.679 | 0.028 |
| LIB-R4 | 0.264 [0.236, 0.289] | 0.392 | 0.556 / 0.556 | 0.292 | 0.585 | 0.023 |
| Image-only | **0.393** [0.351, 0.433] | 0.550 | 0.703 / 0.700 | 0.169 | 0.339 | 0.140 |
| Q1, sqrt weights | 0.311 [0.280, 0.341] | 0.448 | 0.632 / 0.631 | 0.216 | 0.432 | 0.024 |
| Image-only, sqrt weights | 0.404 [0.363, 0.446] | 0.559 | 0.715 / 0.712 | 0.155 | 0.309 | 0.132 |

Paired macro-OOD F1: Q1 minus image-only -0.121 (cell bootstrap [-0.142, -0.100], image bootstrap [-0.146, -0.108]); Q2 minus image-only -0.167 [-0.198, -0.136]; Q1 minus Q2 +0.046 [+0.027, +0.062]. Per-cell Q1 macro-F1 runs from 0.181 (OOD10) to 0.328 (OOD1) and image-only from 0.276 to 0.499, so image-only is higher in every cell. Per-cell Bray-Curtis, NMAE, per-class F1 and recall are in `metrics.json`. Note on intervals: the cell bootstrap of micro-OOD F1 is biased low (merging resampled cells with repeats removes class coverage; for Q1 the point 0.402 lies above its interval [0.328, 0.398]), so use the macro-OOD intervals and the paired differences.

## Against the pre-registered criteria
- ZooLake ID target (Q1 macro-F1 at least 0.86, lower bound above 0.768): **not met** (0.698, upper bound 0.726). Minimum claim (lower bound above 0.768): **not met**. The image-only head (0.791, lower bound 0.753) also does not clear 0.768 with confidence. Published context only: the feature MLP scored about 0.75 mean over four seeds (0.768 best seed).
- ZooLake2 OOD target (macro-OOD F1 at least 0.61): **not met** (Q1 0.272, image-only 0.393). BEsT (0.610 macro, 0.761 micro) is a different model class; per the secondary copy of Chen et al. that I could read, its numbers come from the same cells used to choose it, so ours is the cleaner test and the shortfall is real.
- Kill rule (roadmap W5): Q1 does not beat 0.768 on ZooLake, and on WHOI 2014 (run 110) D1 was 0.288 with lower bound 0.259, below 0.27. Both conditions of the kill rule hold, so the claim narrows as the roadmap wording says: "first glass-box IFCB classifier with cross-site evidence" (cross-site evidence here is a negative transfer result, to be stated plainly).
- Q2 (estimator-free library): lower than Q1 and than image-only everywhere (ZooLake 0.602, OOD 0.226). Dropping the unvalidated IFCB estimates lowers every score, so the estimates carry useful information on this camera too, but the glass-box models trail the image-only head on both datasets.
- Calibration is mixed: on OOD the glass-box heads are better calibrated (micro ECE 0.024 against 0.140), on ZooLake ID image-only is better (0.033 against 0.095).

## Caveats
- The ID splits are class-stratified random splits with probable same-day overlap; all ID numbers are optimistic alike. 2,183 ZooLake test images are also in ZooLake2.0 training, so the two ID tests are not independent.
- Estimated features only for heads (no feature-file input); grayscale; no estimator refit (option 3 not run).
- The Chen section IV check was read only from a secondary copy and is unverified against the PDF.
- The official ZooLake lists have 3 unassigned images and 3 duplicate names; handled as in the amendment.
- Integrity: proof script `hash ok 28 bad 0`, `compile ok`; run 108 `frozen.json` (12 files) matches after the run.
