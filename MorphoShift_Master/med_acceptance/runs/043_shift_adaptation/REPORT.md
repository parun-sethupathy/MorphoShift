# MorphoShift acquisition shift experiment

**Decision.** Keep the frozen 23-concept model as the reference. Pseudo-class alignment improved performance under simulated noise and degraded it under the other two conditions. Neither general alignment rule passed the predeclared requirements.

## Protocol

The four earliest development station-days supplied 3,188 unlabeled calibration images. The nine later days supplied 6,410 scoring images covering all 15 classes. The split, scoring rows and perturbations were identical across methods. Both reserved sets stayed sealed. Source reference statistics came from 7,790 source forecasts whose concept predictors were fitted on different source station-days.

The adapter learned one bounded offset for each of the 16 predicted measurements. The seven directly calculated values stayed fixed to the matching filtered input. The global rule used medians, while the conditional rule compared medians within confident pseudo-classes and pooled the shifts. Each condition had nine pseudo-classes with enough support. The paired anchor used clean copies of the calibration images and is a diagnostic with extra information. The target calibration files contain no taxonomy labels. The offsets were saved before encoding the later scoring rows.

This is a fixed-head pilot inspired by CONDA's concept score alignment. It uses aggregate source statistics and a separate earlier target calibration period. CONDA also updates the class probe and adds a residual concept branch. [CONDA paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/df334022279996b07e0870a629c18857-Paper-Conference.pdf)

## Scoring macro-F1

| Input condition | Frozen 19 | Frozen 23 | 23 + fixed filter | Global alignment | Pseudo-class alignment | Paired anchor |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0.8859 | 0.8922 | **0.8922** | 0.8819 | 0.8865 | 0.8922 |
| Gaussian noise, SD 0.03 | 0.7893 | 0.8251 | 0.8379 | 0.8349 | **0.8462** | 0.8573 |
| Reduced contrast and blur | 0.8829 | 0.8911 | **0.8911** | 0.8813 | 0.8874 | 0.8898 |

On noise, pseudo-class alignment gained **0.0083** macro-F1 over the filter, with a paired station-day interval of **+0.0038 to +0.0173**. Accuracy improved from 86.33% to 86.68%, and normalized error on the 16 estimated concepts fell from 0.3220 to 0.3191. The clean score fell by 0.0058 and the contrast/blur score fell by 0.0036 versus the corresponding filter controls. Those results rule out promoting the always-on adapter under this protocol. The global rule also failed. The 23-concept model outscored the 19-concept model in all three conditions on these scoring days.

## Where the noise loss came from

Starting at the noise filter score of 0.8379, substituting the clean estimates for the 16 predicted values raised macro-F1 to **0.8870**. Substituting only the seven clean calculated values raised it to **0.8540**. These are paired diagnostics with extra clean information, and their gains can overlap. They point to the image-to-concept estimates as the larger source of the noise loss in this test.

## Verification and next experiment

The independent check confirmed disjoint station-days, exact ROI coverage, no taxonomy labels in the calibration files, and exact macro-F1 reproduction from the saved scoring predictions. The data came from Med's previously used development partition with synthetic image changes, so this does not establish performance on a new microscope. `metrics.json` includes accuracy, per-class recall and paired intervals. `block_restoration_diagnostic.json` records the paired substitutions.

The next bounded comparison is a **noise-gated pseudo-class adapter** versus the fixed filter and a concept predictor trained to recover the same measurements from noisy images. Set the noise trigger and the acceptance rules on source episodes first. Then use a separate scoring episode, ideally with real acquisition differences and compatible measurements. Keep the adapter disabled on clean and unknown conditions until that trigger has been validated.
