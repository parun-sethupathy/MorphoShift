# MorphoShift noise training and triggered adaptation

**Decision.** Advance the always-on noise-trained predictor to the next validation round. It passed the internal synthetic criteria and had the best point estimates in all three conditions. Its noise-triggered version also passed. Triggered pseudo-class alignment failed. Keep the existing 23-concept development model as the reference for future external validation.

## Matched test

The original Med training partition supplied 16,852 fitting images, 1,560 clean reference images, 1,183 candidate calibration images, and 7,790 scoring images. Whole station-days stayed in one role. Calibration used a fixed sample of 768 unlabeled images. The nine scoring station-days cover all 15 classes. These source days have supported earlier local development work. The previous development partition and both reserved sets were excluded from scoring in this experiment.

Both predictors used the same frozen Swin features, wide projection architecture, three seeds and 21,852 fitting examples. The extra 5,000 examples were repeated clean views for the control and noisy views of the same images for the candidate. Both used the published clean measurement targets. The classifier was a shared 23-concept interaction EBM refitted on the fitting days. The two triggered variants used the same detector. The trigger activated on the noisy batch (100% flagged) and stayed off on clean and contrast/blur (0% flagged). The pseudo-class rule had six supported classes in the noisy calibration batch.

## Results on the 7,790 scoring images

| Condition | Frozen raw | Fixed filter | Triggered alignment | Noise-trained predictor | Triggered noise-trained predictor |
|---|---:|---:|---:|---:|---:|
| Clean | 0.8562 | 0.8562 | 0.8562 | **0.8650** | 0.8562 |
| Simulated Gaussian noise | 0.7715 | 0.7994 | 0.7933 | **0.8301** | **0.8301** |
| Reduced contrast and blur | 0.8394 | 0.8394 | 0.8394 | **0.8468** | 0.8394 |

With noise, training on noisy views added **0.0307 macro-F1** over the fixed filter. Accuracy rose from **86.70% to 88.23%**. The mean normalized error across 16 predicted measurements fell from **0.3133 to 0.2658**, a **15.1% reduction**. The paired 95% station-day interval for the F1 gain was **−0.0139 to +0.0623**, which spans zero. Clean and contrast/blur F1 improved at their point estimates, while normalized measurement error was slightly higher in both. Triggered alignment reduced normalized error under noise (0.3133 to 0.3070) but lowered macro-F1 by 0.0060. The earlier alignment gain did not repeat in this re-fitted split.

The always-on predictor is simpler to run because it does not need a calibration batch or a trigger. The synthetic shifts and reused source validation days limit the claim. This score uses an internal refit and a different set of cases from the 0.8856 full-development benchmark.

## Verification and next decision

Verified that fitting, reference, calibration and scoring station-days were disjoint, calibration caches had no class labels, inactive gates reproduced fixed-filter predictions exactly, and all saved macro-F1 and accuracy scores reproduced. Checkpoints, per-class recalls, intervals, calibration records and predictions are in this run directory.

For the next validation, freeze the noise training recipe and run it against the matched clean predictor on genuinely new acquisition data. A paired capture with a reference exposure would help check whether the named measurements stay accurate when the camera changes. The provisional 23-concept model and both sealed tests remain in place.
