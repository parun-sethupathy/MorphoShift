# MorphoShift fixed and adaptive grid pilots

The fixed grid improved the three local measurement estimates. It scored below the simpler direct calculator on classification, and adaptive routing did not meet the latency or measurement targets. The strongest strict CBM on this pilot was the whole-image MLP with three directly calculated measurements.

## Matched comparison

Used the frozen Med sample of 4,000 source training, 1,000 source validation, and 1,000 development images. The frozen Swin saw the full 384 × 384 frame for the global branch and 224 × 224 tiles for the local branch. Three seeds trained with concept targets only. Each variant used the same additive EBM fitted on measured inputs from the 4,000 training images. The image-only reference used the same training images and full-frame features. The full-source EBM was a secondary sensitivity check.

| Variant | Mean development macro-F1 | Mean normalized error on three local measurements |
|---|---:|---:|
| Whole-image concept predictor | 0.8105 | 0.1994 |
| Coarse tiles | 0.8180 | 0.1739 |
| Fine tiles | 0.8106 | **0.1149** |
| Linear global predictor + direct grid measurements | 0.8194 | 0 by construction |
| Source-selected MLP + direct grid measurements | **0.8318** | 0 by construction |
| All 19 measurements supplied directly | 0.8620 | 0 by construction |
| Image-only reference | 0.9492 | — |

Fine tiles reduced local error by 34% versus coarse tiles. The paired station-day 95% interval for the dense-minus-coarse macro-F1 difference was −0.0283 to +0.0034. Fine tiles missed the class-score targets against the learned controls, the direct calculator and the image-only reference. Replacing all predicted concepts in the dense model fixed an average of 90 decisions per seed and broke 66. The MLP passed the source validation error rule in all three seeds. With the full-source EBM, the MLP plus direct measurements scored 0.8468 on the same 1,000 development images.

## Adaptive routing

Fine tiles improved measurement error enough to test routing as a separate efficiency question. The Ridge router learned from source validation measurement errors. It picked two coarse regions per image and compared against random and contrast selection at the same crop budget.

| Selection | Macro-F1 | Local normalized error | Mean fine crop reads |
|---|---:|---:|---:|
| All fine tiles | 0.8106 | 0.1149 | 12.648 |
| Learned routing | 0.8163 | 0.1385 | 6.324 |
| Highest contrast | 0.8141 | 0.1364 | 6.324 |
| Seeded random | 0.8153 | 0.1368 | 6.324 |

The live benchmark used 120 paired images after warm-up. It included decoding from memory, crop preparation, GPU inference, routing and class prediction. The efficient dense path skipped unused parent encodings. Median latency was 75.6 ms for dense and 77.3 ms for routing. The router met the class F1 tolerance and missed the latency, dense error and equal-budget error targets.

The feature cache streamed all 6,000 images in about 850 seconds with 0.39 GiB peak allocated GPU memory at batch 8. Tile merging, concept interface and router tie checks passed. Saved metrics include per-class recall, per-concept errors, class replacements and paired station-day intervals. Med reserved and DA FlowCam remained sealed. The development comparisons reflect previously used station-days.
