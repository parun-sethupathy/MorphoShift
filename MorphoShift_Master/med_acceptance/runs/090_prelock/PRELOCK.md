# MorphoShift pre-lock decision

**Med protocol ready for a later frozen evaluation.** Keep run 044 as the 15-class primary reference. Freeze the run 086 no-gray, conditional-filter head as the prespecified secondary comparison. Both use frozen Swin-Tiny, the same three projection checkpoints, and the same seven direct measurements. The primary EBM consumes 23 named values. The secondary EBM omits average gray level and consumes 22. Both still use a noise estimate in the pixel preprocessing. The stricter version in which all acquisition quality cues only flag reliability has no qualifying replacement in this round.

## Evidence behind the decision

| Candidate or reference | Clean | Gaussian noise | Defocus | Motion blur |
|---|---:|---:|---:|---:|
| Run 044 primary | 86.50% | 83.01% | 79.87% | 64.74% |
| Run 086 no gray, conditional filter | 86.14% | 83.19% | 80.08% | 66.37% |
| Run 089 no gray or repetition, conditional filter | 86.27% | 83.27% | 81.64% | 74.68% |
| Matched image-only logistic classifier | 92.82% | 88.60% | 91.72% | 84.45% |

These macro-F1 scores use the same 7,790 previously inspected source scoring crops. Blur and noise were simulated. The image-only comparator uses the same 16,852 original fitting crops and 5,000 archived noise views as the concept projections, with a standard scaler and one balanced logistic head. The loss in classification compared with the image-only control stays visible in the paper comparison. [Image-only fit and metrics](image_only.json)

- The conditional filter gained about 3.8 points under Gaussian noise. The fixed smoother's clean loss interval extended to −1.13 points. [Factorial test](../086_brightness_filter/REPORT.md) · [Fixed smoothing](../087_fixed_smoothing/REPORT.md)
- The normalized entropy lost 5.94 points under noise. Four-view averaging improved rotated contour measurement error but missed the classification gain target. [Stability tests](../088_stable_concepts/REPORT.md)
- The 21-input blur challenger gained 8.31 points over the 22-input head under motion blur. Its clean and noise lower bounds failed the promotion guards. Retain it as an exploratory stress result. Reference edits can fix and break decisions. The strongest effect in this batch came from restoring the clear crop's repetition measurement under motion blur. [Edit audit](../089_edit_audit/REPORT.md)

## Frozen evaluation contract

- **Med primary comparison.** Select `reserved_test` from the immutable 007 split manifest with SHA-256 `cee2fa301502a8a16815a19f0e1f8afd04064cb20642797c920afd6131700161`. Its 11,223 ROIs remain sealed. Join each ROI exactly once to the source ZIP, and keep its station-day and original 15-class label. Score the released crops once with the two frozen CBMs and the matched image-only comparator. Use the exact source-frozen weights, input order, and preprocessing. Report separate held-out accuracy, macro-F1, per-class recall and paired station-day 95% intervals from 2,000 shared draws with seed 42. Report reference concept errors and fixes/breaks for exact ROI joins with valid measurements, with reference coverage beside those metrics. Missing reference measurements leave the classification results in place. The primary and secondary roles are fixed in advance.
- **DA FlowCam.** Retain the repaired reserve. An audit of the 15 Med task labels and the 15 CytoSense source labels found **zero exact label matches**. A direct 15-class prediction comparison has no agreed label mapping. The separate DA protocol still needs reliable concept targets, a CytoSense fit and IFCB development comparison, and frozen label and measurement definitions before FlowCam can answer an instrument-transfer question. This check used CytoSense labels only. [DA concept protocol](../../../prelock/reports/MorphoShift_V3_Mask_Independent_Design.md)
- **Claims.** The Med evaluation measures performance on one held-out Med task. The previous external and synthetic comparisons remain separate. Cell localization and visible-cell count are separate from the class bottleneck. A broad microscope-transfer or all-edits-help claim requires additional evidence.

## Reproduce the frozen models

[Bundle hashes and schema](bundle.json) pin the Swin checkpoint, the three concept projections, both classifier checkpoints, and the local feature code. The image-only checkpoint has its own hash in [image_only.json](image_only.json). Use `frozen_inference.py --image <path>` with the existing local Python for the default lead and `--arm challenger` for the 22-input head.

The local source smoke test ran both heads from pixels on 45 original and 45 noisy crops. All 180 decisions matched the archived outputs and class scores reconstructed from the EBM intercept and every term, including interactions. The maximum difference from stored concept values was 0.0168 in the clean batch and 0.0158 in the noisy batch, in the stored model units. [Smoke-test record](verification.json) · [Concept glossary](../085_linked_geometry/GLOSSARY.md)
