# Fixed image panel: visual concept check

**Protocol.** The six saved panels contain 60 images selected before reviewing their appearance: 30 uniformly sampled training images (two from each of 15 classes) and 30 training-set extremes of the five candidate measurements, with seed 42. No development or reserved-test image was used. The source PNGs remain inside the ZIP. This is a visual plausibility check, not independent reference measurement or pixel annotation.

| Published feature | What the panel suggests | Interpretation retained for the pilot |
|---|---|---|
| V4 `Area` | Some very long, thin filaments have a foreground area as low as 42 pixels. | Call this **segmented foreground pixel area**, never organism length or overall body size. It is acquisition/segmentation dependent. |
| V4 `Eccentricity` | Rounder cells are near the low end; thin or elongated cells near the high end. | Plausible elongation proxy in [0, 1]. |
| V4 `Solidity` | Branching filaments tend to be less solid than compact cells. | Plausible compactness proxy in [0, 1]. |
| V4 `numBlobs` | Multi-part chains and colonies tend to have more detected blobs. | Plausible count of segmented components, not a biological cell count. |
| V2 `texture_entropy` | Low-contrast thin structures show lower values; more patterned cells higher values. | Plausible image-texture measurement, likely sensitive to contrast and imaging settings. |

The one visual-audit substitution was `FeretDiameter` (segmented-object pixel span) in place of `Area`, using the same recording-group split. Development macro-F1 was 0.617 for an additive EBM versus 0.627 for the original five features. Thus the substitution did not improve the information pilot. It remains useful as a separate size/span candidate for a later image-to-concept audit. No class label was used to choose the substitution; it arose from visual interpretation of the training-only panel.

The published feature pipeline supplies proxy targets, not hand-measured organism truth. A later CBM must show that image predictions recover these values and that users can understand and intervene on them. Neither is established here.
