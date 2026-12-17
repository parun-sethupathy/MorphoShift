# MorphoShift architecture 4: teacher-distilled named-concept CBM

**Date:** 7 November 2026  
**Status:** One-seed, bounded MedPlanktonSet feasibility trial complete. **Decision: useful accuracy ablation, no architecture lock.** Architecture 5 has not started.

## The question

Can a strong image-only plankton classifier teach a concept bottleneck model to classify better while the deployed model still uses only named concepts?

**Yes for classification in this sample; not yet for reliable explanations.** Distillation lifted the matched Swin CBM from **0.589 to 0.732 macro-F1**. Its mean concept error rose from **0.346 to 0.352** (mean absolute error divided by each concept's training interquartile range), and its calibration worsened. The results suggest that teacher guidance is worth studying, but not that the 11 reported measurements faithfully explain its improved decisions.

## What was frozen

The same Med station-day split and architecture 1 sample were used: **4,000 source training images from 30 days**, **1,000 separate source validation images from 9 days**, and **1,000 development images from 12 days**, covering 15 classes. The full split is 27,385 training, 9,598 development, and 11,223 reserved images. The sampled manifest SHA-256 is `b14f9b21c6b3930b659923d89beb7993be47901f25beadb9f92cf0bd1bba1e5e`. Med's reserved images and DAPlankton FlowCam images were not read or scored.

The predeclared full-split concept-information gate had failed: the 11 directly measured inputs reached **0.798 macro-F1** with an additive EBM, below the **0.867** gate. Under the five-lineup plan, architecture 4 therefore receives **one bounded seed**, not a three-seed or full-data benchmark.

```
frozen ImageNet Swin-T 14×14 feature grid + crop dimensions
    ├─ frozen pooled image-only teacher (trained on source images)
    │     └─ teacher class scores used only as a training loss
    └─ trainable shared-attention student (8,481 parameters)
          └─ 11 predictions for named V2/V4 measurements
                └─ frozen, sparse, measured-concept-trained class head
                      └─ 15 plankton classes
```

The student was trained with standardized concept MSE plus **0.03 × temperature-2 class-distribution KL** between its concept-head scores and the teacher's scores. The fixed sparse class head receives exactly 11 numeric concepts. Teacher scores, image features, and class labels never enter that head at inference. A unit check confirmed that the differentiable copy of the sparse head reproduces its saved scikit-learn decision scores. This is a distillation *adaptation*, not a reproduction of a particular published CBM distillation result.

Both teacher and sparse concept head were already trained on the same 4,000 source-training images in architecture 1. The latter was fitted on **direct measurements**, so replacement with measured values has a defined meaning. The V2/V4 values are published algorithmic image measurements, **not independently expert-labeled biological concepts**. The teacher and student class orders were checked to match. The teacher was never updated during this trial.

The distillation weight was fixed from a **source-training-only** 128-image preflight before development scoring. At initialization, weight 0.03 gave the teacher gradient about one-third the concept-loss gradient; weight 0.1 would have made it larger than the concept gradient. The model used seed 42, AdamW at 1e-4, a 30-epoch cap, patience 7, and **source-validation concept MSE** for checkpoint choice. It reached epoch 30, so this cap may still limit learning. No architecture 4 setting was selected from development scores.

## Results on the 1,000-image development sample

| Model | Macro-F1 | Macro-recall | Accuracy | Concept error / train IQR |
|---|---:|---:|---:|---:|
| Frozen Swin image-only teacher | **0.959** | 0.952 | 0.973 | — |
| Undistilled Swin shared-attention CBM | 0.589 | 0.588 | 0.720 | **0.346** |
| **Distilled Swin shared-attention CBM** | **0.732** | **0.722** | **0.834** | 0.352 |
| Directly measured concepts through the same class head | 0.763 | 0.794 | 0.790 | 0 |
| Earlier whole-image CLIP MLP CBM, different encoder | 0.808 | 0.822 | 0.842 | 0.269 |

The **+0.143 macro-F1** gain over the undistilled, same-capacity CBM had a **+0.097 to +0.205** percentile interval from 2,000 paired resamples of the 12 development station-days. This describes uncertainty across those sampled days **conditional on one training seed and one 1,000-image subset**; it does not establish a full-dataset or cross-instrument gain. Teacher–student decision agreement rose from **0.731 to 0.845**.

The largest class-F1 gains were *Prorocentrum redfieldii* (**0.410→0.898**), *Thalassionema* (**0.360→0.758**), and Cryptophyceae (**0.448→0.818**). *Scrippsiella* fell from **0.298 to 0.227**. The full class table and confusion matrix are in `metrics.json` and `diagnostics.json`.

## Did the concepts remain trustworthy?

Concept prediction did **not** improve overall. The distilled model's source-validation standardized concept MSE was **0.387** at its best epoch, versus **0.369** for the undistilled model. Its development concept error was 0.352 versus 0.346. Four concepts improved slightly, while seven worsened; the largest degradation was minor-axis length (+0.026 normalized MAE). The [learning curves](concept_learning_curves.png) show this consistent concept-loss gap.

Replacing **all 11** predicted values with published measurements changed macro-F1 from **0.732 to 0.763**, but changed accuracy from **0.834 to 0.790**: **98 wrong decisions were corrected and 142 correct decisions were broken**. Macro-F1 rose because the correction helped some underrepresented classes despite breaking more individual decisions. Thus the intervention result is mixed; it does **not** satisfy a simple “more fixed than broken” usefulness claim. Replacing only minor-axis length broke 40 more decisions than it corrected, while mean gray level fixed 8 more than it broke.

Ten-bin expected calibration error rose from **0.348** for the undistilled CBM to **0.429** for the distilled CBM; the image-only teacher's was **0.010** on this subset. **236/1,000** distilled predictions had eccentricity, solidity, or extent outside their documented 0–1 bounds. Applying fixed clipping barely changed macro-F1 (**0.732→0.730**).

A diagnostic class probe fitted to *prediction errors* (predicted minus measured concepts) reached **0.380 macro-F1** for the distilled model versus **0.349** for the undistilled model. This raises a class-information leakage concern. It is **not proof** of an illicit hidden bypass: class-specific measurement errors can also be predictable, and both deployed models expose only the 11 numbers. Combined with weaker concept fidelity and mixed interventions, it prevents a strong explanation claim.

## Compute and reproducibility

Training and evaluation on the already cached Swin features took **42 seconds** on the local RTX 4050. The prior shared 6,000-image feature cache occupies about **0.84 GiB** and was not extracted again. C: retained **13.08 GiB free**, above the 10 GiB safety floor. The run stores configuration and input hashes, best/latest checkpoints, 30 epoch records, predicted concepts, metrics, paired diagnostics, a plot, package versions, source hashes, and completion status. Reloading `best.pt` reproduced every stored concept value exactly (maximum absolute discrepancy **0**). The architecture test suite passes.

## Decision

**Keep distillation as a useful but conditional ablation; do not lock it as the final glass-box architecture.** It improves classification substantially over the matching Swin CBM, but it remains below the 0.959 image-only teacher and the earlier 0.808 CLIP MLP CBM. More importantly, accuracy improved while concept error and calibration worsened, and measured-concept replacement broke more individual decisions than it fixed. The 11-concept information gate remains failed. The clearest next scientific task after the bounded lineup trials is a better validated concept ontology and intervention protocol, not simply more teacher pressure.

Architecture 5 in the approved sequence is a strict post-hoc PCBM. It has **not** started; the user's stage-by-stage instruction requires permission before it begins.
