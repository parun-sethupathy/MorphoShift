# MorphoShift architecture 5: strict post-hoc concept bottleneck

**Date:** 8 November 2026  
**Status:** Completed as a bounded, one-seed MedPlanktonSet trial. **Decision: no PCBM-specific advantage or architecture lock.**

## What this trial asked

Can concept directions learned *after* freezing the image encoder replace a trainable concept network, while keeping every final prediction inside the same 11 named-measurement bottleneck?

The answer depends on how the post-hoc projection is made. **CAV-style high/low concept directions scored 0.435 macro-F1** with the common measured-trained class head. A direct **Ridge projection scored 0.801**, close to architecture 2's 0.808 CLIP MLP control, but the Ridge method is a linear numeric-concept probe rather than a faithful reproduction of the original PCBM procedure. Neither result supports a new PCBM method claim, and the Ridge model's concept replacements broke more correct classifications than they fixed.

The [original PCBM paper](https://openreview.net/pdf?id=nA5AZ8CEyow) learns concept activation vectors (CAVs) from positive and negative examples in frozen image features, then trains a sparse class predictor on concept projections. It also describes PCBM-h, which adds a sequential image-feature residual to recover accuracy. Our measurements are **continuous**, so defining “high” and “low” examples from source-training quartiles and calibrating their CAV margins to numeric values is an **adaptation**, not an exact reproduction.

## Frozen protocol and models

The same architecture 1 manifest was used: **4,000 source-training images from 30 station-days**, **1,000 source-validation images from 9 disjoint days**, and **1,000 Med development images from 12 days**, covering 15 classes. The full split remains 27,385 training, 9,598 development, and 11,223 reserved images. Manifest SHA-256: `b14f9b21c6b3930b659923d89beb7993be47901f25beadb9f92cf0bd1bba1e5e`. No reserved Med or DA FlowCam images were used.

```
frozen ImageNet Swin-T feature grid → pooled 384 features + 2 crop dimensions
    → CAV bank: 11 source-trained high/low directions + numeric calibration
       or Ridge bank: 11 direct linear numeric predictions
    → 11 named V2/V4 measurements
    → frozen sparse class head trained on directly measured source concepts
    → 15 classes
```

For each CAV, the bottom and top source-training quartiles supplied negative and positive examples to a linear SVM (`C=0.1`). A one-dimensional Ridge calibration (`alpha=10`) mapped its margin into the numeric measurement scale using **source-training rows only**. No plankton class labels entered either concept bank. The Ridge control fitted one linear projection from the same frozen features to the same 11 numeric targets. Its regularization strength, **100**, was selected by standardized concept MSE on **source validation only** from the fixed grid 1, 10, 100, 1000. Development labels did not choose any setting.

The main class head is the exact saved, 11-input, measured-concept-trained sparse OvR head used by architectures 1 and 4. This preserves the comparison and makes measured-concept replacements interpretable. A **secondary**, more PCBM-like class head was fitted on each bank's *predicted* source-training concepts and reported separately. It is not eligible for the common-head ranking because it changes the class-head training policy. In every strict variant, inference still routes through only the 11 named numbers.

The V2/V4 concepts are published **algorithmic image measurements**, not independent expert annotations. Their numeric estimates use the same log transforms as the earlier trials. The predeclared full-split direct-concept EBM gate remains failed (**0.798 < 0.867 macro-F1**), so this is a one-seed subset experiment, not a full training run.

## Development results on the same 1,000 images

| Route | Macro-F1 | Macro-recall | Accuracy | Mean concept MAE / train IQR | All-11 replacement: corrected / broken |
|---|---:|---:|---:|---:|---:|
| **CAV bank + common measured-trained head** | 0.435 | 0.464 | 0.586 | 0.379 | **292 / 88** |
| **Ridge bank + common measured-trained head** | **0.801** | **0.805** | **0.840** | **0.268** | 52 / 102 |
| CAV bank + projection-trained head, secondary | 0.722 | — | — | 0.379 | 84 / 268 |
| Ridge bank + projection-trained head, secondary | 0.770 | — | — | 0.268 | 48 / 139 |
| Earlier CLIP MLP CBM, different encoder | 0.808 | 0.822 | 0.842 | 0.269 | 51 / 103 |
| Direct measurements through common head | 0.763 | 0.794 | 0.790 | 0 | — |
| Frozen Swin image-only control | 0.959 | 0.952 | 0.973 | — | — |

The CAV directions separated source-validation **high versus low** examples well: ROC-AUC ranged from **0.887** for component count to **above 0.99** for most measurements. That does **not** imply accurate numeric estimates across the middle of the range. CAV mean normalized concept error was 0.379, versus 0.268 for Ridge. Its predicted concepts had a median training standard deviation **84%** of measured values, versus **91%** for Ridge. Fitting a new class head to the CAV projections recovered some task performance (0.722), but then replacing those projections with direct measurements reduced macro-F1 to **0.533** and broke **268** correct decisions. This is a scale and intervention mismatch, not a successful white-box fix.

The Ridge control scored **0.801**, but replacing all its predicted concepts with measurements reduced macro-F1 to **0.763** and accuracy to **0.790**. It corrected 52 wrong decisions and broke 102 correct ones. Its 10-bin expected calibration error was **0.454**; **172/1,000** images had at least one predicted 0–1 geometry ratio outside range. Fixed clipping changed macro-F1 only to **0.798**. A diagnostic classifier trained on Ridge prediction errors alone reached **0.105 macro-F1**, far lower than the CAV error probe's **0.474**; neither number proves or disproves semantic leakage.

Paired bootstrap resampling of the **12 development station-days** 2,000 times gave Ridge minus CAV **+0.366 macro-F1** (95% percentile interval **+0.290 to +0.428**). Ridge minus the prior CLIP MLP was **−0.008** (interval **−0.046 to +0.028**). These intervals condition on one seed and this sampled development subset; they do not settle full-data or cross-device performance.

## The residual accuracy reference

A separate **PCBM-h-style** linear residual was trained *after freezing* the CAV concept bank and common class head. It adds pooled Swin image features directly to the class scores and reached **0.955 macro-F1**, close to the 0.959 image-only control. This is exactly the kind of accuracy recovery a residual path can provide. It has a **direct image-to-class bypass**, so it is explicitly **ineligible** for the strict human-named glass-box selection. Its best epoch was 26, selected by source-validation cross-entropy; it has 5,805 trainable residual parameters. Its checkpoint and results live under `hybrid_reference/`.

## Compute, stored evidence, and decision

Architecture 5 reused the prior frozen Swin feature cache. The CAV and Ridge fits plus class evaluation took **2.9 seconds after feature pooling**; the PCBM-h-style residual trained and evaluated in **3.7 seconds** on cached features. No new image extraction or dataset download was needed. This run stores fitted concept banks, both class-head policies, predicted numeric concepts, metrics, paired diagnostics, the [selected-results chart](five_lineup_scores.png), and the excluded residual reference.

The final reload audit found that the first CAV-bank file was serialized under Python's `__main__` module and could not load in a fresh process. It was re-saved under its importable module without refitting. The [repair record](artifact_repair.json) preserves both hashes. Fresh-process loading now passes; the reloaded bank's development class decisions are identical to the saved run (maximum numeric concept difference from the float32 cache: **0.0000077**). Ridge and the hybrid checkpoint also passed reload checks.

**Do not lock CAV-PCBM.** The CAV direction test looks strong on extreme measurements, but the common-head classifier is weak; the better projection-trained version fails concept replacement badly. **Keep the Ridge projection as a simple provisional baseline**. Its 0.801 score is competitive with the prior CLIP MLP on this subset and its concept error is low, but the harmful interventions and failed concept-information gate prevent a final explanatory-model claim. PCBM-h's 0.955 is an accuracy reference only.

The five-lineup synthesis is in [`FIVE_LINEUP_DECISION.md`](FIVE_LINEUP_DECISION.md). Med's reserved test, DA FlowCam, and the proposed DA cross-device comparison remain untouched by this trial.
