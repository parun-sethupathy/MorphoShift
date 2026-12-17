# MorphoShift architecture 3: DCBM-inspired region CBM

**Date:** 7 November 2026  
**Status:** Completed as a bounded, one-seed MedPlanktonSet feasibility trial. **Decision: no region-specific advantage demonstrated.** Architecture 4 has not started.

## Question and interpretation

Would looking at several image regions help the model predict the same 11 named plankton measurements better than looking at the whole image?

**In this pilot, no.** Starting from the same frozen CLIP Ridge concept predictor, a two-region correction reached **0.792 macro-F1**, while a similarly sized whole-image correction reached **0.795** on the same sampled development images. Their concept errors were nearly equal, with the region model slightly worse. Both remained below the previously trained whole-image CLIP MLP (**0.808**) and far below image-only CLIP (**0.956**). The region model's class score improved by 0.012 over its Ridge starting point, but that improvement was also achieved by the whole-image control.

The original [DCBM paper](https://proceedings.mlr.press/v267/prasse25a.html) discovers visual concepts from regions supplied by segmentation or detection foundation models. This trial **is not a DCBM reproduction**: it uses a lightweight, label-blind [SLIC](https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.slic) superpixel proposal and maps region evidence to our fixed, human-readable numeric concept names. It tests whether local region evidence helps under this laptop-sized protocol; it cannot establish how SAM2- or GroundingDINO-based DCBM would perform.

## Fixed data and region protocol

The full frozen Med split remains 27,385 training, 9,598 development, and 11,223 reserved images. The predeclared direct-measurement information gate was already failed: the 11-concept additive EBM reached **0.798 macro-F1**, below **0.867**. The approved five-lineup plan therefore limits each architecture to one bounded seed until the concept ontology is redesigned.

Architecture 3 reused exactly architecture 1's 6,000-image sample: **4,000 source training images from 30 station-days**, **1,000 source validation images from 9 separate days**, and **1,000 development images from 12 days**, covering all 15 classes. No reserved Med images or DA FlowCam images were opened or scored. The sample manifest SHA-256 is `b14f9b21c6b3930b659923d89beb7993be47901f25beadb9f92cf0bd1bba1e5e`.

For each image, SLIC divided the padded grayscale crop into approximately 16 regions. Regions were ranked by contrast from the corner-estimated background, adjusted for area. A **30-image, source-training-only** visual panel showed that the first two proposals commonly contained organism parts, while the third and fourth frequently contained background or halo fragments. The choice of **two regions per image** was written to `region_protocol.json` before development scoring. This screen checked whether the crops were useful inputs; it did **not** create or validate biological masks. Image labels played no role in proposing or ranking regions.

Across all 6,000 images, no proposal needed the predefined quadrant fallback. The selected pair contained a median **0.738 of the image's absolute contrast energy** (source training 0.756, source validation 0.688, development 0.720). This is an image contrast proxy, not an organism coverage or segmentation Dice score. The three [source QA panels](region_qa_01.png) and `region_qa.csv` preserve the visual check.

## Model and matched control

```
frozen CLIP ViT-B/16 whole-image embedding → fixed Ridge → 11 named concepts
                                            +
top-two SLIC crops → frozen CLIP embeddings → concept-specific region attention
                                            ↓
                                  corrected 11 named concepts
                                            ↓
                          same fixed sparse class head as architecture 1
                                            ↓
                                      15 classes
```

The region model learns only a small correction to the Ridge concept predictions. A matched control learns a correction from the **whole-image CLIP embedding** instead of region embeddings. Both started at zero correction, used only concept loss, used source-training-only feature scaling, and shared AdamW 1e-4, 30-epoch maximum, seed 42, and source-validation checkpoint selection. The region correction has **11,275** trainable parameters; the global control has **11,539**. Class labels were not used to train either correction. At inference the class head receives only the final 11 named concept values; no image or region feature bypasses the bottleneck.

The Ridge base and class head came from architecture 2's saved, same-sample training artifacts. The published V2/V4 numeric values are dataset algorithm outputs, **not independent expert concept truth**.

## Development results on the 1,000-image subset

| Model | Macro-F1 | Macro-recall | Accuracy | Mean concept MAE / train IQR | All-11 replacement: corrected / broken |
|---|---:|---:|---:|---:|---:|
| CLIP image-only reference | **0.956** | 0.948 | 0.965 | — | — |
| Whole-image CLIP MLP from architecture 2 | **0.808** | 0.822 | 0.842 | **0.269** | 51 / 103 |
| Ridge concept base | 0.781 | 0.796 | 0.822 | 0.298 | 74 / 106 |
| Ridge + matched global correction | **0.795** | 0.811 | 0.832 | **0.295** | 63 / 105 |
| Ridge + region-attention correction | 0.792 | 0.811 | 0.826 | 0.297 | 68 / 104 |
| Directly measured concepts through the same class head | 0.763 | — | — | 0 | — |

The region model's weakest per-class F1 scores were **0.386** for *Chaetoceros curvisetus/pseudocurvisetus* and **0.452** for *Pyramimonas*. Its largest normalized concept errors were component count (0.491) and eccentricity (0.475). Region attention on the separate source-validation images gave the highest-contrast crop mean weights of about **0.50–0.54** across concepts, close to an even split. Those weights do not support a strong concept-specific part selection claim, and attention itself is not a causal explanation.

## Paired uncertainty and intervention checks

Bootstrap resampling the **12 development station-days** 2,000 times gave:

| Comparison | Macro-F1 difference | 95% percentile interval |
|---|---:|---:|
| Region minus matched global correction | **−0.003** | −0.021 to +0.015 |
| Region minus Ridge base | +0.012 | −0.003 to +0.029 |
| Region minus whole-image MLP | −0.016 | −0.040 to +0.012 |

The region model's mean normalized concept error was **0.0019 higher** than the matched global correction, with a station-day bootstrap interval of **+0.0001 to +0.0041**. This is a small difference on one sampled split, but it gives no evidence that regions improve measurement prediction. The region model's source-validation MSE was slightly lower than the global control's (0.267 versus 0.272), which did not carry through to the held-out development concept error.

Replacing all 11 region-model predictions with the published measurements changed macro-F1 from **0.792 to 0.763**: **68** wrong decisions were corrected and **104** correct decisions were broken. Single-concept replacement was mixed and especially harmful for the perimeter-based shape ratio and area. About **207/1,000** development images had an out-of-range predicted eccentricity, solidity, or extent; fixed 0–1 clipping changed macro-F1 from 0.792 to 0.790. Ten-bin expected calibration error was **0.444**, versus **0.420** when the head received measured values. A diagnostic using only the region model's prediction residuals reached **0.067 macro-F1**, offering no strong standalone class-signal evidence; that does not prove faithful interventions.

These checks use algorithmic proxy replacements. They are not human intervention experiments or evidence of real-world causality.

## Compute and stored evidence

- Region extraction took **771 seconds** for 6,000 images on the local RTX 4050. The first 1,000 ran at **11.2 images/second** and projected far below the 12-hour cap. The two-region cache is **12.3 MB**; peak allocated GPU memory during extraction was **0.361 GiB**.
- Correction training and evaluation took **6.4 seconds** for the global control and **7.2 seconds** for the region model on cached features. The selected checkpoints were epochs **30** and **29**, respectively. C: retained about **16.29 GiB free**, above the 10 GiB floor.
- The run folder contains the frozen region protocol, three source QA panels, extraction statistics, region embeddings, source-only scaler, best/latest checkpoints, epoch metrics, concept predictions, [paired analysis](paired_analysis.json), [intervention diagnostics](intervention_diagnostics.json), the [learning curves](concept_learning_curves.png), and `environment.txt`.

## Decision and next stage

**Do not lock this region method.** Its gain over the Ridge starting point can be explained by extra trainable capacity: the matched whole-image correction did at least as well. The all-concept intervention still harmed decisions, and the fixed 11-measurement bank still fails the full-split information gate. A stronger foundation-model region proposal could be a future separate experiment, but this run provides no reason to spend that cost before improving concept definitions.

The next lineup in the approved plan is **architecture 4: a teacher-distilled, strictly named-concept CBM**. Per the user's one-lineup-at-a-time instruction, it awaits permission. No architecture beyond 3 was trained in this run.
