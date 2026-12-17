# MorphoShift architecture 2: CLIP-backed named-concept CBM

**Date:** 7 November 2026  
**Status:** Completed as the predeclared **bounded, one-seed feasibility trial**. No Med reserved images or DA FlowCam images were evaluated. Architecture 3 has not started.

## Question and result in plain terms

Can a frozen CLIP image encoder learn the 11 named plankton measurements, and does a small AdaCBM-style adapter improve on a plain CLIP-backed CBM?

**CLIP is a useful image encoder here. The adapter itself has not shown a specific advantage.** After fixing an input-scaling defect, a simple closed-form linear probe matched the adapter's class score, and a parameter-matched ordinary MLP beat it. The best class result still failed the glass-box intervention check: replacing predicted measurements with the published values broke more correct decisions than it repaired.

The full-split direct-measurement information gate remains failed: additive EBM macro-F1 **0.798 < 0.867**. For that reason this is one seed on a fixed subset, not a three-seed or final-test benchmark.

## Exactly what was compared

```
Same 6,000 Med ROI images as architecture 1
    → frozen OpenAI CLIP ViT-B/16 (OpenCLIP 4.2.1, 224-pixel preprocessing)
    → 512-dimensional image embedding + original crop dimensions
    → one of:
         plain supervised linear concept probe (5,665 parameters)
         residual 128-wide AdaCBM-style adapter + concept readout (138,401)
         non-residual MLP concept control (137,611)
         closed-form Ridge concept control (alpha 10)
    → the same 11 named V2/V4 measurements
    → the exact same measured-concept sparse class head from architecture 1
    → 15 plankton classes
```

The main probes are **adaptations**, not reproductions of published CLIP-CBM or [AdaCBM](https://papers.miccai.org/miccai-2024/045-Paper3895.html). They predict numeric, dataset-published measurements from [OpenCLIP](https://github.com/mlfoundations/open_clip) image features. The original AdaCBM places an adapter between CLIP and a concept bottleneck; its full concept-discovery and text pipeline was not copied. A separate fixed-prompt diagnostic uses CLIP's text encoder and training-only Ridge calibration. It is **not zero-shot** and is not an architecture contender. The proposed CSS-VL-CBM-style few-label ablation was not run: the available targets are algorithmic continuous measurements, without independently checked human concept labels for that method's intended alignment test.

All trained concept predictors used only measurement targets, with no class loss, frozen CLIP weights, AdamW at 1e-4, and a 30-epoch maximum. Input scaling was fitted on the 4,000 source-training images only and applied to all roles. The original unscaled run is retained for audit: its plain probe was badly undertrained at **0.027 macro-F1** because unit-length CLIP embeddings and raw crop dimensions had very different scales. Results below come from the corrected `scaled_rerun/` and use the same 4,000 source train, 1,000 disjoint source validation, and 1,000 Med development images as architecture 1. The 15 classes and station-day groups are unchanged. All neural models chose epoch 30, the training cap.

## Results on the same 1,000-image development subset

| Model | Macro-F1 | Macro-recall | Accuracy | Mean concept MAE / train IQR | All-11 measured replacement: corrected / broken |
|---|---:|---:|---:|---:|---:|
| CLIP image-only reference | **0.956** | 0.948 | 0.965 | — | — |
| Fixed text prompts + trained calibration | 0.304 | 0.317 | 0.437 | 0.494 | diagnostic only |
| Source-scaled plain linear probe | 0.726 | 0.737 | 0.782 | 0.333 | 117 / 109 |
| Closed-form Ridge probe | 0.781 | 0.796 | 0.822 | 0.298 | 74 / 106 |
| AdaCBM-style residual adapter | 0.779 | 0.796 | 0.812 | 0.294 | 83 / 105 |
| Parameter-matched non-residual MLP | **0.808** | 0.822 | 0.842 | **0.269** | 51 / 103 |
| Directly measured concepts through the same class head | 0.763 | — | — | 0 | — |

The MLP is within **0.6%** of the adapter's trainable parameter count. It outperformed the adapter by **0.030 macro-F1** and had lower normalized concept error. The Ridge probe, which avoids the 30-epoch optimizer limit, matched the adapter's class score. These controls mean an adapter-specific performance claim is unsupported.

The MLP's weakest class F1 scores were **0.395** for *Chaetoceros curvisetus/pseudocurvisetus* and **0.483** for *Pyramimonas*; the aggregate 0.808 does not mean all taxa were recognized well. The matched CLIP image-only score (0.956) was close to architecture 1's matched Swin image-only score (0.959) on the same sampled images.

The paired station-day bootstrap (12 development groups, 2,000 resamples) gave adapter minus plain **+0.053 macro-F1**, 95% interval **−0.030 to +0.094**; adapter minus Ridge **−0.002**, interval **−0.066 to +0.028**; and MLP minus adapter **+0.030**, interval **+0.006 to +0.064**. These intervals condition on a single training seed and the sampled 1,000-image subset. They are not full-dataset or cross-device confidence intervals.

## Concept faithfulness and intervention audit

The adapter reduced normalized concept error relative to the trained plain probe (0.294 versus 0.333), but its **all-concept replacement lowered class macro-F1 from 0.779 to 0.763**. The stronger MLP fell from **0.808 to 0.763**. That is a failure of intervention usefulness for these model/head combinations, even though the replacement values are the dataset's own published measurements. The plain probe was the only trained CLIP head with slightly more corrections than breakages. Single-concept replacements were mixed; for the adapter, correcting texture entropy and solidity helped most, while area and texture contrast broke more decisions than they fixed.

Out-of-range predicted geometry values remain common: **204/1,000** adapter images and **171/1,000** MLP images had at least one eccentricity, solidity, or extent outside 0–1. Fixed physical clipping barely changed macro-F1. Ten-bin expected calibration error was high for the shared class head: **0.428** on adapter predictions, **0.457** on MLP predictions, and **0.420** even on directly measured concepts. These probabilities are not ready for confident decision support.

A diagnostic classifier trained only on prediction residuals (predicted minus measured concepts) reached **0.079 macro-F1 for the adapter** and **0.090 for the MLP** on development images. This does not show a strong standalone class signal in the residuals. It also does not prove absence of leakage: the above-oracle scores and harmful interventions still require study, and published algorithmic measurements are not independent biological truth.

## Compute, storage, and integrity

- Frozen CLIP extraction: **6,000 images in 47.5 seconds**, about 106 images/second at the 1,000-image pilot; peak allocated GPU memory **0.361 GiB**; embedding cache **6.1 MB**.
- The CLIP ViT-B/16 checkpoint is **598,599,478 bytes**, SHA-256 `52bdba61c0cb19e034fc891b15e6f15291d4c06dcceae69b772776c7bc9f8b35`. A Windows Hugging Face cache-link error occurred after download; loading the verified local blob directly succeeded. The package and public weights were downloaded; source images were not uploaded.
- To preserve the 10 GiB free-space floor, the prior **regenerable** 4,465,112,192-byte DA Swin spatial feature cache was removed after recording SHA-256 and regeneration inputs in `storage_action.json`. DA source images, the frozen manifest, Swin weights, prior checkpoints, and results remain. C: had about **13.69 GiB free** at the final check.
- Both source-only input scalers, the common 11-input class head, all best/latest neural checkpoints, concept predictions, fixed prompts, metrics, paired analysis, per-concept interventions, learning curves, and the pinned Python environment are stored in this run folder.

## Decision for architecture 2

**Do not lock the AdaCBM-style adapter.** The current evidence says frozen CLIP features are useful, but the adapter does not beat an optimized linear probe or a parameter-matched MLP in a way that supports an adapter-specific method claim. The best concept predictor remains far below the image-only reference and fails the all-concept intervention test. Med is one IFCB instrument; this experiment cannot establish microscope-shift robustness.

The next scientific improvement is a richer, independently credible concept ontology and a concept-head training rule that tolerates replacement with measured values. The five-lineup plan still calls for a bounded trial of **architecture 3, the DCBM-inspired region CBM**. Per the user's one-at-a-time instruction, that trial waits for permission.

## Files and verification

- Main code: `clip_arch2.py`; paired and intervention analysis: `analyze_clip_arch2.py`; tests: `tests/test_clip_arch2.py`.
- Corrected results: [`scaled_rerun/metrics.json`](scaled_rerun/metrics.json), [`paired_analysis.json`](scaled_rerun/paired_analysis.json), [`intervention_diagnostics.json`](scaled_rerun/intervention_diagnostics.json), and the [learning curves](scaled_rerun/concept_learning_curves.png).
- The original unscaled results remain in the parent `metrics.json` and are excluded from the model comparison.
- Five architecture-2 unit tests passed. The Med reserved set and DA FlowCam remain sealed for evaluation.
