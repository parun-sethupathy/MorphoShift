# MorphoShift architecture 1: spatial Swin CBM bounded pilot

**Date:** 7 November 2026  
**Decision:** Architecture 1 is complete at the **bounded, one-seed feasibility** level. The concept-specific local-attention version does **not** earn a lock or a full three-seed run on the present 11-concept Med task. Architecture 2 has not started.

## Why this was a bounded run

The frozen MedPlanktonSet split has 27,385 training, 9,598 development, and 11,223 reserved images. Repeating the 11-measurement direct-input check on the same split produced **0.803 macro-F1 with balanced logistic** and **0.798 with an additive EBM**, exactly reproducing the previous scores. The predeclared information gate was **0.867**, within 0.10 of the 0.967 image-only reference. It failed. These scores are evidence about this chosen concept set and these class heads, not a mathematical upper bound for every possible ontology or classifier. The frozen manifest contains reserved-image metadata, but no reserved images were opened or scored.

The approved plan therefore calls for one bounded seed per proposed architecture, without costly repeats until the concept set is redesigned. This report covers only architecture 1.

## Architecture and protocol

```
Med ROI image + original crop dimensions
    → frozen ImageNet Swin-T → 14 × 14 × 384 feature grid
    → one of three concept predictors:
         pooled global readout
         one shared spatial-attention map
         separate spatial-attention map for each concept
    → 11 named, published V2/V4 image measurements
    → sparse one-vs-rest linear class head → 15 classes
```

The local and shared attention models each have **8,481 trainable parameters**; the pooled model has **4,257**. All three receive identical frozen feature maps, original crop dimensions, concept targets, source-day split, optimizer (AdamW at 1e-4), 30-epoch cap, and patience 7. The class head receives **only 11 predicted concept values** at inference; there is no image-to-class bypass. Its 15 linear class equations have 140 nonzero weights out of 165, so the penalty produced limited sparsity.

The fixed seed-42 pilot sampled **4,000 source training images from 30 station-days**, **1,000 source validation images from 9 other station-days**, and **1,000 Med development images from 12 station-days**, stratified across all 15 classes. This is a subset experiment. Its scores must not be presented as full-split benchmarks. The source-day groups are disjoint, and no reserved Med images or DA FlowCam images entered the run. The source split SHA-256 is `cee2fa301502a8a16815a19f0e1f8afd04064cb20642797c920afd6131700161`.

The sparse class head was trained on directly measured training concepts so that replacing predictions with measurements has a clear interpretation. The first sparse multinomial solver hit its iteration limit; its provisional scores are retained in `metrics.json` but **not used for the decision**. The same converged sparse one-vs-rest solver was fitted for every saved encoder without retraining or selecting a model from development scores. Its maximum iteration count was 35 of 2,000; authoritative class results are in `head_refit_ovr/metrics.json`.

## Results on the 1,000-image Med development sample

| Model | Predicted-concept macro-F1 | Macro-recall | Accuracy | Mean concept MAE / training IQR | All-11 measured replacement macro-F1 |
|---|---:|---:|---:|---:|---:|
| Matched image-only head | **0.959** | 0.952 | 0.973 | — | — |
| Pooled CBM | 0.481 | 0.500 | 0.637 | 0.375 | 0.763 |
| Shared-attention CBM | **0.589** | 0.588 | 0.720 | **0.346** | 0.763 |
| Local-attention CBM | 0.507 | 0.538 | 0.664 | 0.348 | 0.763 |

The measured-concept replacement corrected **236** wrong local-model decisions and broke **110** previously correct decisions. It was beneficial for this measured-trained head, but the published measurements are algorithmic proxies, not independent expert corrections. The local head still finished far behind the image-only reference. Its largest normalized concept errors were component count (0.510), eccentricity (0.474), and area (0.419).

The parameter-matched local model was **0.082 macro-F1 below shared attention**. A paired bootstrap resampling the 12 development station-days gave a 95% percentile interval of **−0.106 to −0.053** for local minus shared. This interval conditions on one trained seed and one sampled development subset; it does not settle performance after a new ontology or full-data training. Local attention improved some texture measurements but worsened area prediction, and three classes had zero local-model F1 while shared attention recognized some of their images.

**Physical-range audit:** 216 of the 1,000 local-model images had at least one predicted eccentricity, solidity, or extent outside its valid 0–1 range (shared: 241; pooled: 131). Applying the same fixed 0–1 clipping to all three changed local macro-F1 only from **0.507 to 0.508** and shared from **0.589 to 0.588**. Invalid numeric outputs need a future bounded-output design, but clipping does not explain the local-versus-shared gap here.

## Learning and resource checks

The 1,000-image extraction check processed about **93 images/second** on the RTX 4050 and projected 0.018 hours for this 6,000-image subset. The frozen spatial cache occupies **0.841 GiB**; C: had **10.908 GiB free** after the run, above the 10 GiB floor. A replayed batch-128 local-head training step used **0.059 GiB peak allocated GPU memory** for the small head on cached maps; the extraction pilot recorded **0.144 GiB** for the frozen encoder pass. These are allocated-memory readings, not whole-system GPU occupancy.

All three heads improved concept loss throughout the 30 epochs; each selected its final epoch. The cap therefore limits how strongly this pilot can reject the architecture. The source-validation concept MSE at epoch 30 was pooled 0.470, shared 0.369, local 0.402. The [learning-curve plot](concept_learning_curves.png) shows both training and source-validation losses.

## Interpretation and next decision

**This result does not support local attention as the main MorphoShift contribution on the current Med ontology.** Shared attention matched or slightly beat its concept error and classified better with the same parameter count. More image-model capacity alone is unlikely to close the large gap while the tested named measurements carry substantially less class information than the image features. The positive proxy intervention is useful, but does not offset the poor uncorrected score.

The next authorized architecture in the five-lineup plan is **CLIP-CBM with an AdaCBM-style adapter**, including plain CLIP-CBM as its within-lineup control. Per the user's stage-by-stage instruction, that trial awaits explicit permission. Any eventual cross-device claim still requires the separate DA V3 human-concept reliability pilot and CytoSense → IFCB evaluation; neither has been done here.

## Reproduction record

- Code: `spatial_arch1.py`, `analyze_spatial_arch1.py`, and `tests/test_spatial_arch1.py` in the Med acceptance folder.
- Full-split oracle recheck: `runs/014_oracle_recheck/`.
- This run: `config.json`, `sample_manifest.csv`, spatial cache, best/latest checkpoints, epoch histories, matched image baseline, original solver results, converged class-head results, paired analysis, and resource check.
- Five unit checks passed, including concept-only output shape, source-day isolation, published-feature joins, concept-only sparse-class-head input, and physical-range clipping.
- No new dataset download, no source image move, no Med reserved test, no DA FlowCam evaluation.
