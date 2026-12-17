# MorphoShift pre-lock: bounded concept repair

**Run date:** 8 November 2026  
**Decision:** **NO LOCK — information gate failed.** The revised measurements helped, but the measured-concept classifier still fell short of the predeclared standard. No new image-to-concept architecture was trained in this run.

## Question and fixed protocol

The five earlier architecture pilots could not justify a model lock because the original 11 named measurements carried too little 15-class information: directly measured inputs gave an additive EBM **0.7983 macro-F1**, versus a required **0.867** on the full MedPlanktonSet development split. The image-only reference on that same full split was **0.967**. This run asked whether one small, label-blind expansion of documented measurements could clear the gate before spending more GPU time.

The station-day split remained fixed: **27,385 training**, **9,598 development**, **11,223 reserved** images, with 42, 13, and 17 station-day groups respectively. This is a selected **15-of-139-category** task. Med source ZIPs were read-only. The reserved set and DAPlankton FlowCam were never scored. Split SHA-256: `cee2fa301502a8a16815a19f0e1f8afd6131700161`.

## Measurements and audit

The original 11 measurements were held fixed. We added five named IFCB algorithmic measurements, selected by [dataset description](https://www.nature.com/articles/s41597-025-05973-y.pdf), [feature definitions](https://github.com/hsosik/ifcb-analysis/wiki/feature-file-documentation), and **source-training-only** range/redundancy screens before using class scores:

| Added concept | Plain meaning | Main limitation |
|---|---|---|
| Mirror asymmetry / span | Difference after left-right reflection, adjusted for particle span | V2 asymmetry divided by V4 span; cross-version comparability is unverified |
| Half-turn asymmetry / span | Difference after 180° rotation | Same cross-version limitation |
| Quarter-turn asymmetry / span | Difference after 90° rotation | Same cross-version limitation |
| Gray-level skew | Whether the particle's grayscale values lean toward dark or bright | Depends on image processing and contrast |
| Estimated biovolume | IFCB's algorithmic estimate of 3-D particle volume | Not directly observed biological volume |

All selected train/development ROI names joined one-to-one to the V2 and V4 tables and matched their published categories. All five additions were finite, had nonzero source-training interquartile range, and had absolute source-training Spearman correlation **below 0.95** against prior/retained concepts. The 15-image source-training quantile panel passed a plausibility screen; it does **not** create expert concept ground truth. Definitions and selection were frozen in `frozen_concepts.json` before the outcome fit. The source ZIP and split hashes were checked again before fitting. C: remained about **15.7 GiB free**, above the 10 GiB floor.

## Full-split development results

Same additive EBM settings and class weighting as the old run; balanced logistic is a second fixed head. Higher is better. The old-11 EBM score reproduced **exactly**, satisfying the pipeline-consistency check.

| Directly measured concepts | Additive EBM macro-F1 | Balanced logistic macro-F1 | EBM accuracy |
|---|---:|---:|---:|
| Original 11 | 0.7983 | 0.8030 | 0.7979 |
| Expanded 16 | **0.8468** | **0.8458** | **0.8464** |
| Predeclared information gate | **0.8670** | — | — |
| Full-split image-only reference (earlier run) | **0.967** | — | — |

The EBM gained **0.0485 macro-F1** but remained **0.0202 below the gate** and about **0.120 below image-only**. On the 9,598 development images, the expansion fixed **685** decisions that the old EBM missed and broke **219** it had right. A paired bootstrap sampling the **13 station-day groups** gave a **0.041 to 0.067** interval for the macro-F1 gain. This quantifies the within-split comparison conditional on these trained models, not seed variation or transfer to a new microscope.

Every class gained F1, but gaps remain. Expanded F1 is **0.489** for the Chaetoceros curvisetus/pseudocurvisetus grouping and **0.675** for Pyramimonas. Expanded recall is **0.720** for broad Chaetoceros spp. and **0.762** for Leptocylindrus. The largest remaining confusion is broad Chaetoceros spp. predicted as the curvisetus/pseudocurvisetus grouping (**365 images**); Leptocylindrus predicted as Proboscia/Rhizosolenia follows (**193**). Full per-class scores, confusion matrices, and development predictions are saved locally.

## Decision and interpretation

The five measurements add genuine useful information under the fixed comparison, but **they do not satisfy the agreed information gate**. Therefore the conditional three-seed Swin Ridge/CLIP MLP image-to-concept trials and DA cross-device trial were **not run**. Running them now would turn a failed preregistered screen into architecture search on a repeatedly used development split. The old five-lineup **NO LOCK** decision remains in force.

This is a result about the tested 16 algorithmic concepts with fixed additive EBM/logistic heads. It is not proof that a strict plankton CBM is impossible, or that 0.847 is a universal ceiling. The development split has informed several prior experiments, so these are exploratory measurements, not an unbiased paper test. The source data contains one IFCB imaging setting, so this does not establish instrument robustness. The AI visual review does not verify concept labels independently. A read-only code review found no remaining actionable defects after provenance checks were added.

## Next research decision

The defensible next move is to **change the concept/task design before another architecture sweep**. For the same fine-grained 15-class target, define independently checkable concepts that address the remaining errors (for example chain arrangement, terminal structures, and cell spacing), and develop them inside the **training station-days** with a fresh internal holdout. Declare their measurement and reliability rules before touching the repeatedly used Med development split again. If such concepts cannot be audited without expert labels, narrow the taxonomic target and rerun matched image-only and CBM baselines as a **new task**, clearly separated from this one. The original **18 November 2026** pre-lock kill date makes a December full-paper cross-device claim especially unlikely unless these gates clear quickly. Do not unlock Med reserved or DA FlowCam to rescue the current score.

## Reproducibility files

- `PLAN.md`: predeclared stages and stop rules.
- `concept_repair.py`, `analyze_gate.py`: audit, fit, and paired analysis code.
- `candidate_audit.json`, `source_quantile_panel.png`, `VISUAL_REVIEW.md`, `frozen_concepts.json`: pre-score feature selection and visual screen.
- `gate_metrics.json`, `paired_analysis.json`, `development_predictions.csv`: outcome and error evidence.
- `old11_*.joblib`, `expanded_*.joblib`: fitted fixed-head models.

The local environment used Python 3.13, NumPy 2.2.6, pandas 3.0.5, Interpret 0.7.8, and scikit-learn 1.9.0. No source images were moved or uploaded.
