# MorphoShift: decision after five bounded architecture trials

**Date:** 8 November 2026  
**Decision: NO LOCK.** The five planned lineups have each received the bounded MedPlanktonSet trial allowed after the predeclared concept-information gate failed. This is a decision about the *current 11-measurement setup*, not a claim that CBMs cannot work for plankton.

## What was actually compared

Every figure below is macro-F1 on the **same 1,000-image Med development subset**, drawn from 12 station-days. Source training used 4,000 images from 30 days and source validation 1,000 from nine other days. The runs used one seed, 42. Med's reserved images and DAPlankton FlowCam were not scored. These are **within-Med station-day** results, not a cross-microscope MorphoShift benchmark. The full-split, directly measured 11-concept EBM information check was **0.798**, below its **0.867** gate; that full-split score is not directly comparable with the subset scores below.

| Lineup | Proposed strict CBM | Matched or useful control | What it establishes |
|---|---:|---:|---|
| 1. Swin local attention | **0.507** | Shared attention **0.589** | Concept-specific local attention did worse than equal-size shared attention. |
| 2. CLIP + AdaCBM-style adapter | **0.779** | Plain **0.726**; Ridge **0.781**; same-size MLP **0.808** | CLIP features help, but no adapter-specific gain over simpler controls. |
| 3. DCBM-inspired region correction | **0.792** | Equal-size whole-image correction **0.795** | The SLIC region path showed no region-specific gain. This is not a DCBM reproduction. |
| 4. Teacher-distilled Swin CBM | **0.732** | Undistilled shared attention **0.589** | Distillation gained 0.143, while concept error and calibration worsened. |
| 5. CAV-style post-hoc PCBM | **0.435** | Direct linear Ridge projection **0.801** | High/low concept directions do not give precise enough numeric concepts for the common head; Ridge is a strong simple control. |

The **0.808 CLIP MLP** is the largest strict-bottleneck class score in this table; **0.801 Ridge** is close, with a paired station-day interval of **−0.046 to +0.028** for Ridge minus MLP. The matched Swin image-only score was **0.959**, leaving a large classification gap. The separate PCBM-h-style residual scored **0.955**, but it directly uses image features to predict classes and is **not a strict CBM**. The [chart](five_lineup_scores.png) highlights selected models and controls; the table above identifies each proposed method explicitly.

## Why there is no lock

1. **The predeclared information gate failed.** Under the stated sparse/EBM concept-head policy, 11 directly measured concepts missed the 0.867 threshold. This is evidence about the tested concept set and heads, not a universal upper bound on all possible concepts or nonlinear class models.
2. **No proposed method beat its own strong control while preserving concept quality.** The local, adapter, region, and CAV mechanisms each failed their matched comparison. Distillation improved class labels, but worsened concept fidelity.
3. **Interventions are not reliably useful.** For the strongest strict models, replacing predicted concepts with published measurements broke more correct image decisions than it fixed: CLIP MLP **51 corrected / 103 broken**; Ridge **52 / 102**. A projection-trained PCBM-style CAV head scored 0.722 but had **84 / 268**. These replacements use algorithmic proxies, not independently verified expert truth, so even a positive replacement count would be limited evidence.
4. **The central cross-device claim remains untested.** Med supplies one image-acquisition setting for these trials. DA's separate V3 human-concept reliability check and CytoSense → IFCB training/development test have not been completed for these lineups. Med and DA concept targets are different tasks and cannot be pooled as one score.
5. **One seed and a subset are not a paper benchmark.** The station-day bootstrap intervals account for sampled development days conditional on the trained model; they do not capture training-seed, full-dataset, or microscope-shift variation.

## What to keep and what to do next

**Keep two engineering baselines:** the CLIP MLP concept predictor and the simpler-to-fit Swin Ridge numeric projection. Their similar subset class scores make Ridge a sensible first comparator when the concept definitions change; the CLIP MLP tests whether extra concept-predictor capacity adds real value. Keep distillation as a declared ablation because it raised class accuracy, with explicit leakage and intervention checks. Do not carry CAV-PCBM, SLIC regions, or local attention forward in this phase merely because they are newer or more complex.

The next bounded work should be a **concept-ontology repair**, not an architecture lock:

1. Define a small set of additional named, independently checkable plankton measurements from documented image evidence. Audit their units, plausibility, redundancy, and failure cases without using reserved images or the DA FlowCam reserve. Do not restart unreliable AI polygon tracing as ground truth.
2. Recheck the direct-measurement oracle and grouped validation. If the concept bank still fails the agreed information threshold, record **NO LOCK** and narrow the paper claim or change the task rather than searching more architectures.
3. Only if the information gate passes, rerun the two retained baselines on the same Med protocol with three seeds and meaningful interventions, then audit DA V3 human concept reliability before any CytoSense → IFCB method claim.
4. Freeze one selected configuration before the single reserved-test evaluation. Do not tune on Med's reserved set or DA FlowCam.

The earlier pre-lock plan set **18 November 2026** as the calendar kill date for its December submission track. As of this decision, a publishable MorphoShift cross-device result has **not** been demonstrated. The model choice remains open pending the concept and DA reliability gates.

## Evidence in this workspace

- [Architecture 1 report](../015_spatial_arch1_seed42/ARCHITECTURE_1_REPORT.md)
- [Architecture 2 report](../016_clip_adapter_seed42/ARCHITECTURE_2_REPORT.md)
- [Architecture 3 report](../017_region_arch3_seed42/ARCHITECTURE_3_REPORT.md)
- [Architecture 4 report](../018_distilled_arch4_seed42/ARCHITECTURE_4_REPORT.md)
- [Architecture 5 report](ARCHITECTURE_5_REPORT.md)
- This run's `metrics.json`, `diagnostics.json`, and `hybrid_reference/metrics.json` contain exact scores and full per-class confusion matrices.
