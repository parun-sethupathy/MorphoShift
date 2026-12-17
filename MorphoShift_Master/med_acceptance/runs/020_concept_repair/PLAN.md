# MorphoShift concept-repair gate — executable plan

**Date:** 8 November 2026  
**Decision being tested:** Can a small, documented expansion of the 11 MedPlanktonSet measurements carry enough 15-class information to justify further strict CBM training? This plan does not itself lock an architecture or claim microscope transfer.

## Grounding and fixed boundaries

- Source images and V2/V4 ZIPs stay read-only at `C:\Users\prune\OneDrive\Desktop\Project II CBM\MedPlanktonSet`. All new code, manifests, figures, and reports stay in this run folder. Keep at least 10 GiB free on C:.
- Use the existing station-day split unchanged: 27,385 train, 9,598 development, 11,223 reserved. Check its SHA-256 against `runs/014_oracle_recheck/config.json` before any fit. The Med reserved set and DA FlowCam remain sealed.
- The prior 11-feature additive EBM on the full development split scored 0.798 macro-F1; its gate was 0.867. The matched full-split image-only result was 0.967. Do not compare that full-split result directly with the 1,000-image architecture subset.
- Dataset features are deterministic algorithmic outputs, not expert-verified concept truth. No AI-drawn masks or new ground-truth claims.
- Candidate definitions come from the [MedPlanktonSet descriptor](https://www.nature.com/articles/s41597-025-05973-y.pdf) and the [IFCB feature documentation](https://github.com/hsosik/ifcb-analysis/wiki/feature-file-documentation). The source describes V2 as 237 features and V4 as 28. Use V4 `FeretDiameter` because the V2 version is documented as incorrectly computed.

## Frozen candidate bank

The existing 11 remain unchanged. Add **at most five** source-documented, human-readable measurements, selected from feature meaning and source-training-only range/correlation audit before looking at their class scores:

1. `mirror_asymmetry_over_span = Hflip_V2 / FeretDiameter_V4` — reflection difference relative to visible span.
2. `half_turn_asymmetry_over_span = H180_V2 / FeretDiameter_V4` — 180-degree rotation difference relative to span.
3. `quarter_turn_asymmetry_over_span = H90_V2 / FeretDiameter_V4` — 90-degree rotation difference relative to span.
4. `gray_level_skew = texture_third_moment_V2` — asymmetry of adjusted grayscale values within the published V2 blob.
5. `estimated_biovolume = Biovolume_V4` — algorithmic 3-D volume *estimate*, not a directly observed volume; apply `log1p` as with the existing positive size measurements.

The V2 Hausdorff distances and V4 Feret span come from different extraction versions. This is an explicit comparability risk, so the ratio must pass numerical and visual checks before use. Source-training sample probes found finite values and a largest absolute Spearman correlation of 0.926 to an existing concept (gray-level skew); the two closest new concepts, mirror and half-turn asymmetry, had correlation 0.840. Candidate selection did not inspect class labels. Exclude any candidate with nonfinite values, nonpositive denominator, zero training IQR, or absolute source-training Spearman correlation ≥0.95 with an existing or retained candidate on the full train split. Do not replace an excluded candidate with a new one after class results appear. If fewer than three additions pass, stop as inconclusive.

## Stages and measurable outcomes

| Stage | Action | Verification / stop rule |
|---|---|---|
| 0. Freeze provenance | Hash original split and selected ZIPs; record source definitions, formulas, software environment, existing gate and run IDs. | Reject changed split or missing archives. Keep old runs intact. |
| 1. Measurement audit | Join selected V2/V4 columns by ROI for train and development only; verify exact one-to-one labels and paths, formulas, finite values, plausible ranges, source-only IQR and redundancy. Make source-training-only image panels at fixed low/median/high quantiles for visual plausibility. | No class scores until the final concept list and transforms are written to `frozen_concepts.json`. An AI visual screen is a plausibility check, not reference truth. One exclusion pass only. |
| 2. Information gate | On the full frozen train/development split, fit the *same* additive EBM and balanced logistic settings used in `runs/014_oracle_recheck`, on both old 11 and frozen expanded concepts. Save all per-class metrics and failed runs. | First reproduce old-11 additive EBM development macro-F1 within 0.005 of 0.798296; otherwise stop for a pipeline mismatch. Primary pass only if expanded additive EBM development macro-F1 ≥ **0.867**, with finite inputs and no metadata or class-derived input. If it fails, record **NO LOCK** and stop further architecture training. A pairwise EBM may be diagnostic but cannot alter this gate. |
| 3. Conditional strict-CBM trial | Only after Stage 2 passes, train the retained simple Swin Ridge and CLIP MLP image-to-concept baselines on the fixed 6,000-image sample, with 11 versus expanded targets, common measured-trained sparse class head, source-validation selection, and three seeds. | Report development macro-F1, every concept's normalized MAE and rank correlation, calibration, prediction-range failures, all- and single-concept replacement corrections/breakages, station-day paired uncertainty, compute, and failed runs. Retain an old-11 matched control. To proceed, the expanded CBM must improve mean development macro-F1 over its matched old-11 control, finish within 0.10 of its matched image-only head, and correct more class decisions than it breaks under all-concept replacement. No image-to-class residual may win. |
| 4. Cross-device gate and decision | If a strict CBM survives Stage 3 with useful interventions, audit independent DA V3 human-concept reliability and train CytoSense → IFCB under its separate label/concept task. | Do not pool Med and DA scores. If DA V3 reliability is unresolved, call the outcome **Med-only feasibility**, not MorphoShift transfer. Freeze settings before any single reserved-test evaluation. |

## Recovery and reporting

Each stage writes a status, input hashes, exact feature list, config, metrics, and failures under `runs/020_concept_repair/`. Do not overwrite the 11-concept runs. If any quality gate fails, preserve the failed output, state why, and stop the dependent stages. Development findings are exploratory because this split has already supported five architecture trials; reserved data remains the only future final test. The 18 November 2026 pre-lock calendar kill date still applies to the original December submission path.
