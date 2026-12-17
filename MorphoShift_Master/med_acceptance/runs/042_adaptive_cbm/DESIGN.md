# MorphoShift adaptive concept pilot

The frozen 19-concept ensemble and its additive EBM are the reference. Its development scores are 0.881447 macro-F1 and 0.880913 accuracy. Train and screen three new mechanisms using the existing numeric measurements, with a static blend as a matched control.

## Candidates

| Candidate | Mechanism | Constraint |
|---|---|---|
| Concept expert gate | Per image and per concept, blend the existing visual estimate with a specialist that predicts the same measurement from native dimensions and seven measured pixel descriptors. A shallow gate estimates each specialist's measurement error. | Fit the specialist and gate using concept targets only. The final EBM sees the 19 published or calculated values. |
| Concept refinement cascade | Learn a small correction to the 16 visual estimates from the 19 baseline concept values and four additional symmetry measurements. The fixed EBM then scores the updated concept vector. | Fit the correction to measurement errors, without taxonomy loss or image features. |
| Interaction CBM | Add three pairwise terms to an EBM that receives the 23 named values already examined in the symmetry ablation. Compare with a 23-value additive head on identical rows and inputs. | Train both heads on direct measurements. Export the term names and exact logit contributions if selected. |

The first two mechanisms are examples of conditional measurement and structured refinement. They do not update parameters at deployment. Full CONDA is a separate source-free target adaptation protocol and includes a residual concept-vector branch. This pilot keeps the taxonomy interface restricted to named scalars. Batch adaptation would require a fresh target protocol with calibration and evaluation episodes.

## Execution

1. Reuse the verified 36,983-row cache and unchanged station-day split. Fit the baseline visual predictors and the geometry expert on 19,595 inner training images. Hold out 7,790 images from nine source days for screening. Use grouped cross-fitting within those nine days for the static blend, error gate and cascade. In every fold, keep the measured reference for validation out of the fit. The interaction head fits on the 19,595 images only.
2. Record all candidates' source macro-F1, accuracy, concept error and replacement outcomes. Replace the same 16 predicted values for every candidate and retain all direct pixel values. Require at least 0.003 source macro-F1 gain and no more than 0.002 accuracy loss. Require measured macro-F1 no more than 0.003 below the baseline and the fraction of initially correct cases broken by replacement no more than 0.005 above the baseline. Record net repairs as a diagnostic. A learned gate or interaction head also needs at least 0.001 source macro-F1 over its matched control. Choose by source macro-F1 among qualifiers in this tie order: static blend, 23-value additive head, gate, cascade, interaction head. The reused source days are a tuning screen. A failed source screen ends the pilot without scoring the candidate on development.
3. Freeze the candidate before the 9,598-image development comparison. Reuse the original baseline visual forecasts, refit the geometry expert or selected 23-value head on all 27,385 source images when applicable, and fit the gate or refiner on the full held-out source forecast set. Use only one frozen candidate for the development comparison. Record the effect of fitting the new expert on more data as a limitation. Export paired station-day uncertainty and repair/breakage counts. Nominate a provisional winner only above both exact stored baseline scores and within the same measured F1 and replacement breakage tolerances. Keep the prior inference configuration even if a candidate qualifies. Med reserved and DA FlowCam remain sealed.

## Validation and recovery

Verify training and scoring ROI coverage, group disjointness, the exact baseline predictions, finite concept values, and an output-only taxonomy interface. Test the gate bounds and compare with static blending. Keep every stage in this run folder and preserve prior artifacts. Record status and hashes before candidate evaluation. Keep 10 GiB free and check the five-hour and weekly usage windows between stages. Use cached images and descriptors only. If any check fails, retain the failure and do not promote.
