# MorphoShift additive EBM tuning

**Result.** The 400-round additive EBM reached **0.8792 macro-F1** on MedPlanktonSet development, above the **0.8670** measured-concept threshold. This follow-up keeps the original failed 200-round result as a separate run.

## Plan and execution

The earlier model had exhausted its 200-round cap. The first iteration doubled the cap and kept the same 19 measurements, inverse-frequency class weighting, and additive model. Candidate selection used three stratified folds grouped by station-day within the 27,385 training images. A candidate needed a pooled F1 gain of at least 0.0047 and an improvement in at least two folds.

| Round cap | Fold 1 | Fold 2 | Fold 3 | Pooled training-fold macro-F1 |
|---|---:|---:|---:|---:|
| 200 | 0.8468 | 0.8101 | 0.8557 | 0.8589 |
| 400 | 0.8671 | 0.8333 | 0.8697 | **0.8751** |

The 400-round setting improved all three folds. The runner recorded the choice in `frozen_selection.json`, refit it on the full training split, and scored the existing 9,598-image development split once. The run ended at the first qualifying result.

## Development comparison

| Round cap | Macro-F1 | Macro-recall | Accuracy |
|---|---:|---:|---:|
| 200, previous run | 0.8623 | 0.8957 | 0.8616 |
| 400, frozen follow-up | **0.8792** | **0.9066** | **0.8768** |

Macro-F1 gained 0.0170 and cleared the threshold by 0.0122. The revised head corrected 247 previous errors and introduced 101. A separate check reproduced F1 from the saved predictions, confirmed exact development ROI coverage and station-day isolation, and reloaded the 19-input EBM with zero interaction terms.

This is a result for a tuned head receiving direct measurements. The development split had been used in earlier pilots. The fixed-grid Swin still needs to show it can predict the measurements accurately enough and improve over the direct calculator and matched controls. The adaptive router depends on evidence that fine crops help. Med's reserved test and DA FlowCam were sealed for this run.
