# MorphoShift grid measurement pilot

**Decision: No lock.** The 19-concept measured-input EBM reached **0.8623** macro-F1. The predeclared threshold was **0.8670**. The fixed-grid Swin and adaptive router stages were skipped under the stop rule.

## What ran

- Read 27,385 training and 9,598 development images from the verified MedPlanktonSet ZIP. The measurement code joined all 36,983 ROIs to the frozen split and excluded the reserved set. DAPlankton was outside this run.
- Fit each grayscale image to a 384 × 384 canvas. Partitioned it into four coarse tiles and 16 fine cores, with 16-pixel context halos available for crops. Computed edge density, edge alignment, and repetition strength in the fine cores and merged by valid image area. All three measurements were finite. Their training interquartile ranges were 0.0244, 0.3709, and 0.2372, respectively.
- Refit the same weighted additive EBM on 16 and 19 directly supplied concepts. The 16-concept score reproduced exactly. The full measurement run took 542 seconds. The two EBM fits and predictions took about 75 seconds combined.

## Development results

| Input to the EBM | Macro-F1 | Macro-recall | Accuracy |
|---|---:|---:|---:|
| 16 published or derived IFCB measurements | 0.8468 | 0.8822 | 0.8464 |
| 16 IFCB measurements plus three grid measurements | **0.8623** | **0.8957** | **0.8616** |

The gain was **0.0154 macro-F1** and the shortfall was **0.0047**. The expanded model corrected 292 baseline errors and introduced 146 errors. A paired bootstrap over the 13 development station-days gave an interval of **0.0038 to 0.0309** for the macro-F1 gain (95%, 1,000 draws, seed 42). The interval describes the comparison on this previously used development split, conditional on the two fitted models.

Thirteen of 15 classes improved in F1. The largest gain was **+0.0538** for the combined Proboscia/Rhizosolenia class. Leptocylindrus improved by **0.0335**. Pyramimonas and Prorocentrum redfieldii slipped by **0.0057** and **0.0043**. These changes compare two measured-input models. They provide no estimate of concept prediction error, the value of learned zoom, or microscope transfer.

## Verification

Four synthetic tests passed for flat and tiny images, seam coverage, repeated bars, and weighted merging. The full archive index contains duplicate IDs already excluded from the frozen split. The runner filters to selected IDs before enforcing the one-to-one join and verifies archive class matches. An independent pass recomputed both F1 scores from the saved predictions and confirmed exact train/development ROI coverage and zero reserved ROI overlap.

`config.json` records hashes and inputs. `gate_metrics.json` contains both model results, class F1 and confusion matrices. `paired_analysis.json` records the paired comparison. The run retains both fitted EBMs, the derived measurement CSV, and development predictions. `status.json` records closure of both conditional architecture stages.
