# Stint 2 · IFCB measurement-workflow audit

**Decision. Treat the two workflows as compatible for eccentricity edits on the audited Med crops.** The existing evidence does not warrant an extractor-specific eccentricity offset or a device adapter. This audit uses identical released crops and archived references to isolate the effect of substituting measurement workflows on those inputs.

## Replay and same-crop results

The tagged WHOI Python IFCB extractor v1.0.0 reproduced all six published Red Sea values within tolerance on **120 of 120 crops**, spanning five mapped groups and 90 acquisition days. The released grayscale PNGs went directly to the feature function. The batch reader was unnecessary because the ROI pixels were already available. The six properties used for Med agreed exactly with the full extractor on all replay crops. The FFT dependency was unpacked locally after the first installation inherited Windows permissions that prevented import. [Publisher record](https://zenodo.org/records/20716677) · [Pinned extractor](https://github.com/WHOIGit/ifcb-features/tree/v1.0.0) · [Replay metrics](replay.json)

All **7,790 Med crops across nine station-days** returned usable values. Values are Python minus published MATLAB for the same image ID. Normalization uses the Med fitting-set interquartile range after the model's established transforms. The extractor source, phasepack and numerical package versions are recorded with the result. [Paired measurements](med_pairs.csv) · [Per-day results](med_by_day.csv) · [Metrics](metrics.json)

| Measurement | Mean absolute difference in native units | Mean absolute difference as % of fitting IQR | Signed difference as % of fitting IQR |
|---|---:|---:|---:|
| Area | 0.172 px² | 0.0044% | +0.0018% |
| Eccentricity | 0.000244 | 0.1667% | +0.1642% |
| Solidity | 0.002935 | 1.2316% | −1.0773% |
| Blob count | 0.000128 blobs | 0.0091% | +0.0091% |
| Minor axis length | 0.0182 px | 0.1329% | −0.1255% |
| Extent | 0.000016 | 0.0050% | +0.0012% |

Solidity had the largest disagreement. Its mean absolute difference was 1.23% of the fitting IQR, with a paired station-day 95% interval of 0.86% to 1.58%. The small systematic differences in the continuous measurements explain why many values miss the strict numerical replay tolerance across workflows even when their practical differences are small.

## Effect on eccentricity edits

| Frozen run 044 EBM input | Macro-F1 | Accuracy | Fixed | Broken |
|---|---:|---:|---:|---:|
| Original estimated eccentricity | 86.50% | 91.96% | — | — |
| Published MATLAB eccentricity | 86.39% | 92.02% | 55 | 51 |
| Python eccentricity on the same crop | 86.39% | 92.02% | 55 | 51 |

The two edit sources produced the **same class for every crop**. Both added four net correct decisions and reduced macro-F1 by 0.11 points. The paired 95% interval for the F1 change was −1.05 to +0.44 points. The large eccentricity edit benefit previously seen in Red Sea therefore remains an external diagnostic and did not repeat as a Med macro-F1 improvement. These comparisons cover two workflows on one Med scoring cohort. They leave anatomical accuracy and transfer to another microscope type open. [Paired predictions](med_edit_predictions.csv) · [Red Sea edit results](../046_redsea_interventions/REPORT.md)

Recomputed replay matches, normalized measurement differences, F1, accuracy, and correction counts from the saved files. Verified the frozen baseline prediction on every ROI. Med reserve and DA FlowCam remain sealed. Stint 3 is the spatial adapter and isolated blur diagnostic, pending user permission.
