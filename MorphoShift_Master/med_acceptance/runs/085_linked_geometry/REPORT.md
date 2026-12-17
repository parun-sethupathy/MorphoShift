# MorphoShift linked-geometry pilot

**Decision. Keep run 044 as the candidate for final validation.** Keep the clearer display names and the linked-edit demonstration. The linked shape predictor improved average shape error under simulated motion blur and missed the prespecified classification criteria.

## Matched source comparison

Run 044 supplied 16,852 fitting crops, 5,000 matching Gaussian-noise training views, and 7,790 scoring crops from nine disjoint station-days. The archived model is the reference. Both challengers use the same 22-input, measured-trained EBM, the same 13 other learned estimates, and the same seven raw pixel measurements. Both train two-output projection heads on frozen Swin-Tiny features for 40 epochs with seeds 42, 43 and 44. One predicts the short axis and eccentricity directly. The other predicts the long axis and axis ratio, averages them in native units, and derives both classifier values. The V4 identity matched all 24,642 selected fitting and scoring rows to within (10^{-6}). [WHOI feature definitions](https://github.com/hsosik/ifcb-analysis/wiki/feature-file-documentation)

| Condition | Run 044 macro-F1 | Independent macro-F1 | Linked macro-F1 | Pair error, independent → linked |
|---|---:|---:|---:|---:|
| Clean | **86.50%** | 86.00% | 85.17% | 0.2624 → 0.2864 |
| Gaussian noise | **83.01%** | 79.47% | 78.16% | 0.2702 → 0.2912 |
| Simulated defocus | 79.87% | 79.90% | **80.05%** | 0.3026 → 0.3110 |
| Simulated motion blur | 64.74% | 66.36% | **67.20%** | 0.3756 → 0.3439 |

Pair error is the mean absolute error for log short-axis length and eccentricity, each divided by its fitting-set interquartile range. Under motion blur the linked arm reduced average pair error by **8.42%**. Eccentricity improved from 0.5486 to 0.4595, and short-axis error increased from 0.2026 to 0.2284. The linked arm gained **0.85 macro-F1 points** over its matched control. The paired station-day 95% interval was **−1.58 to +1.65 points**. The gain missed the one-point threshold, the lower bound missed zero, and the **1.33-point clean loss** exceeded the 0.50-point allowance. It met the two checks for motion pair error and motion performance versus run 044. [Metrics and gate checks](metrics.json)

The challenger-to-challenger comparison isolates the linked predictor. The comparison with run 044 also changes the classifier inputs and pixel preprocessing. The two challengers reserve the average-gray statistic for diagnostics and calculate their direct inputs with fixed preprocessing. Run 044 still uses its original gray-level input and noise-dependent pixel preprocessing.

## Edits and exposure audit

Replacing both ellipse values with the same archived clean measurements gave bit-identical edited scores for both challengers in all four conditions. The motion replacements fixed 333 and broke 143 decisions for the linked model, and fixed 404 and broke 142 for the independent model. These differences reflect each arm's starting predictions. Changing quality metadata at fixed concept values left class scores bit-identical. The archived measurements are extraction references for the same crops. They do not provide independent anatomical validation. [Edit example](example_edit.json) · [Glossary](GLOSSARY.md)

On 266 paired source-screen crops, estimated pixel-intensity entropy changed the most under both simulated exposure changes, by **0.347** fitting IQR under darkening and **0.303** under brightening. Under the 90-degree rotation, the largest mean drifts were the estimated contour half-turn and mirror differences, **0.295** and **0.280** fitting IQR. The four direct contrast-reflection and rotation scores drifted at most **0.014** fitting IQR after swapping the expected vertical and horizontal values. Direct repetition drifted at most **0.011** fitting IQR across these exposure and rotation checks. Earlier tests found it sensitive to blur. These are stability checks of predictions on paired views. [Exposure and rotation audit](exposure_rotation.json) · [Prior blur audit](../049_spatial_adapter/REPORT.md)

Use `inspect_prediction.py --archive` with the existing project Python to view run 044 with the clearer labels. Use `inspect_prediction.py --ratio 0.60` to try a linked edit on the first saved scoring crop. The inspector can also select a saved scoring ROI and perturbation mode. It reports a raw average grayscale value, image noise and sharpness proxies, and instrument ID outside the experimental classification interface.

The source days were inspected in earlier runs. This experiment measures response to simulated changes and leaves real microscope transfer untested. The promotion gate failed, so there was no fresh-cohort follow-up. Med's reserved test and DA FlowCam remained sealed. Three geometry tests passed and **155,800** saved classification and edit decisions replayed exactly. [Frozen inputs](config.json) · [Replay checks](verification.json)
