# Fixed smoothing results

**Keep the conditional noise filter.** Always applying the same 0.6-pixel smoothing to the three grid measurements missed the clean protection rule. This pilot reused the no-gray EBM and 7,790 source scoring crops from nine station-days.

| Condition | Conditional macro-F1 | Fixed macro-F1 | Difference in points (paired 95% interval) |
|---|---:|---:|---:|
| Clean | 86.14% | 85.67% | −0.47 (−1.13 to +0.48) |
| Gaussian noise | 83.19% | 83.19% | 0.00 (0.00 to 0.00) |
| Simulated defocus | 80.08% | 79.99% | −0.09 (−0.33 to +0.38) |
| Simulated motion blur | 66.37% | 66.50% | +0.13 (−0.46 to +0.71) |

Both Gaussian-noise approaches used identical grid values. Spot-checked the recomputed fixed values before reusing the full all-flagged cache. Clean loss met the 0.50-point tolerance at the point estimate. Its lower bound missed the prespecified threshold. The experiment isolates an inference-time smoothing change with the original measured-trained head. It leaves other fixed smoothers and retraining on smoothed measurements untested.

Replayed 93,480 predictions across all arms and confirmed the control labels from run 086. Med reserve and DA FlowCam stayed sealed. [Design](DESIGN.md) · [Metrics](metrics.json) · [Verification](verification.json)
