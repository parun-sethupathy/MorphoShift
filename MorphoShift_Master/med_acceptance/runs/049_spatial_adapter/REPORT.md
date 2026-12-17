# Spatial adapter and isolated blur results

**Decision. Keep the run 044 predictor.** The spatial adapter lowered measurement error, but neither spatial variant met the prespecified classification gain over the parameter-matched pooled adapter.

The 7,790 scoring crops came from nine Med source station-days. All models shared 23 named inputs, the same fixed EBM and identical direct values within each condition. The existing eccentricity recipe was refitted solely on the fitting days. Clean and noise baseline labels reproduced exactly. The feature pilot reached about 45 blurred crops per second, with peak allocated CUDA memory of 0.44 GiB during the run.

| Predictor | Clean macro-F1 | Gaussian SD 0.03 | Simulated defocus | Five-pixel motion blur | Clean normalized measurement MAE |
|---|---:|---:|---:|---:|---:|
| Frozen run 044 | 86.50% | 83.01% | 79.87% | 64.74% | 0.2624 |
| Eccentricity specialist | 85.89% | 82.33% | 80.23% | **66.32%** | 0.2618 |
| Pooled adapter | **87.06%** | **83.90%** | **80.74%** | 65.74% | 0.2582 |
| Spatial adapter | 86.81% | 83.49% | 79.89% | 65.30% | 0.2579 |
| Spatial plus consistency | 86.49% | 83.35% | 79.89% | 65.08% | **0.2573** |

The pooled adapter's clean gain over the frozen reference was +0.56 points, with a 95% paired station-day interval from −1.00 to +1.48 points. Its favorable point estimates are exploratory. The spatial adapter trailed it by 0.24 points. Consistency improved measurement MAE slightly and reduced clean classification relative to the spatial-only variant.

| Simulated condition | Frozen clean-to-blur loss | F1 points restored by clean learned values | F1 points restored by clean direct values |
|---|---:|---:|---:|
| Defocus | 6.64 | 1.47 (−2.71 to +3.37) | **3.95 (+2.40 to +5.80)** |
| Motion | 21.76 | 8.67 (+2.06 to +10.84) | **14.68 (+11.81 to +18.01)** |

Intervals are paired by station-day. Repetition strength showed the largest normalized direct-value drift under both blur kernels. These diagnostic substitutions use the clear reference image and identify which inputs account for more of the loss. They establish neither a correction available during inference nor performance under physical blur. Defocus qualified the direct-measurement EBM follow-up. Neither perturbation qualified the learned-branch follow-up.

Verified 20 comparisons from saved predictions, both branch diagnostics, and the frozen input hashes. [Metrics](metrics.json) · [Prespecified design](DESIGN.md)
