# Predictive information in estimation differences

The difference between an estimate and its recorded value carries extra class information on the examined Red Sea crops. Adding these differences lifted six-measurement macro-F1 from **67.71% to 74.81%**. The gain held against both a shuffled-residual reference and a quadratic classifier on measured values. The paired interval against the quadratic control was **+1.10 to +6.00 points**. On WHOI the quadratic measured-only head was slightly stronger than the joint one.

| Cohort | Measured linear | Measured quadratic | Residual alone | Measured plus residual | With shuffled fitting residuals |
|---|---:|---:|---:|---:|---:|
| Later WHOI | 67.98% | 74.53% | 38.80% | 74.04% | 68.51% |
| Red Sea | 67.71% | 71.45% | 27.80% | 74.81% | 67.69% |

Residual means the frozen model estimate minus the corresponding recorded measurement. This comparison leaves open which unmodeled morphology or acquisition cues explain the difference. The residual inputs require reference measurements and are diagnostic only. [Metrics](metrics.json) · [Design](DESIGN.md)
