# Six measured values versus six estimates

The same six geometry values gave lower F1 when measured directly than when estimated. Substituting them in the 23-input vector with a head trained on the substituted values helped WHOI modestly, with an interval crossing zero. It hurt Red Sea.

| Cohort | Estimated six | Measured six | Extracted 23 | Measured six plus existing 17 |
|---|---:|---:|---:|---:|
| Later WHOI | 69.25% | 67.98% | 76.29% | 77.73% |
| Red Sea | 73.55% | 67.71% | 82.32% | 77.46% |

Measured-six minus estimated-six paired intervals were **−4.17 to +1.60 points** on WHOI and **−9.36 to −3.17** on Red Sea. The full-vector swap intervals were **−0.25 to +3.26** and **−6.76 to −2.07**. Each arm used the same seed, labeled training samples and logistic head. Every reference row was usable. The 23-value reference reproduced existing decisions. These results rule out simply replacing all six estimates as a broadly beneficial change. The estimates may carry task information beyond the documented measurements. This comparison cannot tell whether that information reflects omitted morphology, acquisition cues or both. [Metrics and normalized errors](metrics.json)
