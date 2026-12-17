# Mixed Med and WHOI calibration

The mixed concept head improved both cross-site scores over the equal-budget Med head. It missed the prespecified later-WHOI tolerance by 0.07 points. Keep it as a diagnostic candidate.

| Scoring cohort | Crops | Concepts, Med | Concepts, WHOI | Concepts, mixed | Images, Med | Images, WHOI | Images, mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Later WHOI dates | 953 | 69.37% | 77.36% | 76.29% | 74.66% | 91.26% | 89.14% |
| SMHI, four supported groups | 1,456 | 85.47% | 88.14% | 89.48% | 89.79% | 86.70% | 94.87% |
| Red Sea, five groups | 3,111 | 78.37% | 79.22% | 82.32% | 89.15% | 89.86% | 92.14% |

Mixed concept training changed macro-F1 by **−1.07 points** on later WHOI versus WHOI-only, with a paired date-bootstrap 95% interval of **−2.89 to +0.74**. The changes versus Med-only were **+4.00** on SMHI (**+0.79 to +8.07**) and **+3.94** on Red Sea (**+0.92 to +5.61**), computed from unrounded scores. Five fits voted, each using 500 labeled crops. The vote uses more distinct training labels than a single fit. The frozen extractor remains the same and had prior Med training. All scoring cohorts had prior inspections, and the task assumes the evaluated groups are known. These results do not establish unseen-taxon rejection or untouched-site generalization. [Design](DESIGN.md) · [Metrics](metrics.json)
