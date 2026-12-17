# Where the Scottish classification gain came from

Predicted cell count was **0.10 macro-F1 points** above directly measured blob count. The paired day-bootstrap interval was **−0.06 to +0.30 points**. The data support an advantage over the original 23-concept head on the Scottish crop-weighted benchmark. They leave superiority over direct blob count unresolved. [Metrics](metrics.json)

| Evaluation | Original 23 | Direct blob count | Predicted cell count | Rounded cell count | Signed count error only added |
|---|---:|---:|---:|---:|---:|
| All 4,000 crops | 95.37% | 97.37% | 97.47% | 97.39% | 96.66% |
| Equal weight to dates within each genus | 97.10% | 97.95% | 98.06% | 98.02% | 97.35% |
| Matched count range, 2–6 | 98.13% | 99.48% | 99.37% | 99.22% | 97.78% |
| Largest Skeletonema sampling day removed | 99.39% | 99.52% | 99.61% | 99.59% | 99.48% |

Removing the largest Skeletonema date shrank the gain versus the original 23 from **2.10 to 0.22 points**. The point difference stayed positive in every one-date omission, but one day materially inflated its size. Rounding to whole cells retained most of the full-cohort gain. Adding only estimation error gave **+1.30 points** overall, with its interval crossing zero, and **−0.35 points** in the count-matched sensitivity. That leaves no strong evidence here that continuous estimation error explains the classification gain. Missing morphology and acquisition shortcuts remain open. [Date omissions](leave_day_out.csv) · [Original grouped comparison](../079_scottish_count_taxonomy/REPORT.md)
