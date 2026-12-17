# Visible-cell count in the Scottish taxonomic bottleneck

**The predicted-cell-count arm passed the development gate on date-held-out Scottish crops.** It raised macro-F1 from **95.37% to 97.47%** across four genera. The paired improvement was **+2.10 points** (95% interval **+0.09 to +4.56**). The gain was **+0.96 points** after giving each genus-date cell equal weight within its genus, and **+1.24** after matching counts 2 through 6 across genera. The classifier still receives named measurements only. [Design](DESIGN.md) · [Metrics](metrics.json)

| Classifier inputs | All crops | Date-balanced | Count-matched 2–6 |
|---|---:|---:|---:|
| Existing 23 concepts | 95.37% | 97.10% | 98.13% |
| 23 plus original IFCB blob count | 97.37% | 97.95% | 99.48% |
| 23 plus predicted visible-cell count | 97.47% | 98.06% | 99.37% |
| 23 plus annotated visible-cell count | 98.77% | 98.15% | 98.91% |
| Annotated count alone | 36.84% | 33.82% | 19.12% |
| Predicted count alone | 40.74% | 37.61% | 24.55% |
| Pooled image features | 99.75% | 99.96% | 99.88% |

Skeletonema recall rose from **83.5% to 91.1%**. Its largest date supplies **446 crops**, so the all-crop effect warrants the date-balance sensitivity check. The added predicted count beat the direct blob control by only 0.10 points overall. Each method was evaluated on the same 4,000 crops and 178 dates. Count estimates for fitting the class head came from inner folds with no shared acquisition dates. Held-out count MAE averaged **0.846 cells**. [Nested split and crop IDs](nested_folds.csv) · [Prediction table](predictions.csv)

Editing only the predicted count fixed **71** and broke **11** decisions overall, raising the raw score to **98.97%**. The paired interval for the raw edit gain included zero. Date-balanced macro-F1 declined **0.58 points**, and the count-matched score declined **0.46 points**. Those results leave the value of routine count editing unresolved. The four-group Scottish result does not establish gains on the original Med taxonomic task. Two local runner errors were fixed before final verification. Input paths now use platform-independent keys and checkpoints store prediction labels without pickling.
