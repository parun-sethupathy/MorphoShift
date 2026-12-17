# WHOI local label budget

**Twenty-five local labels per group improved the concept classifier on this five-group task.** The frozen Swin encoder and concept predictors stayed fixed. Training and evaluation dates were disjoint within each of five folds. The experiment reused the previously scored WHOI cohort, with 2,499 usable crops.

| Input to same five-way classifier | Med-trained | 10 WHOI labels per group | 25 WHOI labels per group |
|---|---:|---:|---:|
| Image embedding | 73.73% | 79.99% | **86.73%** |
| 23 predicted and calculated concepts | 71.91% | 71.34% | **75.74%** |
| Six recorded measurements | 64.95% | 65.93% | **69.76%** |

The original frozen EBM scored 50.74% when all outcomes competed and 66.54% when restricted to the five audited groups. Restricting outcomes is a task change. The matched source-trained five-way head is the appropriate comparison for local labels. With 25 labels per group, the concept head gained 3.83 points over that control (paired 95% interval +1.67 to +5.96). The image-only gain was 13.00 points (+11.00 to +14.99). Ten labels per group gave uncertain gains for the concept head.

The experiment supports local head calibration when the applicable groups are known. A test with other classes is needed before translating the results to a stream where they may appear. A read-only Pandas mask blocked the first run after feature capture. The fixed run reused the saved concept vectors. Verified eleven metrics, identical label budgets across heads, and date isolation. [Design](DESIGN.md) · [Predictions](predictions.csv) · [Metrics](metrics.json)
