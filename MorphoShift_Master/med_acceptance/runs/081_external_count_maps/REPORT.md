# Cell-count maps transferred to external IFCB crops

Box supervision improved where the predicted cells were placed on **301 external Pseudo-nitzschia images**, keeping each crop's predicted count fixed. When the heads used all four Scottish genera, occupied-tile MAE fell from **0.892 to 0.392 cells**, a **56.0% reduction**. The paired date-bootstrap effect was **0.461 to 0.530 cells per occupied tile**. Training on the three other Scottish genera reduced occupied-tile MAE by **34.4%** on the same external images. Both passed the preset localization rule. [Design](DESIGN.md) · [Metrics](metrics.json)

| Scottish fitting data | Occupied-tile MAE, uniform map | Totals-only grid | Box-supervised grid | Relative reduction vs totals-only |
|---|---:|---:|---:|---:|
| All four genera | 0.948 | 0.892 | 0.392 | 56.0% |
| Other three genera | 0.935 | 0.844 | 0.554 | 34.4% |

The all-genera gain held on IFCB104 (**52.3%**) and IFCB161 (**57.6%**). Every annotated cell was assigned exactly once. All compared allocations in each training regime summed to the exact same pooled output. The comparison measures counts at 7 × 7 tile resolution and uses a single external genus. It preserves the count model's total errors, including undercounts of longer chains. [Per-crop errors](per_crop.csv) · [External count totals](../080_california_count_transfer/REPORT.md)
