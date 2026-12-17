# Does box supervision help the cell-count grid?

**Box supervision improved localization and missed the whole-crop accuracy gate.** It lowered error on tiles containing annotated cell centers in all four held-out genera, compared with an otherwise matched grid trained on image totals. Its average whole-crop count error was **2.11 cells**, above the pooled head's **1.99**. The totals-only grid reached **1.91** across genera, with a large advantage on Pseudo-nitzschia and a loss on Chaetoceros. [Design](DESIGN.md) · [Metrics](metrics.json)

| Held-out genus | Pooled crop MAE | Totals-only grid crop MAE | Box-supervised grid crop MAE | Occupied-tile MAE, totals only → boxes |
|---|---:|---:|---:|---:|
| Chaetoceros | 2.63 | 3.24 | 3.29 | 1.08 → 0.74 |
| Pseudo-nitzschia | 1.34 | 0.38 | 1.23 | 0.82 → 0.27 |
| Skeletonema | 2.03 | 1.72 | 1.30 | 0.86 → 0.40 |
| Thalassiosira | 1.97 | 2.31 | 2.60 | 0.62 → 0.46 |

The three approaches use the same frozen Swin, 4,000 auditable crops and held-out genus/date protocol. The result separates getting the total right from locating its visible evidence. Maps use 49 tiles, each labeled by the number of expert-marked cell centers in it. They measure localization at tile resolution. They cannot support per-cell detection accuracy or taxonomic benefit claims. A cache-format assertion failed after initial feature extraction and was corrected before fitting from verified cached features. [Whole-crop predictions](predictions.csv)
