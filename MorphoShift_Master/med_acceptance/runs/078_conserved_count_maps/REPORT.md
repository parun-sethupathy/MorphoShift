# Keep the total and improve the cell-count map

Use the pooled head to estimate the whole-crop count, then let the box-trained grid distribute that count across tiles. This gave exactly the same pooled total on all **4,000** Scottish crops while improving the location of the predicted count. Occupied-tile MAE fell from **0.825 to 0.437 cells**, a **47.1% reduction**, against the totals-only grid with the same pooled totals. All-tile MAE fell from **0.138 to 0.064**. Every held-out genus had a positive acquisition-day paired lower bound for the occupied-tile improvement. [Design](DESIGN.md) · [Metrics](metrics.json)

| Held-out genus | Uniform allocation | Totals-only grid | Box-trained grid | Improvement and paired 95% interval |
|---|---:|---:|---:|---:|
| Chaetoceros | 1.206 | 1.005 | 0.601 | 0.404 (0.390–0.418) |
| Pseudo-nitzschia | 0.926 | 0.765 | 0.275 | 0.490 (0.470–0.505) |
| Skeletonema | 1.125 | 0.859 | 0.506 | 0.353 (0.338–0.370) |
| Thalassiosira | 1.022 | 0.671 | 0.364 | 0.307 (0.296–0.318) |

All errors in the table are per-image means over tiles with at least one annotated cell center. The pooled head still averages **1.99 cells of whole-crop MAE**. A spatial map explains the allocation of that estimate. It inherits errors in the total and does not confer per-cell detection accuracy. This is a separate count-concept diagnostic on the inspected Scottish cohort. The taxonomic classifier did not use this feature. [Per-crop results](per_crop.csv)

The example figure selects the crop nearest to the median occupied-tile improvement in each genus. The cyan markers show the original human-annotated cell centers. The two predicted maps have the same total, and several examples show a substantial error in that total. [Example maps](count_map_examples.png) · [Selected ROI IDs](figure_examples.csv)
