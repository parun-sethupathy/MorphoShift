# Blob count versus independently annotated cell count

The frozen `numBlobs` output is an estimate of connected regions. In the Scottish chain images, those regions often contain multiple annotated cells. Raw IFCB blob count undercounted all four chain-forming genera. It missed **5.87 cells per Chaetoceros crop** on average and **2.60 per Skeletonema crop**. Keep the concept labeled **segmented blob count**. [Independent box annotations](https://doi.org/10.1093/plankt/fbaf064) · [Metrics](metrics.json)

| Held-out genus | Annotated crops / dates | Measured blob MAE | Estimated blob MAE | Training median MAE | 23-concept count probe MAE | Image-feature count probe MAE |
|---|---:|---:|---:|---:|---:|---:|
| Chaetoceros | 1,000 / 83 | 5.91 | 5.91 | 4.33 | 3.33 | 3.62 |
| Pseudo-nitzschia | 1,000 / 45 | 1.39 | 1.30 | 2.58 | 4.15 | 1.41 |
| Skeletonema | 1,000 / 21 | 2.63 | 3.73 | 2.54 | 3.76 | 1.78 |
| Thalassiosira | 1,000 / 124 | 2.55 | 4.13 | 3.91 | 3.29 | 1.46 |
| Mean across genera | 4,000 crops | **3.12** | **3.77** | **3.34** | **3.63** | **2.07** |

The image-feature count probe beat the training median for all four genera. The 23-value probe beat image features only on Chaetoceros, and the paired interval for the MAE advantage included zero. Each probe was fit on other genera, with every scoring date removed from training. Errors are per-crop absolute cell-count differences. The original Scottish study's aggregate count agreement with genus-specific detectors answers a different question. [Per-count errors](by_count.csv) · [Date and device support](count_support.csv)

All 4,000 included images had readable reference boxes, with no exact duplicate crop or ROI. The 2,000 unlabelled test images were excluded from count scoring. The archive is pinned to its published repository revision. Training and validation folders supplied the box data, and the leave-one-genus protocol supplied the new fit and score roles. Most Skeletonema crops came from a small number of dates. This is an evaluation of a candidate named count concept. It leaves taxon-classifier benefit open. [Design](DESIGN.md) · [Audit](audit.json)
