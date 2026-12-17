# Visible-cell count on an external IFCB collection

The Scottish-trained Swin count head passed on **301 Pseudo-nitzschia crops across 45 acquisition dates**. The head fitted on all four Scottish genera averaged **0.679 cells of error**, **27.8% lower** than the matched crop-size control. The paired date-bootstrap improvement was **0.094 to 0.354 cells**. Excluding Scottish Pseudo-nitzschia during fitting still gave **0.809 cells of error**, 37.5% below that arm's stronger simple control, the training median. [Design](DESIGN.md) · [Metrics](metrics.json)

| Scottish fitting data | Pooled Swin MAE | Crop-size MAE | Training median MAE | Rounded prediction within one cell |
|---|---:|---:|---:|---:|
| All four genera | 0.679 | 0.941 | 1.296 | 92.0% |
| Three other genera | 0.809 | 3.930 | 1.296 | 90.0% |

The pooled all-genera model's MAE was 0.68 on both adequately represented devices. Its advantage over the crop-size control was **35.3% on IFCB161** and **2.6% on IFCB104**. The latter missed the 15% gate. The 15 crops with five or more cells averaged **2.43 cells of undercount**. Gains are strongest in the count range best represented by the cohort. [Per-crop predictions](predictions.csv)

The published annotation card names IFCB104. The file identifiers show IFCB104 (89 crops), IFCB161 (209), and IFCB113 (3). Device results use those recorded identifiers. All 301 usable YOLO counts agreed with the matching COCO export from the same annotation workflow. One image had no polygon file and was excluded. No California crop was used for training. The evidence covers one genus and does not measure classification accuracy. [Publisher record](https://huggingface.co/datasets/patcdaniel/pseudo-nitzschia-cell-segmentation) · [Cohort audit](audit.json)
