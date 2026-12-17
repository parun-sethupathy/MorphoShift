# Concept edits and repetition under simulated blur

**Keep repetition in the reference. Retain the repetition-free EBM as a blur challenger.** On the same 7,790 source crops, removing repetition from the no-gray EBM gained **8.31 macro-F1 points** under simulated motion blur. The other conditions improved at the point estimate. The clean and noise confidence bounds missed the predeclared limits.

| Condition | No-gray reference | Without repetition | Difference in points (paired 95% interval) |
|---|---:|---:|---:|
| Clean | 86.14% | 86.27% | +0.13 (−1.60 to +0.93) |
| Gaussian noise | 83.19% | 83.27% | +0.08 (−2.26 to +0.98) |
| Simulated defocus | 80.08% | 81.64% | +1.56 (−0.61 to +3.10) |
| Simulated motion blur | 66.37% | 74.68% | +8.31 (+5.25 to +9.27) |

Both heads used the original fitting station-days, shared Swin estimates, and conditional grid smoothing. Removing a feature refits the EBM and can change its chosen interactions. The gain is from this refit under the frozen simulated image change.

## What happened when we supplied reference values

| Edit under motion blur | Run 044 F1 gain | Run 044 fixed / broken | No-gray F1 gain | No-gray fixed / broken |
|---|---:|---:|---:|---:|
| Replace eccentricity | +1.81 pp | 248 / 89 | +2.43 pp | 275 / 93 |
| Replace the ellipse pair | +3.21 pp | 378 / 145 | +3.62 pp | 400 / 141 |
| Replace V2 entropy | −0.59 pp | 100 / 113 | −0.63 pp | 98 / 115 |
| Replace both contour values | +0.40 pp | 340 / 320 | +0.28 pp | 340 / 330 |
| Restore the clean repetition score | +7.23 pp | 722 / 361 | +5.82 pp | 697 / 424 |
| Restore all seven clean pixel values | +14.68 pp | 970 / 143 | +13.20 pp | 922 / 139 |

The run 044 repetition edit interval was **+4.81 to +8.03 points**. The clean ellipse-pair edit changed its macro-F1 by **−0.01 points**, and its contour-pair edit fixed 108 and broke 135. The relevant measurement and imaging condition both affect whether a correction helps. Learned edits use published extraction targets. Pixel edits access the same crop's original clear image. Treat these as diagnostic substitutions. [Metrics and paired intervals](metrics.json) · [Class and day counts](class_day_counts.csv)

The repair counts are saved for every class and source day. Both reserved sets remained sealed. [Design](DESIGN.md) · [Verification](verification.json)
