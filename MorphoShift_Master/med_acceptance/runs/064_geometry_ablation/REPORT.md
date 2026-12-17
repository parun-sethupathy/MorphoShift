# Which shape ratios changed transfer?

Convex-to-contour perimeter ratio accounted for most of the WHOI gain. Adding it alone raised F1 by **2.35 points** (paired interval +0.94 to +3.86). Removing it from the four-ratio head reduced F1 by **2.01 points** (−3.45 to −0.59). On SMHI, adding the ratio alone changed F1 by **−0.60 points** (−1.99 to +0.74).

Largest-blob fraction alone reduced SMHI macro-F1 by **1.32 points** (−3.39 to −0.08). Removing foreground occupancy from the four-ratio model recovered **2.48 points**, with an interval of −1.31 to +5.31. The observed joint drop cannot be assigned to one ratio.

The fit labels, seeds and classifiers match the two previous runs. All 20 scores were recomputed from saved predictions. The full and original feature sets reproduced their prior decisions exactly. These retrospective ablations identify a dataset-specific lead and do not qualify any ratio for a general-purpose model. [Metrics](metrics.json)
