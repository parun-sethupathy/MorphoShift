# Run 108: LIB-R4 v2 frozen (6 December 2026)

The user approved the freeze after reading run 106. Amendment: `AMENDMENT.md` (written before the fit).

## What was frozen
Run 106's `combo_ns` refitted once on all 27,385 training crops (42 days): LIB-R4 with
- FeretDiameter's Swin estimate replaced by the directly measured `qc_log_major_px` (15 estimated inputs remain);
- interactions limited to physically allowed group pairs: MinorAxisLength & efd_entropy, grid_edge_alignment & grid_repetition_strength, grid_repetition_strength & efd_h4;
- the 10 declared shape functions made monotone (0 of 10 non-monotonic after post-processing).

Bundle `models.joblib`: head, Ridge, PCA(4), input names, library fill medians, swap fill median. 53 terms.

## Checks
- Full-data matrices identical to run 105's `matrices` code path: True.
- Pairs all in the allowed groups: True. Binning check passed.
- In-sample training macro-F1 (estimate view, sanity only, not a performance number): 94.9.
- `frozen.json` holds the SHA-256 of 12 files.

## Evidence and limits
Cross-validated on the 42 training days only (run 106): 91.52 macro-F1 against LIB-R4's 91.44 (+0.09 [-0.24, +0.46]),
noise03 drop 1.46 against 1.62. Chosen post hoc after run 105. LIB-R4 v2 has **no held-out number yet**; its first
held-out evaluation needs its own dated amendment and fresh data (fresh Med days or SYKE 2022), never the spent reserve.
LIB-R4 (run 096) stays frozen and all its reported numbers stand. No development, reserved, sealed or SYKE 2022 crop was read.
