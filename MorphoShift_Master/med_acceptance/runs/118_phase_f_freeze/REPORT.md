# Run 118: Phase F freeze (8 December 2026)

Pre-registered in `AMENDMENT.md` (8 December 2026) before any refit. The development window that was due to end on 27 December 2026 closes early: both declared options have been run (F2 in run 115, F1 in run 116), and nothing else was declared. Data: the 27,385 crops of the 42 training days. SYKE 2022, DAPlankton and the Med reserved test were not opened.

## What is frozen

| Model | Files | Status |
|---|---|---|
| F2 (glass-box) | `f2_bundle.joblib`, `f2_estimator_seed42.pt`, `f2_estimator_seed43.pt`, `f2_estimator_seed44.pt` | new, refitted on all 42 days |
| F2 twin (image-only) | `f2_twin.joblib` | new, refitted on all 42 days |
| LIB-R4 v2 | run 108 `models.joblib` | re-verified, unchanged |
| LIB-R4 | run 096 `models.joblib` | re-verified, unchanged |
| Image-only 092 | run 092 `image_only.joblib` | re-verified, unchanged |
| F1 and its twin | none | not frozen: F1 failed the adoption rule in run 116 |

## Re-verification of earlier frozen files
- Run 108 `frozen.json`: 12 files, 0 mismatches.
- LIB-R4 (`MorphoShift_Master/med_acceptance/runs/096_library_cbm/models.joblib`) matches run 097 `frozen.json`: True.
- Image-only 092 (`MorphoShift_Master/med_acceptance/runs/092_full_training/image_only.joblib`) matches run 097 `frozen.json`: True.

## Code-path check (before the F2 refit)
The same code, given clean rows only and the run 094 estimates, refitted LIB-R4 v2 on all rows. Ridge coefficients identical to run 108: True; PCA components identical: True; library fill medians identical: True; swap fill median identical: True. Its predictions agree with run 108's frozen head on 100.00% of crops (in-sample macro-F1 94.9, run 108 logged the same sanity value).

## F2 refit on all 42 days
- Head, Ridge and PCA: 82,155 rows (clean, noise and blur view of every crop), fitted in 155.7 s. Ridge and PCA use the cross-fitted run 115 F2 estimates; the head trains on recorded values. 53 terms; pairs efd_h3 & skel_branch_pts, efd_h3 & skel_width_cv, efd_h4 & skel_branch_pts (all allowed: True); 0 of 10 declared curves non-monotonic.
- Estimators: 16 outputs, seeds 42, 43 and 44, 40 epochs, wide network, on 82,155 rows (the same three views), fit times 50.5 s, 69.1 s, 49.5 s. Saved in the run 044 format; the frozen `restore(path, 386, 16)` reloads each file and reproduces its predictions.
- Twin: run 092 recipe on the 386 Swin features of the same 82,155 rows, 44.0 s, 177 solver iterations.

## In-sample sanity (not a performance estimate)

| Check | Macro-F1 | Agreement with run 115 CV predictions |
|---|---|---|
| F2 head, clean crops, cross-fitted run 115 estimates | 94.25 | 96.24% |
| F2 head, clean crops, the frozen full-data estimators | 94.62 | 95.47% |
| F2 twin, clean crops | 98.8 | 97.48% |

These numbers are computed on the crops the models were fitted on, so they are higher than the cross-validated values of run 115 (F2 91.92, twin in `runs/115_phase_f2_augmentation/metrics.json`). They show that the frozen files load and behave like the cross-validated fold models; they are not evidence of accuracy. The estimators saw every crop here, so the full-data estimates are closer to the recorded values than out-of-fold estimates would be.

## Loader check
`work/loader_check.py` loads the frozen files the way `score_syke.py` does (hash checks, `restore`, `forecast`, and the script's own `v2_inputs` and `residual_share` code, read from its source without importing it) on the clean training crops: F2 macro-F1 94.62 (equal to the value above), mean residual share 0.0398, classes in the expected order: True; twin 98.8 with `predict_proba` of shape [27385, 15].

## Scoring entries
`SCORING_ENTRIES.md` holds the line `F1 scored: no`, the `PHASE_F` values for F2 and F2_TWIN in the format `runs/117_phase_d_prep/score_syke.py` loads, and the SHA-256 of every file. The F2 entry carries its three estimators; the script comment that says F2 uses the run 044 estimators is wrong for this F2 and must be corrected when the entries are pasted. No second Swin pass is needed. Pass order: V2, LIB_R4, IMG092, F2, F2_TWIN.

## Limits
- The frozen F2 has no held-out estimate of its own; its expected accuracy is the run 115 cross-validated result (clean +0.40 over LIB-R4 v2, interval reaching -0.03; full-pipeline noise03 drop 1.29). SYKE 2022 is the first held-out test.
- At SYKE 2022 the F2 head sees estimates from estimators that never saw those crops, as in cross-validation; the in-sample rows above do not have that property.
- The twin gained more from F2's views than the glass-box model did in run 115 (motion: glass-box gain minus twin gain -2.24, interval excludes zero).

`frozen.json` lists the SHA-256 of 21 files (models, code, and the run 115 inputs of the refit).
