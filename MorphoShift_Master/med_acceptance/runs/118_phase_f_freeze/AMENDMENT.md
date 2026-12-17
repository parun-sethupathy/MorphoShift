# Run 118: Phase F freeze (freeze amendment, 8 December 2026)

Written before any refit. The desktop session, to which the user delegated project decisions overnight (7 December 2026, 23:30), sent the go after verifying run 116.

## Early close of the development window
The window was declared to end at the latest on 27 December 2026. Every declared option has been run: F2 augmentation (run 115, passed adoption), F1 last-stage fine-tuning (run 116, failed adoption: **no F1 model**), F3 synthetic images excluded, no combined configuration declared. Nothing remains to develop, so **the window closes today, 8 December 2026**. Nothing is changed after freezing.

## What is frozen
1. **Already frozen, re-verified only (no refit):** LIB-R4 v2 (run 108, its `frozen.json`), LIB-R4 (run 096 `models.joblib`) and the image-only run 092 head (`092_full_training/image_only.joblib`), the last two against run 097's `frozen.json`.
2. **F2 model** (run 115 configuration), refitted on all 42 training days (27,385 crops):
   - F2 estimators: 16 wide-MLP estimators (run 094 settings, seeds 42, 43, 44, 40 epochs) on the clean, noise and blur rows of all crops (clean recorded targets), saved in the run 044 projection format (`save_projection`) so the frozen `restore(path, 386, 16)` and `forecast` read them.
   - Ridge(alpha=1), PCA(4, random_state=42), library and swap fill medians, and the run 108 EBM head (3 interactions, inverse class-frequency weights per crop on each of its three rows, G4 allowed pairs, G1 monotonisation of the 10 declared curves) on all 27,385 x 3 rows, through run 115's `build_fit` with one all-rows fold. As in run 115's harness (and run 108), the head's fitting rows carry **recorded** concept values (run 095 policy) with each row's own-view library and swapped measured column, and the Ridge/PCA rows carry the **cross-fitted** run 115 F2 estimates (run 094 outer folds) of the row's view; the full-data estimators are used only at scoring time, as run 108 used run 094 cross-fitted estimates for its Ridge and the frozen estimators at scoring.
   - Bundle in run 108's format (keys `LIB_R4_v2`, `ridge`, `pca`, `names`, `library_columns`, `library_fill_median`, `swap`, `kept_input_columns`, `schema_23`, plus `monotone_pairs`, `allowed_group_pairs`, `groups`, `training_rows`).
3. **F2 twin:** run 092 recipe (`StandardScaler` + `LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42)`) on the 386 Swin features of the three rows per crop, all 42 days.
4. F1 model and F1 twin: **not frozen** (F1 failed adoption). `SCORING_ENTRIES.md` says "F1 scored: no".

## Checks (in-sample sanity only)
- Code-path check: the same full-data code with clean rows only and run 094 estimates must reproduce run 108's frozen LIB-R4 v2 (identical Ridge and PCA, identical predictions on the training crops).
- After each refit: in-sample macro-F1 on the 42 days and agreement with the run 115 cross-validated predictions. No other number is computed.

## Outputs
`run.py`, `run_log.txt`, `f2_bundle.joblib`, `f2_estimator_seed{42,43,44}.pt`, `f2_twin.joblib`, `frozen.json` (SHA-256 of every frozen file, the run 118 code and the run 115 code paths used), `SCORING_ENTRIES.md`, `REPORT.md`. No SYKE 2022, DAPlankton or Med reserve access; no edit to earlier runs or frozen files.
