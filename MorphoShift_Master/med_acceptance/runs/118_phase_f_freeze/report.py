"""Run 118: REPORT.md from frozen.json (plain prose and tables)."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
F = json.loads((H / "frozen.json").read_text())
C, V = F["checks"], F["reverified"]
LC = json.loads((H / "work" / "loader_check.json").read_text())
cp, hd, es, tw = C["code_path_vs_run108"], C["f2_head"], C["f2_estimators"], C["f2_twin"]
L = ["# Run 118: Phase F freeze (8 December 2026)", "",
     "Pre-registered in `AMENDMENT.md` (8 December 2026) before any refit. The development window that was due to end on "
     "27 December 2026 closes early: both declared options have been run (F2 in run 115, F1 in run 116), and nothing "
     "else was declared. Data: the 27,385 crops of the 42 training days. SYKE 2022, DAPlankton and the Med reserved test "
     "were not opened.", "",
     "## What is frozen", "",
     "| Model | Files | Status |", "|---|---|---|",
     "| F2 (glass-box) | `f2_bundle.joblib`, `f2_estimator_seed42.pt`, `f2_estimator_seed43.pt`, `f2_estimator_seed44.pt` | new, refitted on all 42 days |",
     "| F2 twin (image-only) | `f2_twin.joblib` | new, refitted on all 42 days |",
     "| LIB-R4 v2 | run 108 `models.joblib` | re-verified, unchanged |",
     "| LIB-R4 | run 096 `models.joblib` | re-verified, unchanged |",
     "| Image-only 092 | run 092 `image_only.joblib` | re-verified, unchanged |",
     "| F1 and its twin | none | not frozen: F1 failed the adoption rule in run 116 |", "",
     "## Re-verification of earlier frozen files",
     f"- Run 108 `frozen.json`: {V['run108_frozen_json']['files']} files, {len(V['run108_frozen_json']['bad'])} mismatches.",
     f"- LIB-R4 (`{V['LIB_R4_run096']['file']}`) matches run 097 `frozen.json`: {V['LIB_R4_run096']['matches_run097_frozen_json']}.",
     f"- Image-only 092 (`{V['IMG092_run092']['file']}`) matches run 097 `frozen.json`: {V['IMG092_run092']['matches_run097_frozen_json']}.", "",
     "## Code-path check (before the F2 refit)",
     "The same code, given clean rows only and the run 094 estimates, refitted LIB-R4 v2 on all rows. "
     f"Ridge coefficients identical to run 108: {cp['ridge_coef']}; PCA components identical: {cp['pca_components']}; "
     f"library fill medians identical: {cp['library_fill_median']}; swap fill median identical: {cp['swap_fill_median']}. "
     f"Its predictions agree with run 108's frozen head on {100 * cp['prediction_agreement_with_run108']:.2f}% of crops "
     f"(in-sample macro-F1 {cp['in_sample_macro_f1_estimate_view']}, run 108 logged the same sanity value).", "",
     "## F2 refit on all 42 days",
     f"- Head, Ridge and PCA: {hd['rows']:,} rows (clean, noise and blur view of every crop), fitted in {hd['seconds']} s. "
     f"Ridge and PCA use the cross-fitted run 115 F2 estimates; the head trains on recorded values. {hd['n_terms']} terms; "
     f"pairs {', '.join(hd['pairs'])} (all allowed: {hd['pairs_allowed']}); {hd['declared_curves_non_monotonic']} of "
     f"{hd['declared_curves_present']} declared curves non-monotonic.",
     f"- Estimators: 16 outputs, seeds 42, 43 and 44, 40 epochs, wide network, on {es['rows']:,} rows (the same three "
     f"views), fit times {', '.join(f'{v} s' for v in es['seconds'].values())}. Saved in the run 044 format; the frozen "
     "`restore(path, 386, 16)` reloads each file and reproduces its predictions.",
     f"- Twin: run 092 recipe on the 386 Swin features of the same {tw['rows']:,} rows, {tw['seconds']} s, "
     f"{tw['iterations']} solver iterations.", "",
     "## In-sample sanity (not a performance estimate)", "",
     "| Check | Macro-F1 | Agreement with run 115 CV predictions |", "|---|---|---|",
     f"| F2 head, clean crops, cross-fitted run 115 estimates | {hd['in_sample_macro_f1_clean_crossfitted_estimates']} | {100 * hd['agreement_with_run115_cv_predictions']:.2f}% |",
     f"| F2 head, clean crops, the frozen full-data estimators | {es['in_sample_macro_f1_clean_full_data_estimators']} | {100 * es['agreement_with_run115_cv_predictions']:.2f}% |",
     f"| F2 twin, clean crops | {tw['in_sample_macro_f1_clean']} | {100 * tw['agreement_with_run115_cv_predictions']:.2f}% |", "",
     "These numbers are computed on the crops the models were fitted on, so they are higher than the cross-validated values "
     "of run 115 (F2 91.92, twin in `runs/115_phase_f2_augmentation/metrics.json`). They show that the frozen files load and "
     "behave like the cross-validated fold models; they are not evidence of accuracy. The estimators saw every crop here, "
     "so the full-data estimates are closer to the recorded values than out-of-fold estimates would be.", "",
     "## Loader check",
     f"`work/loader_check.py` loads the frozen files the way `score_syke.py` does (hash checks, `restore`, `forecast`, and "
     f"the script's own `v2_inputs` and `residual_share` code, read from its source without importing it) on the clean "
     f"training crops: F2 macro-F1 {LC['f2_macro_f1_via_score_syke_v2_inputs']} (equal to the value above), mean residual "
     f"share {LC['f2_mean_residual_share']}, classes in the expected order: {LC['f2_classes_match']}; twin "
     f"{LC['twin_macro_f1']} with `predict_proba` of shape {LC['twin_predict_proba_shape']}.", "",
     "## Scoring entries",
     "`SCORING_ENTRIES.md` holds the line `F1 scored: no`, the `PHASE_F` values for F2 and F2_TWIN in the format "
     "`runs/117_phase_d_prep/score_syke.py` loads, and the SHA-256 of every file. The F2 entry carries its three "
     "estimators; the script comment that says F2 uses the run 044 estimators is wrong for this F2 and must be corrected "
     "when the entries are pasted. No second Swin pass is needed. Pass order: V2, LIB_R4, IMG092, F2, F2_TWIN.", "",
     "## Limits",
     "- The frozen F2 has no held-out estimate of its own; its expected accuracy is the run 115 cross-validated result "
     "(clean +0.40 over LIB-R4 v2, interval reaching -0.03; full-pipeline noise03 drop 1.29). SYKE 2022 is the first "
     "held-out test.",
     "- At SYKE 2022 the F2 head sees estimates from estimators that never saw those crops, as in cross-validation; the "
     "in-sample rows above do not have that property.",
     "- The twin gained more from F2's views than the glass-box model did in run 115 (motion: glass-box gain minus twin "
     "gain -2.24, interval excludes zero).", "",
     f"`frozen.json` lists the SHA-256 of {len(F['files'])} files (models, code, and the run 115 inputs of the refit)."]
(H / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
