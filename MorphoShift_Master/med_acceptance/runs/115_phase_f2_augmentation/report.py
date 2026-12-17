"""Run 115: REPORT.md from metrics.json (plain tables; the verdict text follows the pre-registered adoption rule)."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
m = json.loads((H / "metrics.json").read_text())
M, C, A, G = m["models"], m["comparisons"], m["adoption"], m["gate"]
V = ["clean", "noise03h", "noise03f", "defocus", "motion"]
NAME = {"clean": "clean", "noise03h": "noise03 (harness: library only)", "noise03f": "noise03 (full pipeline)", "defocus": "defocus r=1", "motion": "motion 5 px"}
MN = {"v2base": "LIB-R4 v2 (baseline)", "f2": "LIB-R4 v2 + F2", "img_base": "Image-only (run 092 recipe, clean rows)", "img_f2": "Image-only twin (F2 rows)"}
def iv(x): return f"[{x[0]:+.2f}, {x[1]:+.2f}]"
L = ["# Run 115: Phase F2 augmentation on the 42 training days", "",
     f"Pre-registered in `AMENDMENT.md` (6 December 2026) before any augmented view was computed for fitting. 27,385 crops, 42 days, `GroupKFold(5)`, intervals are paired day-clustered bootstrap (2,000 draws). **Verdict under the pre-registered rule: {A['verdict']}.**", "",
     "## Gate (recorded after the amendment)",
     f"LIB-R4 v2 reproduced {G['macro_f1']['v2_clean']} macro-F1 and harness noise03 drop {G['v2_harness_noise03_drop']} (targets 91.52 and 1.46); this run's matrices were array-identical to run 105's. Refit estimators reproduced run 094's cached clean estimates exactly. Encoder check against run 008 features: max abs difference {G['encode_check_vs_run008']['max_abs_diff']} (half precision rounding). One estimator refit took about 18 to 28 s (17,000 to 20,000 rows). Baseline image-only head: {G['macro_f1']['img_clean']} clean, full-pipeline noise03 drop {G['img_full_pipeline_noise03_drop']}; baseline LIB-R4 v2 full-pipeline noise03 drop {G['v2_full_pipeline_noise03_drop']}.", "",
     "## Macro-F1 by view (95% day interval)", "", "| Model | " + " | ".join(NAME[v] for v in V) + " |", "|---|" + "---|" * len(V)]
for k in ("v2base", "f2", "img_base", "img_f2"):
    L.append(f"| {MN[k]} | " + " | ".join((f"{M[k][v]['macro_f1']:.2f} {iv(M[k][v]['macro_f1_interval']).replace('+','')}" if v in M[k] else "n/a") for v in V) + " |")
L += ["", "## Drop from clean (points, 95% interval of the drop)", "", "| Model | " + " | ".join(NAME[v] for v in V[1:]) + " |", "|---|" + "---|" * 4]
for k in ("v2base", "f2", "img_base", "img_f2"):
    L.append(f"| {MN[k]} | " + " | ".join((f"{M[k][v]['drop']:.2f} {iv(M[k][v]['drop_interval']).replace('+','')}" if v in M[k] else "n/a") for v in V[1:]) + " |")
L += ["", "## Other metrics (clean view)", "", "| Model | Accuracy | Balanced accuracy | ECE (15 bins) | Bray-Curtis | Mean residual share |", "|---|---|---|---|---|---|"]
for k in ("v2base", "f2", "img_base", "img_f2"):
    c = M[k]["clean"]
    L.append(f"| {MN[k]} | {c['accuracy']} | {c['balanced_accuracy']} | {c['ece_15']} | {c['bray_curtis']} | {c.get('mean_residual_share', 'n/a')} |")
L += ["", "Accuracy, balanced accuracy, ECE and Bray-Curtis for every view, and per-class F1, are in `metrics.json`.", "",
     "## Paired differences, F2 minus baseline (macro-F1 points, 95% day interval)", "", "| View | Glass-box (F2 - v2) | Twin (F2 rows - clean rows) | Glass-box gain minus twin gain |", "|---|---|---|---|"]
for v in ("clean", "noise03f", "defocus", "motion"):
    a, b, f = C["f2_minus_v2base"][v], C["img_f2_minus_img_base"][v], C["fairness_readout"][v]
    L.append(f"| {NAME[v]} | {a['diff_pp']:+.2f} {iv(a['interval'])} | {b['diff_pp']:+.2f} {iv(b['interval'])} | {f['glass_box_gain_minus_twin_gain_pp']:+.2f} {iv(f['interval'])} |")
a = C["f2_minus_v2base"]["noise03h"]
L.append(f"| {NAME['noise03h']} | {a['diff_pp']:+.2f} {iv(a['interval'])} | n/a | n/a |")
L += ["", "Gap to the image-only model (glass-box minus image-only, same training rows): ", "", "| View | Baseline gap | F2 gap |", "|---|---|---|"]
for v in ("clean", "noise03f", "defocus", "motion"):
    L.append(f"| {NAME[v]} | {C['v2base_minus_img_base'][v]['diff_pp']:+.2f} {iv(C['v2base_minus_img_base'][v]['interval'])} | {C['f2_minus_img_f2'][v]['diff_pp']:+.2f} {iv(C['f2_minus_img_f2'][v]['interval'])} |")
L += ["", "## Change of the drop, F2 minus baseline (points; negative means F2 is more robust)", "", "| View | F2 drop | v2 drop | Change [95%] |", "|---|---|---|---|"]
for k, d in C["drop_change_f2_vs_v2"].items():
    L.append(f"| {k} | {d['f2_drop']:.2f} | {d['v2_drop']:.2f} | {d['drop_change_pp']:+.2f} {iv(d['interval'])} |")
L += ["", "## Adoption check (pre-registered, item by item)", "", "| Item | Result | Pass |", "|---|---|---|"]
for k, d in A.items():
    if isinstance(d, dict) and "pass" in d:
        L.append(f"| {k} | {json.dumps({x: y for x, y in d.items() if x != 'pass'})} | {d['pass']} |")
L += ["", f"Switch threshold (+1.0 with the lower bound above 0): {A['switch_threshold_plus_1.0_lower_bound_above_0']}.", "",
      f"Configurations tried: {m['configurations_tried']}. No search, no second configuration.", "",
      "## Reading",
      "- **F2 passes the pre-registered adoption rule** and is a replacement candidate for the one-shot SYKE 2022 pass. It does not reach the switch threshold: the clean gain is +0.40 with an interval reaching -0.03, so on clean crops F2 is equivalent to LIB-R4 v2, not better.",
      "- The gain is robustness. The full-pipeline noise03 drop falls from 5.98 to 1.29 points, and the drops under defocus and motion also shrink. The residual share falls from 0.0655 to 0.0424, so the glass-box part carries more of each decision. Bray-Curtis (0.040 to 0.048) and ECE (0.0063 to 0.0071) are slightly worse.",
      "- **The image-only twin gains as much or more from the same views.** The glass-box gain minus the twin gain is negative on every degraded view, and under motion (the untrained degradation) the difference, -2.24, excludes zero. Before F2, LIB-R4 v2 was ahead of the image-only head under motion (+1.81); after F2 on both, it is behind (-0.43). The one stress condition where the glass-box model led disappears once the comparator gets the same augmentation. The clean gap to image-only is unchanged at about 4 points.",
      "",
      "## Limits",
      "- Absolute macro-F1 intervals sit mostly below the point estimate because a day resample can miss a class, which then scores 0. Paired differences share the draws and are less affected.",
      "- Development evidence on the 42 training days only; no held-out confirmation. SYKE 2022 is untouched.",
      "- The harness noise03 view perturbs only the library (runs 105 and 106); the full-pipeline view is the realistic one and the only one the image-only models can be scored on.",
      "- Motion blur was not trained. Noise03 (SD 0.03) and defocus (r=1) lie inside the training ranges, so they are in-family checks.",
      "- Estimator leak shared by baseline and F2: Ridge and PCA are fitted on estimates whose estimators saw the held-out days (identical in both arms).",
      "- The baseline LIB-R4 v2 uses run 094's cached estimates for the clean view (identical to refit) and refit estimators for the other views.", ""]
(H / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
