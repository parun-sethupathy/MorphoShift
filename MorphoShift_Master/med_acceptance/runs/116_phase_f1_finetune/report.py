"""Run 116: REPORT.md from metrics.json. The reading section is in READING.md (written after the numbers, by hand)."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
m = json.loads((H / "metrics.json").read_text())
M, C, A, S, B = m["models"], m["comparisons"], m["adoption"], m["sanity"], m["baseline_check"]
V = ["clean", "noise03h", "noise03f", "defocus", "motion"]
NAME = {"clean": "clean", "noise03h": "noise03 (harness)", "noise03f": "noise03 (full pipeline)", "defocus": "defocus r=1", "motion": "motion 5 px"}
MN = {"v2base": "LIB-R4 v2 (baseline)", "f1": "LIB-R4 v2 + F1", "img_base": "Image-only (run 092 recipe)",
      "img_f1": "Image-only twin (F1 backbone)", "f2": "LIB-R4 v2 + F2 (run 115, descriptive)", "img_f2": "Image-only F2 twin (run 115, descriptive)"}
ORDER = ("v2base", "f1", "img_base", "img_f1", "f2", "img_f2")
def iv(x): return f"[{x[0]:+.2f}, {x[1]:+.2f}]"
def iv0(x): return f"[{x[0]:.2f}, {x[1]:.2f}]"
L = ["# Run 116: Phase F1 last-stage fine-tuning on the 42 training days", "",
     f"Pre-registered in `AMENDMENT.md` (7 December 2026) before the first backbone fit. 27,385 crops, 42 days, `GroupKFold(5)`; intervals are paired day-clustered bootstrap (2,000 draws). **Verdict under the pre-registered rule: {A['verdict']}.**", "",
     "## Checks before any F1 number",
     f"- Run 115 baseline predictions reloaded: LIB-R4 v2 {B['macro_f1']['base']}, image-only {B['macro_f1']['imgbase']} (targets 91.52 and 95.88).",
     f"- Sanity step (glass-box backbone, outer fold 0, {S['held_out_crops']} held-out crops): training loss {S['loss_epoch1']} (epoch 1) to {S['loss_epoch3']} (epoch 3); held-out standardised concept MSE {S['heldout_mse_finetuned']} against {S['heldout_mse_frozen_run094']} for the frozen backbone's run 094 estimators (ratio {S['ratio']}, limit 1.10). Passed: {S['passed']}.", "",
     "## Training curves (mean loss per epoch)", "", "| Backbone | Epoch 1 | Epoch 2 | Epoch 3 | Fit crops | Minutes |", "|---|---|---|---|---|---|"]
for k, c in m["training_curves"].items():
    L.append(f"| {k} | " + " | ".join(str(x) for x in c["loss_per_epoch"]) + f" | {c['fit_crops']} | {c['seconds'] / 60:.0f} |")
L += ["", "Glass-box backbones: MSE on standardised concepts. Twin backbones: cross-entropy.", "",
      "## Macro-F1 by view (95% day interval)", "", "| Model | " + " | ".join(NAME[v] for v in V) + " |", "|---|" + "---|" * len(V)]
for k in ORDER:
    L.append(f"| {MN[k]} | " + " | ".join((f"{M[k][v]['macro_f1']:.2f} {iv0(M[k][v]['macro_f1_interval'])}" if v in M[k] else "n/a") for v in V) + " |")
L += ["", "## Drop from clean (points, 95% interval)", "", "| Model | " + " | ".join(NAME[v] for v in V[1:]) + " |", "|---|" + "---|" * 4]
for k in ORDER:
    L.append(f"| {MN[k]} | " + " | ".join((f"{M[k][v]['drop']:.2f} {iv0(M[k][v]['drop_interval'])}" if v in M[k] else "n/a") for v in V[1:]) + " |")
L += ["", "## Other metrics (clean view)", "", "| Model | Accuracy | Balanced accuracy | ECE (15 bins) | Bray-Curtis | Mean residual share |", "|---|---|---|---|---|---|"]
for k in ORDER:
    c = M[k]["clean"]
    L.append(f"| {MN[k]} | {c['accuracy']} | {c['balanced_accuracy']} | {c['ece_15']} | {c['bray_curtis']} | {c.get('mean_residual_share', 'n/a')} |")
L += ["", "Every metric for every view, and per-class F1, are in `metrics.json`.", "",
      "## Paired differences, F1 minus baseline (macro-F1 points, 95% day interval)", "",
      "| View | Glass-box (F1 - v2) | Twin (F1 backbone - frozen) | Glass-box gain minus twin gain |", "|---|---|---|---|"]
for v in ("clean", "noise03f", "defocus", "motion"):
    a, b, f = C["f1_minus_v2base"][v], C["img_f1_minus_img_base"][v], C["fairness_readout"][v]
    L.append(f"| {NAME[v]} | {a['diff_pp']:+.2f} {iv(a['interval'])} | {b['diff_pp']:+.2f} {iv(b['interval'])} | {f['glass_box_gain_minus_twin_gain_pp']:+.2f} {iv(f['interval'])} |")
a = C["f1_minus_v2base"]["noise03h"]
L.append(f"| {NAME['noise03h']} | {a['diff_pp']:+.2f} {iv(a['interval'])} | n/a | n/a |")
L += ["", "Gap to the image-only model (glass-box minus image-only, same backbone treatment):", "", "| View | Baseline gap | F1 gap |", "|---|---|---|"]
for v in ("clean", "noise03f", "defocus", "motion"):
    L.append(f"| {NAME[v]} | {C['v2base_minus_img_base'][v]['diff_pp']:+.2f} {iv(C['v2base_minus_img_base'][v]['interval'])} | {C['f1_minus_img_f1'][v]['diff_pp']:+.2f} {iv(C['f1_minus_img_f1'][v]['interval'])} |")
L += ["", "## Change of the drop, F1 minus baseline (negative means F1 is more robust)", "", "| View | F1 drop | v2 drop | Change [95%] |", "|---|---|---|---|"]
for k, d in C["drop_change_f1_vs_v2"].items():
    L.append(f"| {k} | {d['f1_drop']:.2f} | {d['v2_drop']:.2f} | {d['drop_change_pp']:+.2f} {iv(d['interval'])} |")
L += ["", "## Descriptive only: F1 minus F2 (run 115); no selection between them", "", "| View | Glass-box F1 - F2 | Twin F1 - F2 |", "|---|---|---|"]
for v in V:
    a = C["descriptive_f1_minus_f2"][v]
    b = C["descriptive_img_f1_minus_img_f2"].get(v)
    L.append(f"| {NAME[v]} | {a['diff_pp']:+.2f} {iv(a['interval'])} | " + (f"{b['diff_pp']:+.2f} {iv(b['interval'])}" if b else "n/a") + " |")
L += ["", "## Adoption check (pre-registered, item by item)", "", "| Item | Result | Pass |", "|---|---|---|"]
for k, d in A.items():
    if isinstance(d, dict) and "pass" in d:
        L.append(f"| {k} | {json.dumps({x: y for x, y in d.items() if x != 'pass'})} | {d['pass']} |")
L += ["", f"Switch threshold (+1.0 with the lower bound above 0): {A['switch_threshold_plus_1.0_lower_bound_above_0']}.", "",
      f"Configurations tried: {m['configurations_tried']}. No search, no second configuration.", ""]
rd = H / "READING.md"
if rd.exists():
    L += [rd.read_text(encoding="utf-8").strip(), ""]
L += ["## Limits",
      "- Development evidence on the 42 training days only; SYKE 2022 untouched.",
      "- Absolute macro-F1 intervals sit mostly below the point estimate because a day resample can miss a class, which then scores 0. Paired differences share the draws and are less affected.",
      "- Fold structure leak shared in kind with the baseline: a crop's features come from the backbone that held its day out, but the estimators and the 5-fold head of other folds are trained on features from backbones that saw that day.",
      "- The harness noise03 view perturbs only the library. Noise03, defocus and motion were never trained in F1 (clean crops only).", ""]
(H / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
