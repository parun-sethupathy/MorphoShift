"""Run 113 helper: reads the three Phase C metrics.json files (read-only) and prints the numbers used in PHASE_C_SUMMARY.md."""
import json
from pathlib import Path
R = Path(__file__).resolve().parent.parent
a = json.load(open(R / "110_whoi2014_temporal/metrics.json"))
b = json.load(open(R / "111_zoolake/metrics.json"))
c = json.load(open(R / "112_whoi22/metrics.json"))["directions"]["A_s3train_s2test"]
f = lambda v: f"{v:.3f}"
ci = lambda x: f"[{x[0]:.3f}, {x[1]:.3f}]"
sg = lambda v: f"{v:+.3f}"
out = {}
M = [("V2", "LIB-R4 v2"), ("R4", "LIB-R4"), ("LIB_D", "LIB-D"), ("IMG", "Image-only")]
rows = []
for k, name in M:
    m = a["models"][k]
    d = a["comparisons"][f"{k}_minus_IMG"] if k != "IMG" else None
    rows.append(("WHOI 2014 (D1, 27 days)", name, f(m["D1"]), ci(m["day_bootstrap_ci"]["D1"]), f"{sg(d['point']['D1'])} {ci(d['day_bootstrap_ci']['D1'])}" if d else "-", f(m["accuracy"]), f"{m['ece_15']:.3f}"))
for key, label in (("zl", "ZooLake test (macro-F1)"), ("zl2", "ZooLake2.0 test (macro-F1)")):
    t = b[key]["test"]
    for k, name in M:
        m = t["per_model"][k]
        p = t["paired"].get(f"{k}_minus_IMG")
        rows.append((label, name, f(m["macro_f1"]), ci(m["image_bootstrap_ci"]["macro_f1"]), f"{sg(p['point']['macro_f1'])} {ci(p['image_bootstrap_ci']['macro_f1'])}" if p else "-", f(m["accuracy"]), f"{m['ece_15']:.3f}"))
o = b["zl2"]["ood"]
for k, name in M:
    m = o["per_model"][k]
    p = o["paired"].get(f"{k}_minus_IMG")
    rows.append(("ZooLake2 OOD (macro-OOD F1)", name, f(m["macro_ood"]["macro_f1"]), ci(m["cell_bootstrap_ci"]["macro_macro_f1"]), f"{sg(p['point']['macro_macro_f1'])} {ci(p['cell_bootstrap_ci']['macro_macro_f1'])}" if p else "-", f(m["macro_ood"]["accuracy"]), f"{m['micro_calibration']['ece_15']:.3f}"))
for k, name in M:
    m = c["models"][k]
    p = c["paired"].get(f"{k}_minus_IMG")
    rows.append(("WHOI22 (macro-F1)", name, f(m["macro_f1"]), ci(m["image_bootstrap_ci"]["macro_f1"]), f"{sg(p['point']['macro_f1'])} {ci(p['image_bootstrap_ci']['macro_f1'])}" if p else "-", f(m["accuracy"]), f"{m['ece_15']:.3f}"))
print("| Benchmark | Model | Headline | 95% interval | Paired difference vs image-only | Accuracy | ECE |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(r) + " |")
print()
print("V2-LIBD: WHOI14 D1", sg(a["comparisons"]["V2_minus_LIB_D"]["point"]["D1"]), ci(a["comparisons"]["V2_minus_LIB_D"]["day_bootstrap_ci"]["D1"]),
      "| ZL", sg(b["zl"]["test"]["paired"]["V2_minus_LIB_D"]["point"]["macro_f1"]), ci(b["zl"]["test"]["paired"]["V2_minus_LIB_D"]["image_bootstrap_ci"]["macro_f1"]),
      "| ZL2", sg(b["zl2"]["test"]["paired"]["V2_minus_LIB_D"]["point"]["macro_f1"]),
      "| OOD", sg(o["paired"]["V2_minus_LIB_D"]["point"]["macro_macro_f1"]), ci(o["paired"]["V2_minus_LIB_D"]["cell_bootstrap_ci"]["macro_macro_f1"]),
      "| WHOI22", sg(c["paired"]["V2_minus_LIB_D"]["point"]["macro_f1"]), ci(c["paired"]["V2_minus_LIB_D"]["image_bootstrap_ci"]["macro_f1"]))
print("micro-OOD F1", {k: f(o['per_model'][k]['micro_ood']['macro_f1']) for k, _ in M})
print("WHOI14 BC pooled", {k: f(a['models'][k]['bray_curtis_pooled']) for k, _ in M}, "pooled macroF1", {k: f(a['models'][k]['pooled_macro_f1']) for k, _ in M})
print("WHOI14 D2", {k: f(a['models'][k]['D2']) for k, _ in M})
print("ZL BC", {k: f(b['zl']['test']['per_model'][k]['bray_curtis']) for k, _ in M}, "OOD BC macro", {k: f(o['per_model'][k]['macro_ood']['bray_curtis']) for k, _ in M})
print("WHOI22 swapped", {k: f(json.load(open(R / '112_whoi22/metrics.json'))['directions']['B_s2train_s3test']['models'][k]['macro_f1']) for k, _ in M})
print("WHOI22 k0 V2", f(c["models"]["V2_k0"]["macro_f1"]), "brier", {k: c['models'][k]['brier'] for k, _ in M})
