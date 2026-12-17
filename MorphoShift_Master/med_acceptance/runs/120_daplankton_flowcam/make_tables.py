"""Run 120: print the REPORT.md tables from metrics.json (no number is typed by hand). Read-only."""
import json
from pathlib import Path

M = json.loads((Path(__file__).resolve().parent / "metrics.json").read_text(encoding="utf-8"))
ORDER = ["V2", "IMG", "R4", "LIB_D"]


def pct(v):
    return f"{100 * v:.2f}"


def ci(v):
    return f"[{100 * v[0]:.2f}, {100 * v[1]:.2f}]"


def block(name, r):
    print(f"\n### {name} (n = {r['n']})\n")
    print("| Model | Macro-F1 | 95% CI | Accuracy | 95% CI | Balanced acc. | ECE (15) | Brier | Bray-Curtis | Terms |")
    print("|---|---:|---|---:|---|---:|---:|---:|---:|---:|")
    for m in ORDER:
        s = r["models"][m]
        print(f"| {m} | {pct(s['macro_f1'])} | {ci(s['ci_image']['macro_f1'])} | {pct(s['accuracy'])} | {ci(s['ci_image']['accuracy'])} | "
              f"{pct(s['balanced_accuracy'])} | {s['ece_15']:.4f} | {s['brier']:.4f} | {s['bray_curtis']:.4f} | {s.get('terms', '-')} |")
    print("\n| Paired difference | Macro-F1 (points) | 95% CI (image bootstrap) | Accuracy (points) | Primary question |")
    print("|---|---:|---|---:|---|")
    for k, v in r["paired"].items():
        print(f"| {k.replace('_minus_', ' minus ')} | {v['macro_f1_diff_pp']:+.2f} | [{v['ci_pp_image'][0]:+.2f}, {v['ci_pp_image'][1]:+.2f}] | "
              f"{v['accuracy_diff_pp']:+.2f} | {'yes' if v['primary_question'] else 'no'} |")


fc = M["fc_scored"]
block("FlowCam reserve", fc)
block("CytoSense early stop (source check)", M["cs_early_stop_source_check"])
labels = list(fc["models"]["V2"]["per_class"])
print("\n### Per-label F1 and recall on FlowCam (F1 / recall, percent)\n")
print("| Label | Support | " + " | ".join(ORDER) + " |")
print("|---|---:|" + "---:|" * len(ORDER))
for c in labels:
    cells = [f"{100 * fc['models'][m]['per_class'][c]['f1']:.1f} / {100 * fc['models'][m]['per_class'][c]['recall']:.1f}" for m in ORDER]
    print(f"| {c} | {fc['models']['V2']['per_class'][c]['support']} | " + " | ".join(cells) + " |")
print("\n### Predicted label histogram on FlowCam (column sums of the confusion matrix)\n")
print("| Label | True | " + " | ".join(ORDER) + " |")
print("|---|---:|" + "---:|" * len(ORDER))
for i, c in enumerate(labels):
    row = [str(int(sum(r[i] for r in fc["models"][m]["confusion"]))) for m in ORDER]
    print(f"| {c} | {fc['models']['V2']['per_class'][c]['support']} | " + " | ".join(row) + " |")
print("\nOther:", json.dumps({k: M[k] for k in ("library_nan_rate_fc", "noise_gated_share_fc", "seconds")}),
      "FC failures dropped:", len(M["fc_failures_dropped"]), "split:", json.dumps({k: v for k, v in M["split"].items() if not isinstance(v, dict)}))
