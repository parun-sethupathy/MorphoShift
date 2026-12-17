"""Run 119: print the REPORT.md tables from metrics.json (no number is typed by hand). Read-only."""
import json
from pathlib import Path

M = json.loads((Path(__file__).resolve().parent / "metrics.json").read_text(encoding="utf-8"))
ms = M["models"]
ORDER = [m for m in ["V2", "LIB_R4", "IMG092", "F2", "F2_TWIN", "REF044", "LIB_R0"] if m in ms] + \
        [m for m in ms if m not in ["V2", "LIB_R4", "IMG092", "F2", "F2_TWIN", "REF044", "LIB_R0"]]
scored = list(M["classes_scored"])


def pct(v):
    return f"{100 * v:.2f}"


def ci(v):
    return f"[{100 * v[0]:.2f}, {100 * v[1]:.2f}]"


print(f"### Scored cohort (n = {M['n_scored']})\n")
print("Classes scored:", json.dumps(M["classes_scored"]), " below minimum:", json.dumps(M["classes_below_min"]))
print("\n| Model | Macro-F1 | 95% CI image | 95% CI block | Accuracy | 95% CI image | 95% CI block | Balanced acc. | ECE (15) | Brier | Bray-Curtis | Predicted outside the 4 classes (%) | Descriptive only |")
print("|---|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---|")
for m in ORDER:
    s = ms[m]
    print(f"| {m} | {pct(s['macro_f1'])} | {ci(s['ci_image']['macro_f1'])} | {ci(s['ci_block']['macro_f1'])} | {pct(s['accuracy'])} | "
          f"{ci(s['ci_image']['accuracy'])} | {ci(s['ci_block']['accuracy'])} | {pct(s['balanced_accuracy'])} | {s['ece_15']:.4f} | "
          f"{s['brier']:.4f} | {s['bray_curtis']:.4f} | {s['predicted_outside_scored_pct']:.2f} | {'yes' if s['descriptive_only'] else 'no'} |")

print("\n### Comparisons (macro-F1 difference, points)\n")
print("| Comparison | Rule | Difference | CI image | CI block | Governing interval | Per-class F1 differences (" + ", ".join(scored) + ") | Same-sign classes (+/-) | Accuracy diff | Verdict |")
print("|---|---|---:|---|---|---|---|---|---:|---|")
for k, r in M["comparisons"].items():
    cd = [r["per_class_f1_diff"][c] for c in scored]
    pos, neg = sum(d > 0 for d in cd), sum(d < 0 for d in cd)
    g = r["governing_interval_pp"]
    print(f"| {k.replace('_minus_', ' minus ')} | {r['rule']} | {r['diff_pp']:+.2f} | [{r['ci_pp_image'][0]:+.2f}, {r['ci_pp_image'][1]:+.2f}] | "
          f"[{r['ci_pp_block'][0]:+.2f}, {r['ci_pp_block'][1]:+.2f}] | [{g[0]:+.2f}, {g[1]:+.2f}] | "
          + ", ".join(f"{100 * d:+.1f}" for d in cd) + f" | {pos}/{neg} | {r['accuracy_diff_pp']:+.2f} | {r['verdict'] or 'descriptive'} |")

print("\n### Per-class F1 and recall (F1 / recall, percent)\n")
print("| Class | Support | " + " | ".join(ORDER) + " |")
print("|---|---:|" + "---:|" * len(ORDER))
for c in scored:
    cells = [f"{100 * ms[m]['per_class'][c]['f1']:.1f} / {100 * ms[m]['per_class'][c]['recall']:.1f}" for m in ORDER]
    print(f"| {c} | {ms['V2']['per_class'][c]['support']} | " + " | ".join(cells) + " |")

print("\n### Predicted label counts (columns of the confusion matrix with at least one prediction by any model)\n")
cols = ms["V2"]["confusion"]["columns"]
tot = {m: [sum(r[j] for r in ms[m]["confusion"]["counts"]) for j in range(len(cols))] for m in ORDER}
print("| Predicted label | " + " | ".join(ORDER) + " |")
print("|---|" + "---:|" * len(ORDER))
for j, c in enumerate(cols):
    if any(tot[m][j] for m in ORDER):
        print(f"| {c} | " + " | ".join(str(tot[m][j]) for m in ORDER) + " |")

print("\n### Tier B (macro-F1 at least 82.0)\n")
for m, v in M["tier_b"].items():
    print(f"- {m}: {v['macro_f1_pct']:.2f}, meets: {'yes' if v['meets_0.82'] else 'no'}")
print("\n### S1, three genus-level classes", M["S1_three_genus_classes"]["classes"], "n =", M["S1_three_genus_classes"]["n"], "\n")
for m in ORDER:
    print(f"- {m}: {pct(M['S1_three_genus_classes']['macro_f1'][m])}")

print("\n### Top 3 predictions by source folder\n")
print("| Folder | " + " | ".join(ORDER) + " |")
print("|---|" + "---|" * len(ORDER))
for f in sorted(M["predictions_by_folder"]["V2"]):
    cells = []
    for m in ORDER:
        d = M["predictions_by_folder"][m][f]
        n = sum(d.values())
        cells.append("; ".join(f"{k} {100 * v / n:.0f}%" for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:3]))
    print(f"| {f} | " + " | ".join(cells) + " |")

print("\nOther:", json.dumps({k: M[k] for k in ("residual_share_mean", "library_nan_rate", "noise_gated_share", "seconds",
                                             "load_or_measure_failures_dropped")}))
