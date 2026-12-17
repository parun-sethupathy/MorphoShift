"""Writes REPORT.md of run 101 from metrics.json (all numbers come from that file)."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = json.loads((HERE / "metrics.json").read_text())


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def ci(d, key="diff_pp", lo="lo_pp", hi="hi_pp"):
    return f"{d[key]:+.2f} [{d[lo]:+.2f}, {d[hi]:+.2f}]"


def pct(v):
    return f"{100 * v:.1f}%"


s, t, cur = M["m1_residual_share"], M["m2_triplet"], M["m2_intervention_curve"]
c3, a3 = M["m3_conditional_information"], M["m3_addendum1_post_hoc"]
probe, suf, loc, bud = c3["leakage_probe"], M["m4_sufficiency"], M["m4_localisation"], M["m5_budget_curve"]
st, de = a3["stabilised"], a3["declared"]
sa, sb = suf["a_dev_frozen_true_vs_shuffled_pcs"], suf["b_training_cv_k4_vs_shuffled_pcs"]
yn = lambda b: "met" if b else "not met"

p = []
p.append("""# Run 101: residual audit of the frozen LIB-R4

Exploratory, development-only. Nothing here is confirmatory. Rules and metrics were fixed in `AMENDMENT.md` before computing,
except Addendum 1, which is post hoc and labelled below. The frozen LIB-R4 is unchanged and stays the model of record. The
spent reserved test, the sealed reserve and SYKE 2022 were not read. Development gate: LIB-R4, LIB-R4 intervened, LIB-R0,
REF044, IMG090 and IMG092 reproduce the saved predictions for all 9,598 crops.""")

p.append("## Summary\n\n" + table(["Question", "Result", "Pre-declared rule"], [
    ["Is the residual a minor channel?", f"mean share {pct(s['mean'])}; {s['decisive_rate_terms_removed_pct']}% / {s['decisive_rate_pcs_at_training_mean_pct']}% of decisions change",
     yn(M["m1_rule_minor_channel"])],
    ["Do decisions run through named inputs?", f"C− {t['C_minus']['diff_pp']:+.2f} pp; R− {t['R_minus']['diff_pp']:+.2f} pp",
     yn(t["rule_named_inputs_signature"]) + " (R− interval reaches past 5 pp)"],
    ["Is uncertainty-ordered intervention better than random?", f"AUC {cur['uncertainty']['auc_f1_points']} vs {cur['random']['auc_f1_points']}",
     yn(cur["rule_uncertainty_ordering_informative"]) + ", by a negligible margin"],
    ["Does the residual carry label information beyond named inputs?",
     f"declared estimator diverged; stabilised (post hoc) {st['delta_nats_per_crop']} nats [{st['lo']}, {st['hi']}]",
     "declared: not interpretable; post hoc: yes, small"],
    ["Do named inputs leak into the residual?", f"{probe['n_inputs_r2_ge_0.10']} of 46 inputs with R² ≥ 0.10, max {probe['max_nonlinear_r2']}", "leakage flagged"],
    ["Sufficiency (true vs shuffled PCs)", f"dev {ci(sa)}; train CV {ci(sb)}", yn(sa["passes"] and sb["passes"])],
    ["Localisation", f"Spearman {loc['spearman_dlogp_R4_vs_R0']} and {loc['spearman_dlogp_R4_vs_R4mean']}", yn(loc["passes"])],
]))

p.append("## 1. Per-decision residual share (development, 9,598 crops)\n\n" + table(
    ["mean", "5th", "50th", "95th", "99th", "max", "crops above 10%"],
    [[pct(s["mean"]), pct(s["p05"]), pct(s["p50"]), pct(s["p95"]), pct(s["p99"]), pct(s["max"]), pct(s["share_of_crops_above_10pct"])]]))
p.append(f"Residual-decisive rate: {s['decisive_rate_terms_removed_pct']}% when every residual term is removed "
         f"(macro-F1 {s['f1_terms_removed']} against {t['base_f1']}), {s['decisive_rate_pcs_at_training_mean_pct']}% when the 4 PCs "
         "are set to their training mean. The average is small, but about one crop in seven has a share above 10%.")
p.append(table(["Class", "share (true class)", "share (predicted class)", "decisions changed, terms removed (%)"],
               [[c, pct(v), pct(s["by_predicted_class"][c]) if c in s["by_predicted_class"] else "–",
                 s["decisive_by_true_class_terms_removed_pct"][c]] for c, v in s["by_true_class"].items()]))

names = {"C_plus": "C+ recorded values for the 16 estimated inputs", "C_minus": "C− class-mean vector of a wrong class",
         "R_minus": "R− residual PCs shuffled across crops", "R0": "R0 residual PCs at training mean"}
p.append(f"## 2. Intervention triplet (frozen LIB-R4: macro-F1 {t['base_f1']}, accuracy {t['base_accuracy']})\n\n" + table(
    ["Variant", "macro-F1", "Δ macro-F1, pp [95% day-clustered]", "Δ accuracy, pp", "fixes", "breaks"],
    [[n, t[k]["f1"], ci(t[k]), f"{t[k]['accuracy_diff_pp']:+.2f}", t[k]["fixes"], t[k]["breaks"]] for k, n in names.items()]))
r = t["C_plus_reproduces_096"]
p.append(f"C+ reproduces run 096: {r['here_pp']:+.2f} pp here against {r['run096_pp']:+.2f} pp "
         f"({'within' if r['within_0.05'] else 'outside'} ±0.05). Replacing the 16 estimated inputs (of 46 named) with another class's "
         "values destroys the decision; shuffling the residual costs a few points. R− is worse than R0, because a wrong residual misleads more "
         "than a missing one.")
p.append("### Intervention curve (correct the k most uncertain of the 16 concepts)\n\n" + table(
    ["order"] + [f"k={k}" for k in cur["uncertainty"]["k"]] + ["AUC"],
    [[o] + cur[o]["macro_f1"] + [cur[o]["auc_f1_points"]] for o in ("uncertainty", "random")]))
p.append(f"The uncertainty order beats the random order by {cur['uncertainty']['auc_f1_points'] - cur['random']['auc_f1_points']:.3f} "
         "AUC points. This meets the rule as written, but there is one random seed and no interval, and random is ahead at "
         "some k. Do not claim that seed disagreement is a useful guide for which concept to correct.")

rows = [[n, d["nll_named46"], d["nll_named_plus_residual50"], d["delta_nats_per_crop"], f"[{d['lo']}, {d['hi']}]",
         "yes" if d["all_folds_valid"] else "no"] for n, d in (("declared", de), ("stabilised (Addendum 1, post hoc)", st))]
p.append("## 3. Conditional information test (27,385 training crops, 42 days, grouped 5-fold)\n\n" + table(
    ["classifier", "NLL named (46)", "NLL named + residual (50)", "Δ nats per crop", "95% day-clustered", "valid in all folds"], rows))
p.append(table(["fold", "prior-only NLL", "declared named", "declared named+res", "stabilised named", "stabilised named+res", "stabilised Δ"],
               [[i + 1, a3["prior_only_nll_by_fold"][i], de["folds"]["named46"][i]["nll"], de["folds"]["named_plus_residual50"][i]["nll"],
                 st["folds"]["named46"][i]["nll"], st["folds"]["named_plus_residual50"][i]["nll"], st["delta_by_fold"][i]]
                for i in range(5)]))
p.append(f"The classifier declared in the amendment (default `HistGradientBoostingClassifier`) diverged during boosting in folds 4 "
         f"and 5. Its pooled named-input loss ({de['nll_named46']}) is worse than guessing from class frequencies, so its "
         f"ΔNLL of {c3['delta_nats_per_crop']} nats is not an information estimate. Under the one stabilised setting "
         f"(`learning_rate=0.05, l2_regularization=1.0`), fixed in Addendum 1 before it was run, all folds pass the validity "
         f"check and the residual lowers the loss by {st['delta_nats_per_crop']} nats per crop ({st['delta_bits_per_crop']} bits), "
         f"positive in every fold. That is about {100 * st['delta_nats_per_crop'] / st['nll_named46']:.0f}% of the loss left after "
         "the named inputs. The estimate depends on this classifier and is post hoc.")

p.append("Held-out accuracy per fold, stabilised classifier:\n\n" + table(
    ["fold", "named (46)", "named + residual (50)"],
    [[i + 1, st["folds"]["named46"][i]["accuracy"], st["folds"]["named_plus_residual50"][i]["accuracy"]] for i in range(5)]))

top = sorted(probe["nonlinear_r2"].items(), key=lambda kv: -(kv[1] if kv[1] is not None else -9))[:10]
p.append("### Leakage probe (cross-fitted R² of each named input from the 4 PCs)\n\n" + table(
    ["input (top 10)", "nonlinear R²", "linear R²"], [[k, v, probe["linear_r2"][k]] for k, v in top]))
p.append(f"{probe['n_inputs_r2_ge_0.10']} inputs reach the 0.10 flag (max {probe['max_nonlinear_r2']}, {probe['argmax']}). "
         "Linear R² is near or below zero, as expected after the Ridge step; the leakage that remains is nonlinear and modest. "
         "So the residual is not strictly independent of the named inputs.")

p.append("## 4. Benign-leakage tests\n\nThe source (Espinosa Zarlenga 2026) gives no formula. These are the closest operational "
         "versions, defined in `AMENDMENT.md`.\n\n" + table(
             ["sufficiency test", "Δ macro-F1, true minus shuffled PCs, pp [95%]", "passes"],
             [["(a) frozen model, development", ci(sa), sa["passes"]], ["(b) refitted k=4 head, training grouped CV", ci(sb), sb["passes"]]]))
p.append("(a) is the R− comparison of section 2 with the sign reversed, so it is not independent evidence. (b) refits both heads.")
p.append("### Localisation: single-concept intervention effects (mean Δ log p of the true class; Δ macro-F1 pp)\n\n" + table(
    ["concept", "LIB-R4", "LIB-R0", "LIB-R4, PCs at mean", "ΔF1 R4", "ΔF1 R0", "ΔF1 R4 mean"],
    [[c, loc["dlogp_LIB_R4"][i], loc["dlogp_LIB_R0"][i], loc["dlogp_LIB_R4_pcs_at_mean"][i], loc["df1_LIB_R4"][i],
      loc["df1_LIB_R0"][i], loc["df1_LIB_R4_pcs_at_mean"][i]] for i, c in enumerate(loc["concepts"])]))
p.append(f"Spearman ρ of the log-probability effects: {loc['spearman_dlogp_R4_vs_R0']} (LIB-R4 vs LIB-R0) and "
         f"{loc['spearman_dlogp_R4_vs_R4mean']} (vs PCs at mean); both pass 0.7. On macro-F1 effects the R4/R0 ρ is "
         f"{loc['spearman_df1_R4_vs_R0']}. Single-concept effects are small, so small rank changes are not meaningful.")

order = ["k0", "k1", "k2", "k4", "k6", "k8", "k4_shuffled_pcs"]
dropped = M["m5_dropped_points"]
p.append("## 5. Residual budget curve (training days, grouped 5-fold; diagnostic refits only)\n\n" + table(
    ["config", "grouped-CV macro-F1", "accuracy", "mean residual share"],
    [[k, bud[k]["cv_macro_f1"], bud[k]["accuracy"], pct(bud[k]["mean_residual_share"])] for k in order if k in bud]))
p.append(("Dropped points: " + ", ".join(dropped) + "." if dropped else "No budget point was dropped.") +
         f" Macro-F1 rises from {bud['k0']['cv_macro_f1']} (k=0) to {bud['k4']['cv_macro_f1']} (k=4) and "
         f"{bud['k8']['cv_macro_f1']} (k=8). The mean share rises with it and passes 10% at k=8. The shuffled k=4 control "
         f"({bud['k4_shuffled_pcs']['cv_macro_f1']}) sits at the k=0 level. No interval was computed between budget points other "
         "than k=4 against its shuffled control.")

p.append("""## What can be said

- The residual is a small channel on average and the named inputs drive most of each decision.
- It is not empty: it adds a little label information and decides about 5% of crops. Removing or shuffling it in the frozen
  model costs 2.0 to 4.2 points of macro-F1. When the head is refitted, the 4 PCs are worth only about 1 point (training
  CV: k=0 90.50, k=4 shuffled 90.44, k=4 91.44).
- It is not clean: several skeleton, contrast and asymmetry inputs can be partly predicted from it.
- All of this is on development and training days from the same Mediterranean source. It says nothing about other sites.

## Deviations

- The first execution (4 December) was stopped when the machine ran out of memory with three parallel jobs. On 5 December the
  remaining stages ran one at a time. `work/dev.json` and the k=0 budget point were reused after integrity checks.
- Metric 3: Addendum 1 (post hoc). The declared result is kept in `metrics.json`. Correction to the addendum text: in folds 4
  and 5 the internal validation loss reached minima of about 0.15 to 0.20 (not "about 1.1") before ending between 16 and 93.
  The addendum is left as written.
- `run.py` was extended on 5 December with stage `ci2`, per-tag budget runs and memory release between folds.

## Files

`AMENDMENT.md`, `run.py`, `devdata.py`, `make_report.py`, `metrics.json`, `run_log.txt`, `work/`.""")

(HERE / "REPORT.md").write_text("\n\n".join(p) + "\n", encoding="utf-8")
print("REPORT.md written")
