"""Run 105 report: metrics.json, REPORT.md and the F1-against-terms plot from work/. Called by `run.py report`."""

import hashlib

import numpy as np

ACC = ["base", "g1", "top10", "top15", "top20", "top30", "l1_10", "l1_15", "l1_20", "l1_30", "s1", "s2", "s3", "g4"]
LABEL = {"base": "baseline LIB-R4", "g1": "G1 monotone (post-processed)", "s1": "G3 s1", "s2": "G3 s2", "s3": "G3 s3",
         "g4": "G4 allowed pairs", "g8": "G8 swap", "nam": "G5 NA2M reference", "nam_g1": "G5 NA2M + G1",
         "nam_top20": "G5 NA2M top-20 terms", "combo_full": "combination before pruning", "combo": "combination",
         **{f"top{k}": f"G2 ranked top {k}" for k in (10, 15, 20, 30)},
         **{f"l1_{k}": f"G2 L1 {k}" for k in (10, 15, 20, 30)}}


def main(R):
    here, work, jread = R.HERE, R.WORK, R.jread
    tags = [t for t in ACC + ["nam", "nam_g1", "nam_top20", "g8", "combo_full", "combo"] if (work / f"cfg_{t}.json").exists()]
    cfg = {t: jread(work / f"cfg_{t}.json") for t in tags}
    comb, gate = jread(work / "combine.json"), jread(work / "gate.json")
    g6, g7, g9 = (jread(work / f"{n}.json") for n in ("g6", "g7", "g9"))
    corr, sal, nref = (jread(work / f"{n}.json") for n in ("g8_corr", "g8_saliency", "nam_reference"))
    names = jread(work / "g9_names.json")
    v = comb["verdicts"]
    skipped = {t: "not run" for t in ACC + ["nam", "nam_g1", "nam_top20"] if t not in cfg}
    if "g8" not in cfg:
        skipped["g8"] = "no estimated input reached |r| >= 0.9 with any candidate measurement"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = cfg["base"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for pre, lab, mk in (("top", "ranked", "o"), ("l1_", "L1 garrote", "s")):
        ks = [10, 15, 20, 30]
        ax.plot(ks, [cfg[f"{pre}{k}"]["cv_macro_f1"] for k in ks], marker=mk, label=lab)
    ax.plot([b["n_terms"]], [b["cv_macro_f1"]], "k*", ms=11, label="full model (53 terms)")
    ax.axhline(b["cv_macro_f1"] - .5, ls="--", c="grey", lw=1, label="full - 0.5")
    ax.set_xlabel("terms in the model")
    ax.set_ylabel("CV macro-F1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(here / "f1_vs_terms.png", dpi=150)
    plt.close(fig)

    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    slim = {t: {k: val for k, val in o.items() if k not in ("terms_by_fold",)} for t, o in cfg.items()}
    metrics = {"run": "105_glass_box_ablation", "status": "exploratory, training days only", "amendment": "AMENDMENT.md",
               "folds": "GroupKFold(5) over the 42 training days, 27,385 crops", "current_model": "LIB-R4 (run 096 frozen)",
               "baseline_gate": gate, "configs": slim, "skipped": skipped, "verdicts": v, "kept": comb["kept"],
               "combination": {k: comb.get(k) for k in ("combination", "spec", "rule", "adopted", "reason")},
               "adopted": comb["adopted"], "g5_reference": nref, "g6_scorecard": g6, "g7_nearest_example": g7,
               "g8_correlations": corr, "g8_saliency": sal,
               "g9_residual_pcs": {"names": names, "evidence": g9},
               "hashes": {p: sha(here / p) for p in ("AMENDMENT.md", "run.py", "equiv.py", "report.py", "chain.sh")},
               "development_scored": False, "reserved_accessed": False}
    R.ev.write_json(here / "metrics.json", metrics)

    def iv(g):
        return f"{g['diff_pp']:+.2f} [{g['lo_pp']:+.2f}, {g['hi_pp']:+.2f}]" if g else "—"

    lines = ["# Run 105: glass-box ablation G1-G9 (phase B2, training days only)", "",
             "Exploratory. Items, settings and keep rules were declared in `AMENDMENT.md` before any number. 27,385 crops, "
             "42 days, `GroupKFold(5)`. Intervals: day-clustered bootstrap, 2,000 draws, seed 42. The claim concerns a "
             "glass-box decision: the Swin-T estimator and the residual stay opaque.", "",
             f"**Outcome: {'the combination is ADOPTED' if comb['adopted'] else 'the combination is NOT adopted; LIB-R4 stays the model'}.**",
             "", f"Baseline gate: {gate['cv_macro_f1']} (expected {gate['expected']}), prediction agreement with run 103 "
             f"`base` {gate['agreement_run103_base']}.", "", "## Summary, including the negative results", "",
             "- The combination (G1, G3 s3, G4, G8) kept accuracy and is smoother with no non-monotonic declared curves, "
             "but its noise03 drop grew from 1.62 to 2.48, so it fails the declared rule. No subset was retried.",
             "- G2: no pruned model came within 0.5 macro-F1; even 30 terms lost about 1.1. A decision still needs a "
             "median of 30 of the 53 terms to reach 90%, and no kept item shortened that by more than one term.",
             "- G3: s3 smoothed the curves strongly, but its own noise03 drop is 2.19 against 1.62; s1 and s2 did not "
             "smooth enough on both scores.",
             "- G1 cost 0.12 macro-F1 (interval just excluding a gain) to make all 50 declared curves monotone.",
             "- G5: no NAM form reached the +1.0 head rule; the monotone and 20-term forms fell below the plain NA2M.",
             "- G6: every five-class points scorecard was well below the full model (13 to 54 F1 points).",
             "- G8: only FeretDiameter reached abs r 0.9 (with `qc_log_major_px`); the other 15 inputs stay estimated. "
             "The saliency check is mixed: Grad-CAM mass sits inside the mask above chance, gradient x input below it.",
             "- G9: no residual component correlates with any measurement above abs r 0.17; the names rest on montages "
             "and one component is left effectively unnamed.", "", "## Accuracy configurations", "",
             "| Config | CV macro-F1 | Acc. | Δ vs base [95%] | noise03 F1 | Drop | Residual share | Terms | Terms for 90% (margin) | Roughness bins / grid | Declared curves non-monotonic |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tags:
        o = cfg[t]
        rough = (f"{o['roughness_native']:.3g} / {o['roughness_grid']:.3g}" if "roughness_native" in o else "—")
        mono = (f"{o['declared_curves_non_monotonic']}/{o['declared_curves_present']}"
                if "declared_curves_present" in o else ("0 on the declared pairs by construction" if t == "nam_g1" else "—"))
        lines.append(f"| {LABEL[t]} | {o['cv_macro_f1']} | {o['accuracy']} | {iv(o.get('gain_vs_base'))} | "
                     f"{o['noise03_macro_f1']} | {o['noise03_drop']} | {100 * o['mean_residual_share']:.1f}% | {o['n_terms']:g} | "
                     f"{o['median_terms_90pct']:g} ({o['median_terms_90pct_margin']:g}) | {rough} | {mono} |")
    lines += ["", "![F1 against terms](f1_vs_terms.png)", "",
              "NAM roughness and monotonicity are not scored on the EBM bin scales, so they are left blank.", "",
              "## Keep rules", "", "| Item | Rule | Result | Kept |", "|---|---|---|---|"]
    g3 = "; ".join(f"{t}: {r['gain']:+.2f}, roughness cut {100 * r['roughness_native_cut']:.0f}% / "
                   f"{100 * r['roughness_grid_cut']:.0f}%" for t, r in v["G3"]["settings"].items())
    g8gain = f", {v['G8']['gain']:+.2f}" if "gain" in v["G8"] else ""
    g5gains = ", ".join(f"{t} {g:+.2f}" for t, g in v["G5"]["gains"].items())
    lines += [f"| G1 monotone | loss <= 0.3 and fewer non-monotonic curves | {v['G1']['gain']:+.2f}; non-monotonic "
              f"{v['G1']['non_monotonic'][0]} -> {v['G1']['non_monotonic'][1]} of 50 | {v['G1']['kept']} |",
              f"| G2 pruning | smallest model within 0.5 has >= 30% fewer terms | within 0.5: "
              f"{', '.join(v['G2']['within_0.5']) or 'none'}; picked {v['G2']['config']} | {v['G2']['kept']} |",
              f"| G3 smoothing | loss <= 0.3 and both roughness scores >= 30% lower | {g3} | {v['G3']['kept']} |",
              f"| G4 allowed pairs | within 0.3 of automatic pairs | {v['G4']['gain']:+.2f} | {v['G4']['kept']} |",
              f"| G8 swap | >= 1 input replaced, loss <= 0.3 | {v['G8']['replaced']} replaced{g8gain} | {v['G8']['kept']} |",
              f"| G5 NAM | head switch only at >= +1.0 | {g5gains} | False |"]
    lines += ["", f"Run 104 NA2M reproduced here: {nref['here_macro_f1']} (run 104 {nref['run104_macro_f1']}, prediction "
              f"agreement {nref['agreement_with_run104_nam']:.4f}).", ""]
    if "g4" in cfg:
        lines += ["Pairs chosen per fold (automatic vs allowed):", ""]
        for k, (a, c) in enumerate(zip(cfg["base"]["terms_by_fold"], cfg["g4"]["terms_by_fold"])):
            auto = "; ".join(t for t in a if " & " in t)
            allowed = "; ".join(t for t in c if " & " in t)
            lines.append(f"- fold {k}: {auto}  **vs**  {allowed}")
        lines.append("")
    lines += ["## Combination and decision", ""]
    if comb.get("combination"):
        o, rule = cfg[comb["combination"]], comb["rule"]
        lines += [f"Kept items: {', '.join(comb['kept'])}. Combined model (`{comb['combination']}`): CV macro-F1 "
                  f"{o['cv_macro_f1']} ({iv(o.get('gain_vs_base'))}), noise03 drop {o['noise03_drop']} (baseline "
                  f"{b['noise03_drop']}), {o['n_terms']:g} terms (baseline {b['n_terms']:g}), median terms for 90% "
                  f"{o['median_terms_90pct']:g} (baseline {b['median_terms_90pct']:g}), residual share "
                  f"{100 * o['mean_residual_share']:.1f}% (baseline {100 * b['mean_residual_share']:.1f}%).", "",
                  f"- Within 0.5 of the baseline: **{rule['within_0.5']}**",
                  f"- noise03 drop no worse: **{rule['noise_drop_not_worse']}**",
                  f"- More readable: **{rule['more_readable']}** ({rule['readability']})", "",
                  f"**Combination adopted: {comb['adopted']}.**", ""]
    else:
        lines += [f"No combination was built: {comb['reason']}. **Combination adopted: False.**", ""]
    lines += ["## G6. Points scorecard (figure only, `work/g6_scorecard.png`)", "",
              "| Class (one-vs-rest) | Scorecard CV F1 | Full model CV F1 | Gap | Conditions |", "|---|---|---|---|---|"]
    for c, o in g6.items():
        lines.append(f"| {c} | {o['scorecard_f1_cv']} | {o['full_model_f1_cv']} | {o['gap_pp']:+.2f} | {len(o['conditions'])} |")
    lines += ["", "## G7. Nearest real training crop (display only, `work/g7_examples.png`)", "",
              "| Measure | Overall | Mean over classes |", "|---|---|---|"]
    for k in ("top1_same_label", "top5_any_same_label", "top5_same_label_share"):
        lines.append(f"| {k} | {g7[k]['overall_pct']}% | {g7[k]['class_mean_pct']}% |")
    worst = ", ".join(f"{c} {p}%" for c, p in sorted(g7["top1_same_label"]["per_class_pct"].items(), key=lambda x: x[1])[:3])
    lines += ["", f"Lowest top-1 classes: {worst}.", "",
              "## G8. Estimated inputs against direct measurements", "",
              f"{corr['n_candidates']} candidate measurements.", "",
              "| Estimated input | Best measurement | r with estimate | r with recorded | estimate vs recorded r | >= 0.9 |",
              "|---|---|---|---|---|---|"]
    for n, o in corr["inputs"].items():
        t = o["top5"][0]
        lines.append(f"| {n} | {o['best']} | {o['best_r']} | {t['r_recorded']} | {o['estimate_vs_recorded_r']} | {o['qualifies']} |")
    if v["G8"]["swaps"]:
        swapped = "; ".join(f"{n} -> {s['measurement']}" + (" (already an input, estimate dropped)"
                            if s["estimated_input_removed_only"] else "") for n, s in v["G8"]["swaps"].items())
        lines += ["", f"Swapped: {swapped}."]
    c, x = sal["cam"], sal["gxi"]
    lines += ["", f"Saliency sanity check ({sal['n_valid']} of 500 crops; not an interpretability claim). The mask covers "
              f"{100 * sal['mask_area_share_mean']:.1f}% of the input on average. Grad-CAM mass inside it: mean "
              f"{100 * c['inside_mean']:.1f}% (median ratio to area {c['ratio_to_area_median']}, above chance on "
              f"{100 * c['share_of_crops_above_chance']:.0f}% of crops). With the mask dilated by 16 px "
              f"({100 * sal['mask_area_share_dilated_mean']:.1f}% of the input): {100 * sal['cam_dil']['inside_mean']:.1f}%. "
              f"Gradient x input: {100 * x['inside_mean']:.1f}% inside (ratio {x['ratio_to_area_median']}), "
              f"{100 * sal['gxi_dil']['inside_mean']:.1f}% dilated.", "",
              "## G9. Residual components (names are analyst-proposed)", "",
              "| PC | Analyst-proposed name | Strongest correlations (Pearson) | Confidence note |", "|---|---|---|---|"]
    for p in range(4):
        key = f"residual_{p}"
        top = ", ".join(f"{r['measurement']} {r['pearson']:+.2f}" for r in g9[key]["top_correlations"][:4])
        lines.append(f"| {key} | {names[key]['name']} | {top} | {names[key]['note']} |")
    lines += ["", f"Residual variance explained by PCs 0-3: {g9['explained_residual_variance_ratio']}. Montages: "
              "`work/g9_pc<k>_high.png` and `_low.png`.", "", "## Limits", "",
              "- Training-day CV only. Keep rules were applied on the folds that report the results, so any kept item carries "
              "selection optimism. Nothing is confirmed on held-out data; no development crop was scored.",
              "- noise03 perturbs the measurement library (and swapped-in measurements) only; Swin features, estimates and "
              "the direct inputs stay clean. For G8 this charges the swap with noise the estimates are spared.",
              "- A swapped measurement replaces recorded-value correction for that input: it cannot be intervened on with the "
              "instrument value.",
              "- The terms-for-90% measure uses the predicted class's contributions; the margin version is in brackets.", ""]
    if skipped:
        lines += ["Skipped: " + "; ".join(f"{k}: {s}" for k, s in skipped.items()), ""]
    (here / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    R.log("report written; adopted", comb["adopted"], "median F1 over configs",
          float(np.median([o["cv_macro_f1"] for o in cfg.values()])))
