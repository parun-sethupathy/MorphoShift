"""Run 121 stage 5: arm A4 (outer_bags=16, interactions=10). Protocol: AMENDMENT.md section 4 (A4), section 5, Addendum E.

  run_a4.py njobs                   n_jobs check (Addendum E) -> work/checks_a4.json
  run_a4.py score <seed> [folds]    A4 fold caches work/cache/A4_<seed>_<k>.npz
  run_a4.py check42                 futility check after seed 42 (rules 1, 3, 4, 5, 6) -> work/futility_a4_42.json
  run_a4.py report                  oof_a4_<seed>.csv, metrics_a4.json, REPORT_A4.md

Run with: prelock/.venv/Scripts/python.exe -I -B run_a4.py <stage>. Stage 2 caches (A0_*, est_*) are reused read-only.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from morphoshift import arms, io, metrics, models  # noqa: E402

_spec = importlib.util.spec_from_file_location("run121_stage1", HERE / "run.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

WORK, CACHE = S.WORK, S.CACHE
LOGFILE = HERE / "run_log.txt"
CHECKS_A4 = WORK / "checks_a4.json"
SEEDS = S.SEEDS
HEADS = ("IMG090", "IMG092")
A4_PARAMS = {"outer_bags": 16, "interactions": 10}


def log(*a):
    io.log(*a, file=LOGFILE)


def chosen_njobs():
    """The checked value, or the reference n_jobs=4 when A4_NJOBS=4 is set (Addendum E always allows the reference value;
    used to run two fold processes at once within memory after the four-process attempt was killed on 2026-12-10)."""
    import os
    c = io.read_json(CHECKS_A4)
    if os.environ.get("A4_NJOBS") == "4":
        return 4
    return int(c["n_jobs_used"])


def params():
    return {**A4_PARAMS, "n_jobs": chosen_njobs()}


# ------------------------------------------------------------------ n_jobs check

def stage_njobs(alt=12):
    r105 = models.load_run105(HERE, WORK)
    D = S.inputs()
    fold = S.fold_sets(42)
    a, b = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
    E = S.get_estimates(D, 42, 0, a, b)
    Xf, views, lay = arms.fold_matrices("A0", D, a, b, E, r105)
    rng = np.random.default_rng(42)
    sub = np.sort(rng.choice(len(a), 3000, replace=False))
    Xs, ys = Xf[sub], D.y[a][sub]
    w = arms.r094().weights(ys)
    names = lay["names"]
    exclude = arms.allowed_exclude(names, lay["group"], r105.ALLOWED)
    Xt = views["clean"][1][:1000]
    res = {}
    for nj in (4, alt):
        t0 = time.time()
        m = arms.fit_head(D.ref_ebm, Xs, ys, names, exclude, w, ebm_params={**A4_PARAMS, "n_jobs": nj})
        res[nj] = {"proba": m.predict_proba(Xt), "seconds": time.time() - t0, "terms": len(m.term_features_)}
    same = bool(np.array_equal(res[4]["proba"], res[alt]["proba"]))
    maxdiff = float(np.abs(res[4]["proba"] - res[alt]["proba"]).max())
    out = {"fit_rows": 3000, "predict_rows": 1000, "source": "seed 42 fold 0 fitting rows (A0 matrix, random_state 42 subsample)",
           "params": A4_PARAMS, "n_jobs_compared": [4, alt], "identical_predictions": same, "max_abs_proba_diff": maxdiff,
           "identical_labels": bool((np.argmax(res[4]["proba"], 1) == np.argmax(res[alt]["proba"], 1)).all()),
           "seconds": {"4": res[4]["seconds"], str(alt): res[alt]["seconds"]}, "n_jobs_used": alt if same else 4}
    io.write_json(CHECKS_A4, out)
    log("n_jobs check A4", out)
    return out


# ------------------------------------------------------------------ scoring

def note(line, step=2):
    p = ROOT / ".claude" / "handoffs" / "20261209-1720-stage5-a4.md"
    text = p.read_text(encoding="utf-8")
    text = text.replace("\n## Result", f"\n{time.strftime('%H:%M')} step {step} - {line}\n## Result", 1)
    p.write_text(text, encoding="utf-8")


def stage_score(seed, folds=range(5)):
    r105 = models.load_run105(HERE, WORK)
    D = S.inputs()
    P = params()
    fold = S.fold_sets(seed)
    for k in folds:
        out = CACHE / f"A4_{seed}_{k}.npz"
        if out.exists():
            continue
        t0 = time.time()
        a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        arms.assert_fold_isolation(a, b, D.days, D.roi)
        E = S.get_estimates(D, seed, k, a, b)
        res = arms.run_arm_fold("A0", D, a, b, E, r105, log, ebm_params=P)
        meta = {"n_terms": res["n_terms"], "n_pairs": res["n_pairs"], "pairs": res["pairs"], "violations": res["violations"],
                "seconds": res["seconds"], "ebm_params": P}
        arms.save_fold(out, res, meta)
        f1c = metrics.macro_f1(D.y[b], res["clean"]["pred"], D.classes)
        f0 = metrics.macro_f1(D.y[b], arms.load_fold(CACHE / f"A0_{seed}_{k}.npz")["pred"], D.classes)
        log(f"A4 seed {seed} fold {k}: macro-F1 {f1c:.2f} (A0 {f0:.2f}), {res['n_pairs']} pair terms ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ rules

def have(arm, seed):
    return all((CACHE / f"{arm}_{seed}_{k}.npz").exists() for k in range(5))


def pooled(arm, seed, n):
    return arms.collect([arms.load_fold(CACHE / f"{arm}_{seed}_{k}.npz") for k in range(5)], n)


def rules_for(s42, c42, c44=None):
    drop_rise = s42["A4"]["noise03"]["drop"] - s42["A0"]["noise03"]["drop"]
    share = s42["A4"]["residual_share"]["mean"]
    r = {"1_seed42_gain_ge_0.30": bool(c42["diff_pp"] >= 0.30),
         "2_seed44_gain_gt_0": None if c44 is None else bool(c44["diff_pp"] > 0),
         "3_seed42_lower_bound_gt_-0.25": bool(c42["lo"] > -0.25),
         "4_fixes_gt_breaks_seed42": bool(c42["fixes"] > c42["breaks"]),
         "5_noise03_drop_rise_le_0.50": bool(drop_rise <= 0.50),
         "6_residual_share_le_10pct": bool(share <= 0.10)}
    return r, drop_rise, share


FUTILITY_KEYS = ("1_seed42_gain_ge_0.30", "3_seed42_lower_bound_gt_-0.25", "4_fixes_gt_breaks_seed42",
                 "5_noise03_drop_rise_le_0.50", "6_residual_share_le_10pct")


def stage_check42():
    D = S.inputs()
    n = len(D.y)
    c = {arm: pooled(arm, 42, n) for arm in ("A0", "A4")}
    s = {arm: S.arm_scores(D, c[arm], arm) for arm in c}
    cmp_ = S.paired(D, c["A0"], c["A4"])
    r, drop_rise, share = rules_for(s, cmp_)
    failed = [k for k in FUTILITY_KEYS if not r[k]]
    out = {"rules_seed42": r, "failed": failed, "run_seed44": not failed, "seed42_gain_pp": cmp_["diff_pp"],
           "ci": [cmp_["lo"], cmp_["hi"]], "fixes": cmp_["fixes"], "breaks": cmp_["breaks"], "noise03_drop_rise_pp": drop_rise,
           "residual_share": share, "a4_macro_f1": s["A4"]["macro_f1"], "a0_macro_f1": s["A0"]["macro_f1"]}
    io.write_json(WORK / "futility_a4_42.json", out)
    log("futility check A4 seed 42", out)
    print(json.dumps(out, indent=1))
    return out


def adoption_a4(S42, c42, c44):
    r, drop_rise, share = rules_for(S42, c42, c44)
    ran44 = c44 is not None
    failed = [k for k, v in r.items() if v is False]
    return {"rules": r, "passes": bool(ran44 and not failed), "failed": failed, "seed44_run": ran44,
            "decision": "adopted" if ran44 and not failed else "not adopted",
            "decision_reason": ("seed 44 not run (futility stop, Addendum E): fails " + ", ".join(failed) if not ran44 else
                                ("passes all six rules" if not failed else "fails " + ", ".join(failed))),
            "seed42_gain_pp": c42["diff_pp"], "seed42_ci": [c42["lo"], c42["hi"]], "fixes_seed42": c42["fixes"], "breaks_seed42": c42["breaks"],
            "seed44_gain_pp": None if not ran44 else c44["diff_pp"], "seed44_ci": None if not ran44 else [c44["lo"], c44["hi"]],
            "fixes_seed44": None if not ran44 else c44["fixes"], "breaks_seed44": None if not ran44 else c44["breaks"],
            "noise03_drop_rise_pp": drop_rise, "residual_share_seed42": share}


def fold_info(seed):
    out = []
    for k in range(5):
        m = arms.load_fold(CACHE / f"A4_{seed}_{k}.npz")["meta"]
        m0 = arms.load_fold(CACHE / f"A0_{seed}_{k}.npz")["meta"]
        out.append({"fold": k, "n_terms": m["n_terms"], "n_pairs": m["n_pairs"], "pairs": m["pairs"], "violations": m["violations"],
                    "seconds": m["seconds"], "a0_seconds": m0.get("seconds"), "a0_n_terms": m0.get("n_terms")})
    return out


def stage_report():
    D = S.inputs()
    classes, n = D.classes, len(D.y)
    seeds = [s for s in SEEDS if have("A4", s)]
    assert 42 in seeds
    out = {"seeds_run": seeds, "ebm_params": {**A4_PARAMS, "n_jobs_by_fold": {f"{s}_{k}": int(arms.load_fold(CACHE / f"A4_{s}_{k}.npz")["meta"]["ebm_params"]["n_jobs"]) for s in seeds for k in range(5)}}, "folds": {}, "seeds": {}, "comparisons": {}, "image_gap": {},
           "bootstrap": {"n_boot": 2000, "seed": 42}, "n_jobs_check": io.read_json(CHECKS_A4)}
    P = {}
    for seed in seeds:
        P[seed] = {arm: pooled(arm, seed, n) for arm in ("A0", "A4") + HEADS}
        out["seeds"][str(seed)] = {arm: S.arm_scores(D, P[seed][arm], arm) for arm in P[seed]}
        out["folds"][str(seed)] = fold_info(seed)
        out["comparisons"][str(seed)] = S.paired(D, P[seed]["A0"], P[seed]["A4"])
        out["image_gap"][str(seed)] = {h: {"A0": S.paired(D, P[seed]["A0"], P[seed][h]), "A4": S.paired(D, P[seed]["A4"], P[seed][h])} for h in HEADS}
        df = {"ROI": D.roi, "day_group": D.days, "fold": P[seed]["A0"]["fold"], "class": D.y}
        for arm in ("A0", "A4"):
            assert (P[seed][arm]["fold"] == P[seed]["A0"]["fold"]).all()
            df[arm], df[arm + "_noise03"] = P[seed][arm]["pred"], P[seed][arm]["pred_n"]
        pd.DataFrame(df).to_csv(WORK / f"oof_a4_{seed}.csv", index=False)
    out["rules"] = adoption_a4(out["seeds"]["42"], out["comparisons"]["42"], out["comparisons"].get("44"))
    out["oof_check"] = verify_oof(D, seeds)
    out["a4_equals_a0_rows"] = {str(s): int((P[s]["A0"]["pred"] == P[s]["A4"]["pred"]).sum()) for s in seeds}
    io.write_json(HERE / "metrics_a4.json", out)
    write_report(out, classes)
    log("report_a4 written; decision", out["rules"]["decision"])


def verify_oof(D, seeds):
    fj = io.read_json(HERE / "folds.json")
    res = {}
    for seed in seeds:
        df = pd.read_csv(WORK / f"oof_a4_{seed}.csv", dtype=str, keep_default_na=False)
        fo = np.array([fj["seeds"][str(seed)]["fold_of"][r] for r in df.ROI])
        res[str(seed)] = {"rows": int(len(df)), "reserved_rois": int(df.ROI.isin(D.reserved).sum()),
                          "folds_equal_folds_json": bool((df.fold.astype(int).to_numpy() == fo).all())}
    log("oof verification A4", res)
    return res


def write_report(m, classes):
    f = lambda v, d=2: f"{v:.{d}f}"  # noqa: E731
    r = m["rules"]
    s42 = m["seeds"]["42"]
    s44 = m["seeds"].get("44")
    ran44 = r["seed44_run"]
    L = ["# Run 121 stage 5: arm A4 (stronger EBM fitting)", ""]
    L.append(("**A4 is adopted.** " if r["passes"] else "**A4 is not adopted.** ") + r["decision_reason"][0].upper() + r["decision_reason"][1:] + ".")
    c42 = m["comparisons"]["42"]
    L += ["", f"A4 (`outer_bags=16`, `interactions=10`, allowed pairs only) against A0, seed 42: gain {c42['diff_pp']:+.4f} points (rule 1 needs at least +0.30; shown to 4 decimals because the gain sits at the threshold) (95% interval {f(c42['lo'])} to {f(c42['hi'])}), "
          f"fixes {c42['fixes']:,} against breaks {c42['breaks']:,}. "
          + (f"Seed 44: gain {m['comparisons']['44']['diff_pp']:+.2f} (interval {f(m['comparisons']['44']['lo'])} to {f(m['comparisons']['44']['hi'])})."
             if ran44 else "Seed 44: not run (futility stop, Addendum E)."), "",
          "Scores are macro-F1 over 15 classes on pooled out-of-fold predictions of the 55-day pool (36,983 crops). Seed 42 is the StratifiedGroupKFold "
          "assignment (primary); seed 44 is the random day split (Addendum A). The reference is A0 (stage 2, reused unchanged).", "",
          "## Rule outcomes (section 5)", "", "| Rule | Outcome |", "|---|---|"]
    for k, v in r["rules"].items():
        L.append(f"| {k} | " + ("not run (seed 44 not run)" if v is None else "pass" if v else "**fail**") + " |")
    L += ["", f"Decision: **{r['decision']}**. {r['decision_reason'][0].upper() + r['decision_reason'][1:]}.", "",
          f"The noise03 drop rises by {r['noise03_drop_rise_pp']:+.2f} points (limit +0.50). The mean residual decision share is {f(100 * r['residual_share_seed42'], 2)}% (limit 10%).", ""]
    nj = m["n_jobs_check"]
    L += ["## Settings", "", f"A4 changes `outer_bags` 1 to {m['ebm_params']['outer_bags']} and `interactions` 3 to {m['ebm_params']['interactions']}; all else as A0 "
          f"(allowed group pairs only, monotonisation after fitting). `n_jobs` per fold: {', '.join(f'{k} {v}' for k, v in m['ebm_params']['n_jobs_by_fold'].items())} (fold 0 ran at the checked value 12; folds 1-4 were rerun at the reference value 4 after a four-process attempt was killed for memory). The Addendum E check ({nj['fit_rows']:,} rows, "
          f"{nj['predict_rows']:,} predictions, `n_jobs` {nj['n_jobs_compared'][0]} against {nj['n_jobs_compared'][1]}): identical predictions = {nj['identical_predictions']} "
          f"(max absolute probability difference {nj['max_abs_proba_diff']:.2e}).", ""]
    L += ["## Arms", "", "| Arm | Seed | Macro-F1 | Accuracy | ECE | noise03 drop | Residual share |", "|---|---|---|---|---|---|---|"]
    for seed in m["seeds_run"]:
        s = m["seeds"][str(seed)]
        for arm in ("A0", "A4", *HEADS):
            a = s[arm]
            share = f(100 * a["residual_share"]["mean"], 1) + "%" if "residual_share" in a else "n/a"
            L.append(f"| {arm} | {seed} | {f(a['macro_f1'])} | {f(a['accuracy'])} | {f(a['ece'], 3)} | {f(a['noise03']['drop'])} | {share} |")
    n_cov = s42["A0"]["noise03"]["n_covered"]
    L += ["", f"The noise03 drop is clean minus noise03 macro-F1 on the {n_cov:,} training crops that have a noise03 view (image heads: the 1,000-crop development panel; not comparable).", "",
          "## Per-class F1 (A0 and A4)", "", "| Class | A0 seed 42 | A4 seed 42 | Change |" + (" A0 seed 44 | A4 seed 44 | Change |" if ran44 else ""),
          "|---|---|---|---|" + ("---|---|---|" if ran44 else "")]
    for c in classes:
        a0, a4 = s42["A0"]["per_class_f1"][c], s42["A4"]["per_class_f1"][c]
        row = f"| {c} | {f(a0)} | {f(a4)} | {a4 - a0:+.2f} |"
        if ran44:
            b0, b4 = s44["A0"]["per_class_f1"][c], s44["A4"]["per_class_f1"][c]
            row += f" {f(b0)} | {f(b4)} | {b4 - b0:+.2f} |"
        L.append(row)
    L += ["", "Per-class F1 is for interpretation only; adoption follows the rule.", "",
          "## Fixes, breaks and residual share", "", "| Seed | Fixes | Breaks | Net | Residual share A0 | Residual share A4 |", "|---|---|---|---|---|---|"]
    for seed in m["seeds_run"]:
        c, s = m["comparisons"][str(seed)], m["seeds"][str(seed)]
        L.append(f"| {seed} | {c['fixes']:,} | {c['breaks']:,} | {c['fixes'] - c['breaks']:+,} | {f(100 * s['A0']['residual_share']['mean'], 2)}% | {f(100 * s['A4']['residual_share']['mean'], 2)}% |")
    L += ["", "## noise03 drop", "", "| Seed | A0 drop | A4 drop | Rise |", "|---|---|---|---|"]
    for seed in m["seeds_run"]:
        s = m["seeds"][str(seed)]
        L.append(f"| {seed} | {f(s['A0']['noise03']['drop'])} | {f(s['A4']['noise03']['drop'])} | {s['A4']['noise03']['drop'] - s['A0']['noise03']['drop']:+.2f} |")
    for seed in m["seeds_run"]:
        L += ["", f"## Terms and fit times by outer fold, seed {seed}", "", "| Fold | Terms A4 | Pair terms A4 | Group pairs A4 | Terms A0 | A4 seconds | A0 seconds | Non-monotone |", "|---|---|---|---|---|---|---|---|"]
        for t in m["folds"][str(seed)]:
            L.append(f"| {t['fold']} | {t['n_terms']} | {t['n_pairs']} | {', '.join(t['pairs']) or 'none'} | {t['a0_n_terms']} | {t['seconds']:.0f} | "
                     f"{'n/a' if t['a0_seconds'] is None else format(t['a0_seconds'], '.0f')} | {t['violations']} |")
    L += ["", "## Gap to the image heads (image head minus our model; positive favours the image head)", "",
          "| Head | Seed | Gap to A0 (95% interval) | Gap to A4 (95% interval) |", "|---|---|---|---|"]
    for seed in m["seeds_run"]:
        for h in HEADS:
            g = m["image_gap"][str(seed)][h]
            L.append(f"| {h} | {seed} | {g['A0']['diff_pp']:+.2f} ({f(g['A0']['lo'])} to {f(g['A0']['hi'])}) | {g['A4']['diff_pp']:+.2f} ({f(g['A4']['lo'])} to {f(g['A4']['hi'])}) |")
    L += ["", "Image-head predictions are the stage-2 values; the heads were not refitted (Addendum E).", "", "## Limits", "",
          "- Inputs, residual, weights, monotonisation and the allowed-pair restriction are A0's; only `outer_bags` and `interactions` differ.",
          "- With `interactions=10`, the EBM may select fewer pair terms than 10 when few allowed pairs carry signal; the count is reported per fold.",
          "- noise03 views exist only for training crops (74% of the pool); see stage 2 for the asymmetry inherited from run 105.",
          "- Seed 44 is a different fold assignment, not a different fitting seed. No multiplicity correction. No reserved crop was read."]
    if not ran44:
        L.append("- Seed 44 was not run: the futility stop of Addendum E applied after seed 42, so rule 2 was not evaluated.")
    (HERE / "REPORT_A4.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    st = sys.argv[1]
    if st == "njobs":
        stage_njobs()
    elif st == "score":
        stage_score(int(sys.argv[2]), tuple(int(v) for v in sys.argv[3].split(",")) if len(sys.argv) > 3 else range(5))
    elif st == "check42":
        stage_check42()
    elif st == "report":
        stage_report()
    else:
        raise SystemExit("unknown stage " + st)
