"""Run 121 stage 4: arm A3 (texture and ring-wedge families). Protocol: AMENDMENT.md section 4 (A3), section 5, Addendum D.

  run_a3.py score <seed> [folds]   per outer fold: inner base/+texture/+ringwedge(/+both), selection, outer fit, caches
  run_a3.py check42                futility check after seed 42 (rules 1, 3, 4, 5, 6) -> work/futility_42.json
  run_a3.py report                 oof_a3_<seed>.csv, metrics_a3.json, REPORT_A3.md

Run with: prelock/.venv/Scripts/python.exe -I -B run_a3.py <stage>. Stage 2 caches (A0_*, est_*) are reused read-only.
"""

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from morphoshift import arms, families, io, measure, metrics, models  # noqa: E402

_spec = importlib.util.spec_from_file_location("run121_stage1", HERE / "run.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

WORK, CACHE = S.WORK, S.CACHE
LOGFILE = HERE / "run_log.txt"
PROGRESS = ROOT / ".claude" / "handoffs" / "20261209-2120-stage4-a3.md"
SEEDS = S.SEEDS
HEADS = ("IMG090", "IMG092")
_F = None


def log(*a):
    io.log(*a, file=LOGFILE)


def fam():
    global _F
    if _F is None:
        D = S.inputs()
        _F = families.load_families(WORK, D.roi, D.has_noise)
    return _F


def inner_path(seed, k, variant):
    return CACHE / f"a3in_{seed}_{k}_{variant}.npz"


def stage_score(seed, folds=range(5)):
    CACHE.mkdir(exist_ok=True)
    r105 = models.load_run105(HERE, WORK)
    D = S.inputs()
    F, Fn = fam()
    fold = S.fold_sets(seed)
    for k in folds:
        out = CACHE / f"A3_{seed}_{k}.npz"
        if out.exists():
            continue
        t0 = time.time()
        a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        arms.assert_fold_isolation(a, b, D.days, D.roi)
        E = S.get_estimates(D, seed, k, a, b)
        scores = {}

        def score(variant):
            p = inner_path(seed, k, variant)
            if not p.exists():
                s, pred = families.inner_score(D, a, E, r105, F, Fn, families.VARIANTS[variant])
                families.save_inner(p, s, pred, {"variant": variant, "families": families.VARIANTS[variant]})
                log(f"inner seed {seed} fold {k} {variant}: pooled inner macro-F1 {s:.3f} ({time.time() - t0:.0f}s since fold start)")
            scores[variant] = families.load_inner(p)[0]
        for v in ("base", "tex", "rw"):
            score(v)
        if families.admits_any(scores):
            score("both")
        sel, info = families.select_families(scores)
        meta = {"selected": sel, "inner_scores": scores, "selection": info, "inner_seed": families.INNER_SEED, "gain_threshold": families.GAIN}
        log(f"SELECTION seed {seed} fold {k}: inner {', '.join(f'{v} {s:.2f}' for v, s in scores.items())} -> {sel or 'no family (A0 predictions)'}")
        note(f"seed {seed} fold {k}: inner " + ", ".join(f"{v} {s:.2f}" for v, s in scores.items()) + f" -> selected {sel or 'none'}")
        if not sel:
            d = np.load(CACHE / f"A0_{seed}_{k}.npz", allow_pickle=False)
            d = {n: d[n] for n in d.files}
            meta.update({"fallback": "no family selected: A0 predictions copied", "n_terms": None})
            d["meta"] = np.array(__import__("json").dumps(meta))
            tmp = out.with_name(out.stem + ".partial.npz")
            np.savez_compressed(tmp, **d)
            tmp.replace(out)
        else:
            Xf, views, lay = families.build(D, a, b, E, r105, F, Fn, sel)
            res = families.fit_predict(D, Xf, D.y[a], lay, views, r105)
            meta.update({"n_terms": res["n_terms"], "violations": res["violations"]})
            arms.save_fold(out, res, meta)
        c = arms.load_fold(out)
        f1c = metrics.macro_f1(D.y[b], c["pred"], D.classes)
        f0 = metrics.macro_f1(D.y[b], arms.load_fold(CACHE / f"A0_{seed}_{k}.npz")["pred"], D.classes)
        log(f"A3 seed {seed} fold {k}: macro-F1 {f1c:.2f} (A0 {f0:.2f}) ({time.time() - t0:.0f}s)")


def note(line):
    """One line to the brief's Progress section (before '## Result')."""
    text = PROGRESS.read_text(encoding="utf-8")
    stamp = time.strftime("%H:%M")
    text = text.replace("\n## Result", f"\n{stamp} step 2 - {line}\n## Result", 1)
    PROGRESS.write_text(text, encoding="utf-8")


# ------------------------------------------------------------------ scoring and rules

def have(arm, seed):
    return all((CACHE / f"{arm}_{seed}_{k}.npz").exists() for k in range(5))


def pooled(arm, seed, n):
    return arms.collect([arms.load_fold(CACHE / f"{arm}_{seed}_{k}.npz") for k in range(5)], n)


def rules_for(D, s42, c42, s44=None, c44=None):
    drop_rise = s42["A3"]["noise03"]["drop"] - s42["A0"]["noise03"]["drop"]
    share = s42["A3"]["residual_share"]["mean"]
    r = {"1_seed42_gain_ge_0.30": bool(c42["diff_pp"] >= 0.30),
         "2_seed44_gain_gt_0": None if c44 is None else bool(c44["diff_pp"] > 0),
         "3_seed42_lower_bound_gt_-0.25": bool(c42["lo"] > -0.25),
         "4_fixes_gt_breaks_seed42": bool(c42["fixes"] > c42["breaks"]),
         "5_noise03_drop_rise_le_0.50": bool(drop_rise <= 0.50),
         "6_residual_share_le_10pct": bool(share <= 0.10)}
    return r, drop_rise, share


def stage_check42():
    D = S.inputs()
    n = len(D.y)
    c = {arm: pooled(arm, 42, n) for arm in ("A0", "A3")}
    s = {arm: S.arm_scores(D, c[arm], arm) for arm in c}
    cmp_ = S.paired(D, c["A0"], c["A3"])
    r, drop_rise, share = rules_for(D, s, cmp_)
    futility = [k for k in ("1_seed42_gain_ge_0.30", "3_seed42_lower_bound_gt_-0.25", "4_fixes_gt_breaks_seed42",
                            "5_noise03_drop_rise_le_0.50", "6_residual_share_le_10pct") if not r[k]]
    out = {"rules_seed42": r, "failed": futility, "run_seed44": not futility, "seed42_gain_pp": cmp_["diff_pp"],
           "ci": [cmp_["lo"], cmp_["hi"]], "fixes": cmp_["fixes"], "breaks": cmp_["breaks"], "noise03_drop_rise_pp": drop_rise,
           "residual_share": share}
    io.write_json(WORK / "futility_42.json", out)
    log("futility check seed 42", out)
    return out


def adoption_a3(D, S42, S44, c42, c44, sel):
    r, drop_rise, share = rules_for(D, S42, c42, S44, c44)
    ran44 = c44 is not None
    failed = [k for k, v in r.items() if v is False]
    return {"rules": r, "passes": bool(ran44 and not failed), "failed": failed, "seed44_run": ran44,
            "decision": "adopted" if ran44 and not failed else "not adopted",
            "decision_reason": ("seed 44 not run (futility stop, Addendum D): fails " + ", ".join(failed) if not ran44 else
                                ("passes all six rules" if not failed else "fails " + ", ".join(failed))),
            "seed42_gain_pp": c42["diff_pp"], "seed42_ci": [c42["lo"], c42["hi"]], "fixes_seed42": c42["fixes"], "breaks_seed42": c42["breaks"],
            "seed44_gain_pp": None if not ran44 else c44["diff_pp"], "seed44_ci": None if not ran44 else [c44["lo"], c44["hi"]],
            "fixes_seed44": None if not ran44 else c44["fixes"], "breaks_seed44": None if not ran44 else c44["breaks"],
            "noise03_drop_rise_pp": drop_rise, "residual_share_seed42": share}


def selection_table(seed):
    out = []
    for k in range(5):
        m = arms.load_fold(CACHE / f"A3_{seed}_{k}.npz")["meta"]
        out.append({"fold": k, "selected": m["selected"], "inner_scores": m["inner_scores"], "selection": m["selection"],
                    "fallback": m.get("fallback"), "n_terms": m.get("n_terms"), "violations": m.get("violations")})
    return out


def stage_report():
    D = S.inputs()
    classes, n = D.classes, len(D.y)
    seeds = [s for s in SEEDS if have("A3", s)]
    assert 42 in seeds
    out = {"seeds_run": seeds, "selection": {}, "seeds": {}, "comparisons": {}, "image_gap": {}, "bootstrap": {"n_boot": 2000, "seed": 42}}
    P = {}
    for seed in seeds:
        P[seed] = {arm: pooled(arm, seed, n) for arm in ("A0", "A3") + HEADS}
        out["seeds"][str(seed)] = {arm: S.arm_scores(D, P[seed][arm], arm) for arm in P[seed]}
        out["selection"][str(seed)] = selection_table(seed)
        out["comparisons"][str(seed)] = S.paired(D, P[seed]["A0"], P[seed]["A3"])
        out["image_gap"][str(seed)] = {h: {"A0": S.paired(D, P[seed]["A0"], P[seed][h]), "A3": S.paired(D, P[seed]["A3"], P[seed][h])} for h in HEADS}
        df = {"ROI": D.roi, "day_group": D.days, "fold": P[seed]["A0"]["fold"], "class": D.y}
        for arm in ("A0", "A3"):
            assert (P[seed][arm]["fold"] == P[seed]["A0"]["fold"]).all()
            df[arm], df[arm + "_noise03"] = P[seed][arm]["pred"], P[seed][arm]["pred_n"]
        pd.DataFrame(df).to_csv(WORK / f"oof_a3_{seed}.csv", index=False)
    s42, s44 = out["seeds"]["42"], out["seeds"].get("44")
    out["rules"] = adoption_a3(D, s42, s44, out["comparisons"]["42"], out["comparisons"].get("44"), out["selection"]["42"])
    out["families_nan"] = {k: io.read_json(WORK / f"families_{k}_stats.json") for k in ("clean", "noise")}
    out["oof_check"] = verify_oof(D, seeds)
    out["a3_equals_a0_rows"] = {str(s): int((P[s]["A0"]["pred"] == P[s]["A3"]["pred"]).sum()) for s in seeds}
    io.write_json(HERE / "metrics_a3.json", out)
    write_report(out, classes)
    log("report_a3 written; decision", out["rules"]["decision"])


def verify_oof(D, seeds):
    fj = io.read_json(HERE / "folds.json")
    res = {}
    for seed in seeds:
        df = pd.read_csv(WORK / f"oof_a3_{seed}.csv", dtype=str, keep_default_na=False)
        fo = np.array([fj["seeds"][str(seed)]["fold_of"][r] for r in df.ROI])
        res[str(seed)] = {"rows": int(len(df)), "reserved_rois": int(df.ROI.isin(D.reserved).sum()),
                          "folds_equal_folds_json": bool((df.fold.astype(int).to_numpy() == fo).all())}
    log("oof verification", res)
    return res


def write_report(m, classes):
    f = lambda v, d=2: f"{v:.{d}f}"  # noqa: E731
    r = m["rules"]
    s42 = m["seeds"]["42"]
    s44 = m["seeds"].get("44")
    ran44 = r["seed44_run"]
    L = ["# Run 121 stage 4: arm A3 (texture and ring-wedge families)", ""]
    L.append(("**A3 is adopted.** " if r["passes"] else "**A3 is not adopted.** ") + r["decision_reason"][0].upper() + r["decision_reason"][1:] + ".")
    c42 = m["comparisons"]["42"]
    L += ["", f"A3 against A0, seed 42: gain {c42['diff_pp']:+.2f} points (95% interval {f(c42['lo'])} to {f(c42['hi'])}), fixes {c42['fixes']:,} against breaks {c42['breaks']:,}. "
          + (f"Seed 44: gain {m['comparisons']['44']['diff_pp']:+.2f} (interval {f(m['comparisons']['44']['lo'])} to {f(m['comparisons']['44']['hi'])})."
             if ran44 else "Seed 44: not run (futility stop, Addendum D)."), "",
          "Scores are macro-F1 over 15 classes on pooled out-of-fold predictions of the 55-day pool (36,983 crops). Seed 42 is the StratifiedGroupKFold "
          "assignment (primary); seed 44 is the random day split (Addendum A). The reference is A0 (stage 2); in a fold where no family is selected, A3's "
          "predictions are A0's.", "",
          "## Rule outcomes (section 5)", "", "| Rule | Outcome |", "|---|---|"]
    for k, v in r["rules"].items():
        L.append(f"| {k} | " + ("not run (seed 44 not run)" if v is None else "pass" if v else "**fail**") + " |")
    L += ["", f"Decision: **{r['decision']}**. {r['decision_reason'][0].upper() + r['decision_reason'][1:]}.", "",
          f"The noise03 drop rises by {r['noise03_drop_rise_pp']:+.2f} points (limit +0.50). The mean residual decision share is {f(100 * r['residual_share_seed42'], 2)}% (limit 10%).", ""]
    for seed in m["seeds_run"]:
        L += [f"## Selection by outer fold, seed {seed}", "", "| Fold | Selected | Inner base | Inner +texture | Inner +ring-wedge | Inner +both | Gain texture | Gain ring-wedge | Step-2 gain |",
              "|---|---|---|---|---|---|---|---|---|"]
        for t in m["selection"][str(seed)]:
            sc, info = t["inner_scores"], t["selection"]
            L.append(f"| {t['fold']} | {', '.join(t['selected']) or 'none (A0 predictions)'} | {f(sc['base'])} | {f(sc['tex'])} | {f(sc['rw'])} | "
                     f"{f(sc['both']) if 'both' in sc else 'not run'} | {info['gain_texture']:+.2f} | {info['gain_ringwedge']:+.2f} | "
                     f"{f(info['step2_gain']) if 'step2_gain' in info else 'n/a'} |")
        L.append("")
    L += ["Inner scores are pooled out-of-fold macro-F1 (points) over the three inner day-grouped folds of each outer fitting set, with the Addendum D "
          "approximation for the inner estimates. A family needs a gain of at least +0.30 over the inner A0 baseline (step 1) or over the first family (step 2).", ""]
    L += ["## Arms", "", "| Arm | Seed | Macro-F1 | Accuracy | ECE | noise03 drop | Residual share |", "|---|---|---|---|---|---|---|"]
    for seed in m["seeds_run"]:
        s = m["seeds"][str(seed)]
        for arm in ("A0", "A3", *HEADS):
            a = s[arm]
            share = f(100 * a["residual_share"]["mean"], 1) + "%" if "residual_share" in a else "n/a"
            L.append(f"| {arm} | {seed} | {f(a['macro_f1'])} | {f(a['accuracy'])} | {f(a['ece'], 3)} | {f(a['noise03']['drop'])} | {share} |")
    n_cov = s42["A0"]["noise03"]["n_covered"]
    L += ["", f"The noise03 drop is clean minus noise03 macro-F1 on the {n_cov:,} training crops that have a noise03 view (image heads: the 1,000-crop development panel; "
          "not comparable). The 15 estimated concept inputs stay clean under noise03 and the family columns are re-measured on the noisy pixels, as for A1.", "",
          "## Per-class F1 (A0 and A3)", "", "| Class | A0 seed 42 | A3 seed 42 | Change |" + (" A0 seed 44 | A3 seed 44 | Change |" if ran44 else ""),
          "|---|---|---|---|" + ("---|---|---|" if ran44 else "")]
    for c in classes:
        a0, a3 = s42["A0"]["per_class_f1"][c], s42["A3"]["per_class_f1"][c]
        name = f"**{c}**" if "curvisetus" in c else c
        row = f"| {name} | {f(a0)} | {f(a3)} | {a3 - a0:+.2f} |"
        if ran44:
            b0, b3 = s44["A0"]["per_class_f1"][c], s44["A3"]["per_class_f1"][c]
            row += f" {f(b0)} | {f(b3)} | {b3 - b0:+.2f} |"
        L.append(row)
    L += ["", "Per-class F1 is for interpretation only; adoption follows the rule. *Chaetoceros curvisetus* is in bold.", "",
          "## Fixes, breaks and residual share", "", "| Seed | Fixes | Breaks | Net | Residual share A0 | Residual share A3 |", "|---|---|---|---|---|---|"]
    for seed in m["seeds_run"]:
        c, s = m["comparisons"][str(seed)], m["seeds"][str(seed)]
        L.append(f"| {seed} | {c['fixes']:,} | {c['breaks']:,} | {c['fixes'] - c['breaks']:+,} | {f(100 * s['A0']['residual_share']['mean'], 2)}% | {f(100 * s['A3']['residual_share']['mean'], 2)}% |")
    L += ["", "## noise03 drop", "", "| Seed | A0 drop | A3 drop | Rise |", "|---|---|---|---|"]
    for seed in m["seeds_run"]:
        s = m["seeds"][str(seed)]
        L.append(f"| {seed} | {f(s['A0']['noise03']['drop'])} | {f(s['A3']['noise03']['drop'])} | {s['A3']['noise03']['drop'] - s['A0']['noise03']['drop']:+.2f} |")
    L += ["", "## Family measurement (NaN and failures)", ""]
    for k, label in (("clean", "clean pool (36,983 crops)"), ("noise", "noise03 training crops (27,385)")):
        st = m["families_nan"][k]
        L.append(f"- {label}: {st['failures']} measurement failures, {st['nan_rows']} crops with at least one NaN value; per-column NaN count "
                 f"{sorted(set(st['nan_per_column'].values()))}. A crop with no blob is NaN in all 26 columns and takes the fitting-row median.")
    L += ["", "## Gap to the image heads (image head minus our model; positive favours the image head)", "",
          "| Head | Seed | Gap to A0 (95% interval) | Gap to A3 (95% interval) |", "|---|---|---|---|"]
    for seed in m["seeds_run"]:
        for h in HEADS:
            g = m["image_gap"][str(seed)][h]
            L.append(f"| {h} | {seed} | {g['A0']['diff_pp']:+.2f} ({f(g['A0']['lo'])} to {f(g['A0']['hi'])}) | {g['A3']['diff_pp']:+.2f} ({f(g['A3']['lo'])} to {f(g['A3']['hi'])}) |")
    L += ["", "Image-head predictions are the stage-2 values; the heads were not refitted (Addendum D).", "", "## Limits", "",
          "- Texture columns are the `ifcb-features` v1.0.0 values, kept alongside the recorded schema texture inputs, which come from a different pipeline (Addendum B). "
          "Family columns have no recorded values, so fitting rows and assessment rows both carry the measured values.",
          "- Inner selection uses the cross-fitted concept estimates of Addendum D, which were fitted partly on inner assessment rows' recorded concept values (never labels). "
          "This affects the inner baseline and every candidate alike and never the outer assessment.",
          "- Selection can differ by fold; the reported A3 is the pooled predictions of whatever each fold selected, so it is not one fixed model.",
          "- No monotone constraint is declared for any new column; ring-wedge columns carry main effects only and the EBM keeps A0's settings and 3 interactions.",
          "- noise03 views exist only for training crops (74% of the pool); see stage 2 for the asymmetry inherited from run 105.",
          "- Seed 44 is a different fold assignment, not a different fitting seed. No multiplicity correction. No reserved crop was read."]
    if not ran44:
        L.append("- Seed 44 was not run: the futility stop of Addendum D applied after seed 42, so rule 2 was not evaluated.")
    (HERE / "REPORT_A3.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    st = sys.argv[1]
    if st == "score":
        stage_score(int(sys.argv[2]), tuple(int(v) for v in sys.argv[3].split(",")) if len(sys.argv) > 3 else range(5))
    elif st == "check42":
        stage_check42()
    elif st == "report":
        stage_report()
    else:
        raise SystemExit("unknown stage " + st)
