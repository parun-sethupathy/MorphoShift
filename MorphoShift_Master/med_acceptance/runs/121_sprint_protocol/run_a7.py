"""Run 121 stage 8: arm A7 (residual of 8 on A0+A5). Protocol: AMENDMENT.md section 4 (A7), section 5, Addendum H.

  run_a7.py score <seed> [folds]  per outer fold: inner OOF log-probabilities (kd=8), offsets, outer refit with noise03 probabilities
                                  folds like 0,2,4 (default all). Caches work/cache/a7_<seed>_<k>.npz and a7in_<seed>_<k>_<split>.npz
  run_a7.py check42               futility check against A0+A5 (rules 1, 3, 4, 5, 6) -> work/futility_a7_42.json
  run_a7.py report                work/oof_a7_<seed>.csv, metrics_a7.json, REPORT_A7.md

Run with: prelock/.venv/Scripts/python.exe -I -B run_a7.py <stage>. The reference A0+A5 (work/cache/a5_A0_*) and the
stage-2 estimates (est_*) are reused read-only. The procedure is run_a5.py's with 8 residual components.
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
from morphoshift import arms, families, io, metrics, models, offsets  # noqa: E402

_spec = importlib.util.spec_from_file_location("run121_a5", HERE / "run_a5.py")
R5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R5)
S = R5.S

WORK, CACHE = S.WORK, S.CACHE
LOGFILE = HERE / "run_log_a7.txt"
BRIEF = ROOT / ".claude" / "handoffs" / "20261210-1430-stage8-a7.md"
KD = 8
BUDGET = 0.10
P6_PRIOR = 0.102
REF, NEW = "A0+A5", "A0+A5+A7"
COLS = ("A0_A5", "A0_A5_A7")


def log(*a):
    io.log(*a, file=LOGFILE)


def note(line):
    text = BRIEF.read_text(encoding="utf-8")
    text = text.replace("\n## Result", f"{time.strftime('%H:%M')} {line}\n\n## Result", 1)
    BRIEF.write_text(text, encoding="utf-8")


def cpath(head, seed, k):
    assert head == "A0"
    return CACHE / f"a7_{seed}_{k}.npz"


R5.cpath = cpath  # save_a5, have, pooled_a5 and fold_info of run_a5 now read and write the A7 caches only


def ref_path(seed, k):
    return CACHE / f"a5_A0_{seed}_{k}.npz"


def pooled_ref(seed, n):
    return arms.collect([arms.load_fold(ref_path(seed, k)) for k in range(5)], n)


def fit(D, a, b, E, r105, **kw):
    return arms.run_arm_fold("A0", D, a, b, E, r105, log, ebm_params=R5.ebm_params(), kd=KD, **kw)


# ------------------------------------------------------------------ scoring

def inner_logp(D, seed, k, a, E, r105):
    """Addendum F inner out-of-fold log-probabilities of A0 with 8 residual components."""
    P = np.full((len(a), len(D.classes)), np.nan)
    for i, (ia, ib) in enumerate(families.inner_splits(D, a)):
        part = CACHE / f"a7in_{seed}_{k}_{i}.npz"
        ra, rb = a[ia], a[ib]
        if not part.exists():
            t0 = time.time()
            arms.assert_fold_isolation(ra, rb, D.days)
            res = fit(D, ra, rb, {"fit": E["fit"][ia], "assess": E["fit"][ib]}, r105)
            assert np.array_equal(res["clean"]["rows"], rb)
            tmp = part.with_name(part.stem + ".partial.npz")
            np.savez_compressed(tmp, proba=res["clean"]["proba"])
            tmp.replace(part)
            log(f"A7 inner seed {seed} fold {k} split {i}: {time.time() - t0:.0f}s")
        with np.load(part, allow_pickle=False) as z:
            P[ib] = z["proba"]
    assert np.isfinite(P).all()
    return offsets.logp_from_proba(P)


def stage_score(seed, folds=range(5)):
    if seed != 42:
        assert io.read_json(WORK / "futility_a7_42.json")["run_seed44"], "futility stop: seed 44 is not run"
    r105 = models.load_run105(HERE, WORK)
    D = S.inputs()
    fold = S.fold_sets(seed)
    classes = D.classes
    for k in folds:
        if cpath("A0", seed, k).exists():
            continue
        t0 = time.time()
        a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        arms.assert_fold_isolation(a, b, D.days, D.roi)
        assert (CACHE / f"est_{seed}_{k}.npz").exists(), "stage-2 estimates are reused, never refitted"
        E = S.get_estimates(D, seed, k, a, b)
        off, before, after = offsets.coordinate_ascent(inner_logp(D, seed, k, a, E, r105), D.y[a], classes)
        log(f"A7 offsets seed {seed} fold {k}: inner macro-F1 {before:.4f} -> {after:.4f}; offsets {dict(zip(classes, off.round(1).tolist()))}")
        t1 = time.time()
        res = fit(D, a, b, E, r105, noise_proba=True)
        R5.save_a5(D, "A0", seed, k, res, off, before, after, {"seconds_inner": t1 - t0, "seconds_outer": time.time() - t1, "kd": KD})
        new, ref = arms.load_fold(cpath("A0", seed, k)), arms.load_fold(ref_path(seed, k))
        assert np.array_equal(new["rows"], ref["rows"]) and np.array_equal(new["rows_n"], ref["rows_n"])
        el = time.time() - t0
        log(f"A7 seed {seed} fold {k}: outer macro-F1 {metrics.macro_f1(D.y[b], ref['pred'], classes):.2f} -> "
            f"{metrics.macro_f1(D.y[b], new['pred'], classes):.2f}, residual share {100 * new['share'].mean():.2f}% ({el:.0f}s)")
        if k == 0:
            proj = 5 * el / 2 / 60  # 5 folds at 2 processes
            note(f"step 2 started - seed {seed} fold 0 done in {el:.0f}s, 5 folds at 2 processes about {proj:.0f} min - remaining folds")
            if seed == 42 and proj > 120:
                note(f"BLOCKED: seed 42 projects to {proj:.0f} min (> 120) after fold 0 took {el:.0f}s; continue?")
                raise SystemExit("BLOCKED: seed 42 projection above 2 h")


# ------------------------------------------------------------------ rules

def stage_check42():
    D = S.inputs()
    ref, new = pooled_ref(42, len(D.y)), R5.pooled_a5("A0", 42, len(D.y))
    s_ref, s_new = S.arm_scores(D, ref, "A0"), S.arm_scores(D, new, "A0")
    c = S.paired(D, ref, new)
    r, drop_rise, share = R5.rules_for("A0", s_ref, s_new, c)
    failed = [x for x in R5.FUTILITY_KEYS + ("6_residual_share_le_10pct",) if not r[x]]
    out = {"rules_seed42": r, "failed": failed, "run_seed44": not failed, "seed42_gain_pp": c["diff_pp"], "ci": [c["lo"], c["hi"]],
           "fixes": c["fixes"], "breaks": c["breaks"], "noise03_drop_rise_pp": drop_rise, "residual_share": share,
           "ref_macro_f1": s_ref["macro_f1"], "a7_macro_f1": s_new["macro_f1"]}
    io.write_json(WORK / "futility_a7_42.json", out)
    log("futility check A7 seed 42", out)
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ report

def verify_oof(D, seed):
    fj = io.read_json(HERE / "folds.json")
    df = pd.read_csv(WORK / f"oof_a7_{seed}.csv", dtype=str, keep_default_na=False)
    old = pd.read_csv(WORK / f"oof_a5_{seed}.csv", dtype=str, keep_default_na=False)
    fo = np.array([fj["seeds"][str(seed)]["fold_of"][r] for r in df.ROI])
    return {"rows": int(len(df)), "reserved_rois": int(df.ROI.isin(D.reserved).sum()),
            "folds_equal_folds_json": bool((df.fold.astype(int).to_numpy() == fo).all()),
            "reference_equals_oof_a5": bool((old.ROI == df.ROI).all() and (old.A0_A5 == df.A0_A5).all()
                                            and (old.A0_A5_noise03 == df.A0_A5_noise03).all())}


def share_info(c):
    return {"per_fold": [float(c["share"][c["fold"] == k].mean()) for k in range(5)], "total": float(c["share"].mean())}


def stage_report():
    D = S.inputs()
    classes, n = D.classes, len(D.y)
    fut = io.read_json(WORK / "futility_a7_42.json")
    seeds = [s for s in S.SEEDS if R5.have("A0", s)]
    assert seeds == ([42, 44] if fut["run_seed44"] else [42]), (seeds, "seeds scored differ from the futility check")
    m6 = io.read_json(HERE / "metrics_a6.json")
    assert m6["adopted_configuration"]["A0"] == REF and m6["adopted_configuration"]["IMG092"] == "IMG092+A6"
    out = {"kd": KD, "residual_budget": BUDGET, "p6_prior_share": P6_PRIOR, "seeds_run": seeds, "seeds": {}, "comparisons": {},
           "residual_share": {}, "offsets": {}, "image_gap": {}, "oof_check": {}, "bootstrap": {"n_boot": 2000, "seed": 42},
           "futility_seed42": fut}
    for seed in seeds:
        s = str(seed)
        ref, new = pooled_ref(seed, n), R5.pooled_a5("A0", seed, n)
        assert (ref["fold"] == new["fold"]).all()
        out["seeds"][s] = {"ref": S.arm_scores(D, ref, "A0"), "a7": S.arm_scores(D, new, "A0")}
        out["comparisons"][s] = S.paired(D, ref, new)
        out["residual_share"][s] = {"ref": share_info(ref), "a7": share_info(new)}
        out["offsets"][s] = {"a7": R5.fold_info("A0", seed),
                             "a5": [{"fold": k, "offsets": arms.load_fold(ref_path(seed, k))["meta"]["offsets"]} for k in range(5)]}
        df = {"ROI": D.roi, "day_group": D.days, "fold": new["fold"], "class": D.y}
        for col, c in zip(COLS, (ref, new)):
            df[col], df[col + "_noise03"] = c["pred"], c["pred_n"]
        pd.DataFrame(df).to_csv(WORK / f"oof_a7_{seed}.csv", index=False)
        out["oof_check"][s] = verify_oof(D, seed)
        img = pd.read_csv(WORK / f"oof_a6_{seed}.csv", dtype=str, keep_default_na=False)
        assert img.ROI.tolist() == D.roi.tolist()
        head = {"pred": img.IMG092_A6.to_numpy(str)}
        stage7 = m6["image_gap"][s]["IMG092"]["adopted"]
        assert abs(S.paired(D, ref, head)["diff_pp"] - stage7["diff_pp"]) < 1e-9
        out["image_gap"][s] = {"stage7_vs_ref": stage7, "vs_a7": S.paired(D, new, head)}
    c44 = out["comparisons"].get("44")
    s42 = out["seeds"]["42"]
    d = R5.head_decision("A0", s42, None, s42["ref"], s42["a7"], out["comparisons"]["42"], c44)
    d["decision_reason"] = d["decision_reason"].replace("Addendum F", "Addendum H")
    out["decision"] = d
    out["adopted_configuration"] = NEW if d["passes"] else REF
    log("A7 oof verification", out["oof_check"])
    io.write_json(HERE / "metrics_a7.json", out)
    write_report(out, classes)
    log("report_a7 written; decision", d["decision"], d["decision_reason"])


def write_report(m, classes):
    gap = lambda v: f"{v['diff_pp']:+.4f} ({v['lo']:.4f} to {v['hi']:.4f})"  # noqa: E731
    pc = lambda v: f"{100 * v:.2f}%"  # noqa: E731
    d = m["decision"]
    L = ["# Run 121 stage 8: arm A7 (residual of 8)", "",
         f"**Decision:** {NEW} against {REF}: **{d['decision']}** ({d['decision_reason']}). Our model's configuration is "
         f"{m['adopted_configuration']}.", "",
         "A7 raises the residual PCA from 4 to 8 components. Everything else is as in A0, and the A5 offsets are re-chosen on inner "
         "folds with 8 components (Addendum H). The stage-2 concept estimates are reused.", "",
         "Scores are macro-F1 over 15 classes on pooled out-of-fold predictions of the 55-day pool (36,983 crops). Seed 42 is the "
         "primary assignment; seed 44 is the random day split (Addendum A).", "", "## Rule outcomes (section 5)", "",
         "| Rule | Outcome |", "|---|---|"]
    for key, v in sorted(d["rules"].items()):
        L.append(f"| {key} | {'not run (seed 44 not run)' if v is None else 'pass' if v else '**fail**'} |")
    s44 = "not run (futility stop, Addendum H)" if not d["seed44_run"] else (
        f"{d['seed44_gain_pp']:+.4f} ({d['seed44_ci'][0]:.4f} to {d['seed44_ci'][1]:.4f})")
    L += ["", f"- Seed-42 gain: {d['seed42_gain_pp']:+.4f} (95% interval {d['seed42_ci'][0]:.4f} to {d['seed42_ci'][1]:.4f}).",
          f"- Seed-44 gain: {s44}.",
          f"- noise03 drop rise (seed 42): {d['noise03_drop_rise_pp']:+.4f} (limit +0.50).",
          f"- Residual decision share (seed 42): {pc(d['residual_share_seed42'])} (budget {pc(m['residual_budget'])}).",
          "", "## Residual decision share", "",
          f"Budget {pc(m['residual_budget'])}. The prior from step 3 pilot P6 at 8 components was {pc(m['p6_prior_share'])}. Rule 6 is "
          "judged on the seed-42 total.", "",
          "| Seed | Configuration | " + " | ".join(f"Fold {k}" for k in range(5)) + " | Total |", "|---|---|" + "---|" * 6]
    for seed, v in m["residual_share"].items():
        for key, lab in (("ref", REF), ("a7", NEW)):
            L.append(f"| {seed} | {lab} | " + " | ".join(pc(x) for x in v[key]["per_fold"]) + f" | {pc(v[key]['total'])} |")
    L += ["", "## Scores", "", "| Configuration | Seed | Macro-F1 | Accuracy | ECE |", "|---|---|---|---|---|"]
    for seed, s in m["seeds"].items():
        for key, lab in (("ref", REF), ("a7", NEW)):
            a = s[key]
            L.append(f"| {lab} | {seed} | {a['macro_f1']:.4f} | {a['accuracy']:.2f} | {a['ece']:.3f} |")
    L += ["", "## Fixes and breaks", "", "| Seed | Fixes | Breaks | Net |", "|---|---|---|---|"]
    for seed, c in m["comparisons"].items():
        L.append(f"| {seed} | {c['fixes']:,} | {c['breaks']:,} | {c['fixes'] - c['breaks']:+,} |")
    L += ["", "## noise03 drop", "", f"| Seed | {REF} | {NEW} | Rise |", "|---|---|---|---|"]
    for seed, s in m["seeds"].items():
        a, b = s["ref"]["noise03"]["drop"], s["a7"]["noise03"]["drop"]
        L.append(f"| {seed} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
    n_cov = m["seeds"]["42"]["ref"]["noise03"]["n_covered"]
    L += ["", f"The drop is clean minus noise03 macro-F1 on the {n_cov:,} training crops with a noise03 view. The residual features "
              "stay clean under noise03 (run 105 harness)."]
    for seed, s in m["seeds"].items():
        L += ["", f"## Per-class F1, seed {seed}", "", f"| Class | {REF} | {NEW} | Change |", "|---|---|---|---|"]
        for c in classes:
            a, b = s["ref"]["per_class_f1"][c], s["a7"]["per_class_f1"][c]
            L.append(f"| {c} | {a:.2f} | {b:.2f} | {b - a:+.2f} |")
    L += ["", "Per-class F1 is for interpretation only; adoption follows the rule."]
    for seed, o in m["offsets"].items():
        L += ["", f"## Offsets per fold, seed {seed} ({NEW}; {REF} in brackets)", "",
              "| Class | " + " | ".join(f"Fold {k}" for k in range(5)) + " |", "|---|" + "---|" * 5]
        for c in classes:
            L.append(f"| {c} | " + " | ".join(f"{t['offsets'][c]:+.1f} ({u['offsets'][c]:+.1f})" for t, u in zip(o["a7"], o["a5"])) + " |")
        L += ["", "| Fold | Inner macro-F1 before | Inner after | Inner gain | Outer rows changed by the offsets |", "|---|---|---|---|---|"]
        for t in o["a7"]:
            L.append(f"| {t['fold']} | {t['inner_before']:.4f} | {t['inner_after']:.4f} | {t['inner_gain']:+.4f} | "
                     f"{t['outer_rows_changed']:,} of {t['n_rows']:,} |")
    L += ["", "## Gap to IMG092+A6 (image head minus our model; positive favours the image head)", "",
          f"| Seed | Against {REF} (stage 7) | Against {NEW} |", "|---|---|---|"]
    for seed, g in m["image_gap"].items():
        L.append(f"| {seed} | {gap(g['stage7_vs_ref'])} | {gap(g['vs_a7'])} |")
    L += ["", "## Limits", "",
          "- Inner scores use the Addendum D approximation (fit-side estimates for inner assessment rows).",
          "- noise03 views exist only for training crops.",
          "- No multiplicity correction. No reserved crop was read."]
    if d["seed44_run"]:
        L.append("- Seed 44 is a different fold assignment, not a different fitting seed.")
    else:
        L.append("- Seed 44 not run (futility stop, Addendum H); rule 2 not evaluated.")
    (HERE / "REPORT_A7.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "score":
        folds = tuple(int(v) for v in sys.argv[3].split(",")) if len(sys.argv) > 3 else range(5)
        stage_score(int(sys.argv[2]), folds)
    elif st == "check42":
        stage_check42()
    elif st == "report":
        stage_report()
    else:
        raise SystemExit("unknown stage " + st)
