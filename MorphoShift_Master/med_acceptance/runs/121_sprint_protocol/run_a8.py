"""Run 121 stage 10: arm A8 (budget-compliant stack). Protocol: AMENDMENT.md section 5 and Addendum J.

  run_a8.py work <seed>   take the next unclaimed outer fold of the seed until none is left; start at most 2 processes.
                          Per outer fold: inner OOF log-probabilities, offsets, outer refit with noise03 probabilities.
                          Caches work/cache/a8_<seed>_<k>.npz and a8in_<seed>_<k>_<split>.npz
  run_a8.py wait <seed>   block (at most 8.5 min) until the five fold caches of the seed exist
  run_a8.py check42       futility check on seed 42 against A0+A5 (rules 1, 3, 4, 5, 6) -> work/futility_a8_42.json
  run_a8.py report        work/oof_a8_<seed>.csv, metrics_a8.json, REPORT_A8.md

A8 = A0 + A4 (outer_bags=16, interactions=10) + x8 in the residual (A6) + A5 offsets, residual k=4. This is S2 of
run_stack.py with 4 residual components instead of 8; run_stack.fit and run_stack.inner_logp are not called because they
write stk_* names. Run with: prelock/.venv/Scripts/python.exe -I -B run_a8.py <stage>. Estimates (est_*) and all
references are reused read-only. Remove work/cache/a8_claim_* before restarting after a crash.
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


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R5 = _load("run121_a5_a8", "run_a5.py")
R6 = _load("run121_a6_a8", "run_a6.py")  # load_views only
S = R5.S

WORK, CACHE = S.WORK, S.CACHE
LOGFILE = HERE / "run_log_a8.txt"
BRIEF = ROOT / ".claude" / "handoffs" / "20261210-1930-stage10-a8.md"
KD = 4
EBM = {"outer_bags": 16, "interactions": 10, "n_jobs": 4}
BUDGET = 0.10
LABEL = "selected after seeing results"
REF, NEW = "A0+A5", "A8"
COLS = (("A0", "A0"), (REF, "A0_A5"), (NEW, "A8"))


def log(*a):
    io.log(*a, file=LOGFILE)


def note(line):
    text = BRIEF.read_text(encoding="utf-8")
    text = text.replace("\n## Result", f"{time.strftime('%H:%M')} {line}\n\n## Result", 1)
    BRIEF.write_text(text, encoding="utf-8")


def cpath(head, seed, k):
    assert head == "A0"
    return CACHE / f"a8_{seed}_{k}.npz"


R5.cpath = cpath  # save_a5, have, pooled_a5 and fold_info of run_a5 now read and write the A8 caches only


def ref_path(ref, seed, k):
    return CACHE / (f"A0_{seed}_{k}.npz" if ref == "A0" else f"a5_A0_{seed}_{k}.npz")


def pooled_ref(D, ref, seed):
    """Pooled reference predictions, checked against the stage CSV they were reported from."""
    c = arms.collect([arms.load_fold(ref_path(ref, seed, k)) for k in range(5)], len(D.y))
    csv = pd.read_csv(WORK / (f"oof_{seed}.csv" if ref == "A0" else f"oof_a5_{seed}.csv"), dtype=str, keep_default_na=False)
    col = dict(COLS)[ref]
    assert csv.ROI.tolist() == D.roi.tolist()
    assert (csv[col].to_numpy(str) == c["pred"].astype(str)).all() and (csv[col + "_noise03"].to_numpy(str) == c["pred_n"].astype(str)).all()
    return c


def fit(D8, a, b, E, r105, **kw):
    return arms.run_arm_fold("A0", D8, a, b, E, r105, log, ebm_params=dict(EBM), kd=KD, **kw)


# ------------------------------------------------------------------ scoring

def inner_logp(D8, seed, k, a, E, r105):
    """Addendum F inner out-of-fold log-probabilities of A8."""
    P = np.full((len(a), len(D8.classes)), np.nan)
    for i, (ia, ib) in enumerate(families.inner_splits(D8, a)):
        part = CACHE / f"a8in_{seed}_{k}_{i}.npz"
        ra, rb = a[ia], a[ib]
        if not part.exists():
            t0 = time.time()
            arms.assert_fold_isolation(ra, rb, D8.days)
            res = fit(D8, ra, rb, {"fit": E["fit"][ia], "assess": E["fit"][ib]}, r105)
            assert np.array_equal(res["clean"]["rows"], rb)
            tmp = part.with_name(part.stem + ".partial.npz")
            np.savez_compressed(tmp, proba=res["clean"]["proba"])
            tmp.replace(part)
            log(f"A8 inner seed {seed} fold {k} split {i}: {time.time() - t0:.0f}s")
        with np.load(part, allow_pickle=False) as z:
            P[ib] = z["proba"]
    assert np.isfinite(P).all()
    return offsets.logp_from_proba(P)


def claim(seed, k):
    try:
        (CACHE / f"a8_claim_{seed}_{k}").open("x").close()
        return True
    except FileExistsError:
        return False


def stage_work(seed):
    if seed != 42:
        assert io.read_json(WORK / "futility_a8_42.json")["run_seed44"], "futility stop: seed 44 is not run"
    r105 = models.load_run105(HERE, WORK)
    D = S.inputs()
    D8 = R6.load_views(D)
    classes = D.classes
    fold = S.fold_sets(seed)
    for k in range(5):
        if cpath("A0", seed, k).exists() or not claim(seed, k):
            continue
        t0 = time.time()
        a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        arms.assert_fold_isolation(a, b, D.days, D.roi)
        assert (CACHE / f"est_{seed}_{k}.npz").exists(), "stage-2 estimates are reused, never refitted"
        E = S.get_estimates(D, seed, k, a, b)  # estimators keep the original x
        off, before, after = offsets.coordinate_ascent(inner_logp(D8, seed, k, a, E, r105), D.y[a], classes)
        log(f"A8 offsets seed {seed} fold {k}: inner macro-F1 {before:.4f} -> {after:.4f}; offsets {dict(zip(classes, off.round(1).tolist()))}")
        t1 = time.time()
        res = fit(D8, a, b, E, r105, noise_proba=True)
        meta = {"seconds_inner": t1 - t0, "seconds_outer": time.time() - t1, "kd": KD, "ebm_params": EBM,
                "n_terms": res["n_terms"], "n_pairs": res["n_pairs"], "pairs": res["pairs"], "violations": res["violations"]}
        R5.save_a5(D, "A0", seed, k, res, off, before, after, meta)
        new, ref = arms.load_fold(cpath("A0", seed, k)), arms.load_fold(ref_path(REF, seed, k))
        assert np.array_equal(new["rows"], ref["rows"]) and np.array_equal(new["rows_n"], ref["rows_n"])
        el = time.time() - t0
        share = 100 * new["share"].mean()
        line = (f"A8 seed {seed} fold {k}: outer macro-F1 {metrics.macro_f1(D.y[b], ref['pred'], classes):.2f} (A0+A5) -> "
                f"{metrics.macro_f1(D.y[b], new['pred'], classes):.2f}, residual share {share:.2f}% ({el:.0f}s)")
        log(line)
        try:
            (CACHE / f"a8_note_{seed}.flag").open("x").close()
        except FileExistsError:
            continue
        note(f"step {2 if seed == 42 else 3} started - {line}; 5 folds at 2 processes about {3 * el / 60:.0f} min - remaining folds")


def stage_wait(seed):
    t0 = time.time()
    while time.time() - t0 < 510 and not R5.have("A0", seed):
        time.sleep(15)
    print("folds done:", [k for k in range(5) if cpath("A0", seed, k).exists()])


# ------------------------------------------------------------------ rules

def scores(D, c):
    out = S.arm_scores(D, c, "A0")
    y, p = np.asarray(D.y), c["pred"].astype(str)
    out["balanced_accuracy"] = 100 * float(np.mean([(p[y == k] == k).mean() for k in D.classes]))
    return out


def stage_check42():
    D = S.inputs()
    ref, new = pooled_ref(D, REF, 42), R5.pooled_a5("A0", 42, len(D.y))
    s_ref, s_new = scores(D, ref), scores(D, new)
    c = S.paired(D, ref, new)
    r, drop_rise, share = R5.rules_for("A0", s_ref, s_new, c)
    failed = [x for x in R5.FUTILITY_KEYS + ("6_residual_share_le_10pct",) if not r[x]]
    out = {"rules_seed42": r, "failed": failed, "run_seed44": not failed, "seed42_gain_pp": c["diff_pp"], "ci": [c["lo"], c["hi"]],
           "fixes": c["fixes"], "breaks": c["breaks"], "noise03_drop_rise_pp": drop_rise, "residual_share": share,
           "ref_macro_f1": s_ref["macro_f1"], "a8_macro_f1": s_new["macro_f1"]}
    io.write_json(WORK / "futility_a8_42.json", out)
    log("futility check A8 seed 42", out)
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ report

def verify_oof(D, seed):
    fj = io.read_json(HERE / "folds.json")
    df = pd.read_csv(WORK / f"oof_a8_{seed}.csv", dtype=str, keep_default_na=False)
    old = pd.read_csv(WORK / f"oof_a5_{seed}.csv", dtype=str, keep_default_na=False)
    fo = np.array([fj["seeds"][str(seed)]["fold_of"][r] for r in df.ROI])
    return {"rows": int(len(df)), "reserved_rois": int(df.ROI.isin(D.reserved).sum()),
            "folds_equal_folds_json": bool((df.fold.astype(int).to_numpy() == fo).all()),
            "reference_equals_oof_a5": bool((old.ROI == df.ROI).all() and (old.A0_A5 == df.A0_A5).all()
                                            and (old.A0_A5_noise03 == df.A0_A5_noise03).all())}


def share_info(c):
    return {"per_fold": [float(c["share"][c["fold"] == k].mean()) for k in range(5)], "mean": float(c["share"].mean())}


def csv_pred(D, name, col):
    df = pd.read_csv(WORK / name, dtype=str, keep_default_na=False)
    assert df.ROI.tolist() == D.roi.tolist()
    return {"pred": df[col].to_numpy(str)}


def stage_report():
    D = S.inputs()
    classes, n = D.classes, len(D.y)
    fut = io.read_json(WORK / "futility_a8_42.json")
    seeds = [s for s in S.SEEDS if R5.have("A0", s)]
    assert seeds == ([42, 44] if fut["run_seed44"] else [42]), (seeds, "seeds scored differ from the futility check")
    m6 = io.read_json(HERE / "metrics_a6.json")
    assert m6["adopted_configuration"]["A0"] == REF and m6["adopted_configuration"]["IMG092"] == "IMG092+A6"
    out = {"kd": KD, "ebm_params": EBM, "residual_budget": BUDGET, "selection_label": LABEL, "reference": REF, "seeds_run": seeds,
           "bootstrap": {"n_boot": 2000, "seed": 42}, "futility_seed42": fut, "seeds": {}, "comparisons": {}, "residual_share": {},
           "offsets": {}, "image_gap": {}, "s2": {}, "oof_check": {}}
    for seed in seeds:
        s = str(seed)
        P = {"A0": pooled_ref(D, "A0", seed), REF: pooled_ref(D, REF, seed), NEW: R5.pooled_a5("A0", seed, n)}
        assert all((P[k]["fold"] == P["A0"]["fold"]).all() for k in P)
        out["seeds"][s] = {k: scores(D, v) for k, v in P.items()}
        out["comparisons"][s] = {k: S.paired(D, P[k], P[NEW]) for k in ("A0", REF)}
        out["residual_share"][s] = {k: share_info(v) for k, v in P.items()}
        out["offsets"][s] = R5.fold_info("A0", seed)
        for t in out["offsets"][s]:
            meta = arms.load_fold(cpath("A0", seed, t["fold"]))["meta"]
            t.update({k: meta[k] for k in ("n_terms", "n_pairs", "violations")})
        img = csv_pred(D, f"oof_a6_{seed}.csv", "IMG092_A6")
        out["image_gap"][s] = {k: S.paired(D, v, img) for k, v in P.items()}
        if (WORK / f"oof_stack_{seed}.csv").exists():
            s2 = csv_pred(D, f"oof_stack_{seed}.csv", "S2")
            out["s2"][s] = {"a8_minus_s2": S.paired(D, s2, P[NEW]), "s2_macro_f1": metrics.macro_f1(D.y, s2["pred"], classes)}
        df = {"ROI": D.roi, "day_group": D.days, "fold": P["A0"]["fold"], "class": D.y}
        for key, col in COLS:
            df[col], df[col + "_noise03"] = P[key]["pred"], P[key]["pred_n"]
        pd.DataFrame(df).to_csv(WORK / f"oof_a8_{seed}.csv", index=False)
        out["oof_check"][s] = verify_oof(D, seed)
    c44 = out["comparisons"].get("44", {}).get(REF)
    s42 = out["seeds"]["42"]
    d = R5.head_decision("A0", s42, None, s42[REF], s42[NEW], out["comparisons"]["42"][REF], c44)
    d["decision_reason"] = d["decision_reason"].replace("Addendum F", "Addendum J")
    out["decision"] = d
    out["adopted_configuration"] = NEW if d["passes"] else REF
    log("A8 oof verification", out["oof_check"])
    io.write_json(HERE / "metrics_a8.json", out)
    (HERE / "REPORT_A8.md").write_text(report_text(io.read_json(HERE / "metrics_a8.json"), classes), encoding="utf-8")
    log("report_a8 written; decision", d["decision"], d["decision_reason"])


def report_text(m, classes):
    pc = lambda v: f"{100 * v:.2f}%"  # noqa: E731
    gap = lambda v: f"{v['diff_pp']:+.4f} ({v['lo']:.4f} to {v['hi']:.4f})"  # noqa: E731
    d, seeds, names = m["decision"], list(m["seeds"]), ("A0", REF, NEW)
    L = ["# Run 121 stage 10: arm A8 (budget-compliant stack)", "",
         f"**Decision:** A8 against {REF}: **{d['decision']}** ({d['decision_reason']}). Our model's configuration is "
         f"{m['adopted_configuration']}" + (f" (**{m['selection_label']}**)" if d["passes"] else "") + ".", "",
         f"**Post-hoc selection (Addendum J): A8 is {m['selection_label']}.** It was defined after the single-arm results of A4 and A6 "
         "and the stack results of Addendum I were seen, and its components were chosen on the same seed-42 folds that judge it. Its "
         "gain is optimistically biased.", "",
         "A8 = A0 + A4 (`outer_bags=16`, `interactions=10`) + `x8` in the residual (A6; the concept estimators keep `x`) + A5 offsets "
         f"re-chosen on inner folds, with {m['kd']} residual components. The stage-2 concept estimates are reused.", "",
         "Scores are on pooled out-of-fold predictions of the 55-day pool (36,983 crops), 15 classes. Intervals are paired day-block "
         f"bootstrap 95% intervals ({m['bootstrap']['n_boot']:,} resamples, seed {m['bootstrap']['seed']}).", "",
         "## Rule outcomes (section 5, against A0+A5)", "", "| Rule | Outcome |", "|---|---|"]
    for key, v in sorted(d["rules"].items()):
        L.append(f"| {key} | {'not run (seed 44 not run)' if v is None else 'pass' if v else '**fail**'} |")
    s44 = "not run (futility stop, Addendum J)" if not d["seed44_run"] else (
        f"{d['seed44_gain_pp']:+.4f} ({d['seed44_ci'][0]:.4f} to {d['seed44_ci'][1]:.4f})")
    L += ["", f"- Seed-42 gain: {d['seed42_gain_pp']:+.4f} (95% interval {d['seed42_ci'][0]:.4f} to {d['seed42_ci'][1]:.4f}).",
          f"- Seed-44 gain: {s44}.",
          f"- noise03 drop rise (seed 42): {d['noise03_drop_rise_pp']:+.4f} (limit +0.50).",
          f"- Residual decision share (seed 42): {pc(d['residual_share_seed42'])} (budget {pc(m['residual_budget'])}).",
          "", "## Scores", "", "| Configuration | Seed | Macro-F1 | Accuracy | Balanced accuracy |", "|---|---|---|---|---|"]
    for s in seeds:
        for k in names:
            a = m["seeds"][s][k]
            L.append(f"| {k} | {s} | {a['macro_f1']:.4f} | {a['accuracy']:.4f} | {a['balanced_accuracy']:.4f} |")
    L += ["", "## Gains, fixes and breaks (macro-F1 points)", "", "| Reference | Seed | A8 gain (95% interval) | Fixes | Breaks | Net |",
          "|---|---|---|---|---|---|"]
    for ref in (REF, "A0"):
        for s in seeds:
            c = m["comparisons"][s][ref]
            L.append(f"| {ref} | {s} | {gap(c)} | {c['fixes']:,} | {c['breaks']:,} | {c['fixes'] - c['breaks']:+,} |")
    L += ["", "## noise03 drop", "", "| Seed | A0 | A0+A5 | A8 | A8 rise over A0+A5 |", "|---|---|---|---|---|"]
    for s in seeds:
        a, b, c = (m["seeds"][s][k]["noise03"]["drop"] for k in names)
        L.append(f"| {s} | {a:.4f} | {b:.4f} | {c:.4f} | {c - b:+.4f} |")
    n_cov = m["seeds"]["42"][NEW]["noise03"]["n_covered"]
    L += ["", f"The drop is clean minus noise03 macro-F1 on the {n_cov:,} training crops with a noise03 view. Estimated concepts and "
              "residual features stay clean under noise03 (run 105 harness)."]
    L += ["", "## Residual decision share", "",
          "| Seed | Configuration | " + " | ".join(f"Fold {k}" for k in range(5)) + " | Mean |", "|---|---|" + "---|" * 6]
    for s in seeds:
        for k in names:
            v = m["residual_share"][s][k]
            L.append(f"| {s} | {k} | " + " | ".join(pc(x) for x in v["per_fold"]) + f" | {pc(v['mean'])} |")
    for s in seeds:
        L += ["", f"## Per-class F1, seed {s}", "", "| Class | A0 | A0+A5 | A8 | A8 - A0+A5 |", "|---|---|---|---|---|"]
        for c in classes:
            a, b, e = (m["seeds"][s][k]["per_class_f1"][c] for k in names)
            L.append(f"| {c} | {a:.4f} | {b:.4f} | {e:.4f} | {e - b:+.4f} |")
    L += ["", "Per-class F1 is for interpretation only; adoption follows the rule."]
    for s in seeds:
        o = m["offsets"][s]
        L += ["", f"## Offsets per fold, seed {s}", "", "| Class | " + " | ".join(f"Fold {k}" for k in range(5)) + " |", "|---|" + "---|" * 5]
        for c in classes:
            L.append(f"| {c} | " + " | ".join(f"{t['offsets'][c]:+.1f}" for t in o) + " |")
        L += ["", "| Fold | Inner macro-F1 before | Inner after | Outer rows changed by the offsets | Pair terms | Non-monotone |",
              "|---|---|---|---|---|---|"]
        for t in o:
            L.append(f"| {t['fold']} | {t['inner_before']:.4f} | {t['inner_after']:.4f} | {t['outer_rows_changed']:,} of {t['n_rows']:,} | "
                     f"{t['n_pairs']} | {t['violations']} |")
    L += ["", "## For information: gap to IMG092+A6 (image head minus the configuration; positive favours the image head)", "",
          "| Configuration | " + " | ".join(f"Seed {s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
    for k in names:
        L.append(f"| {k} | " + " | ".join(gap(m["image_gap"][s][k]) for s in seeds) + " |")
    L += ["", "## For information: difference from S2 (exploratory, 8 residual components)", "",
          "| Seed | S2 macro-F1 | A8 minus S2 (95% interval) | Fixes | Breaks |", "|---|---|---|---|---|"]
    for s, v in m["s2"].items():
        c = v["a8_minus_s2"]
        L.append(f"| {s} | {v['s2_macro_f1']:.4f} | {gap(c)} | {c['fixes']:,} | {c['breaks']:,} |")
    L += ["", "## Limits", "",
          f"- A8 is {m['selection_label']} (Addendum J). The seed-44 rule is only a partial check against this bias, and the freeze-run "
          "ablation must show A4 and A6 each contributing. A fresh labelled test set would be the only unbiased number.",
          "- Inner scores use the Addendum D approximation (fit-side estimates for inner assessment rows).",
          "- noise03 views exist only for training crops.",
          "- No multiplicity correction. No reserved crop was read.",
          ("- Seed 44 is a different fold assignment, not a different fitting seed." if d["seed44_run"] else
           "- Seed 44 not run (futility stop, Addendum J); rule 2 not evaluated.")]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "work":
        stage_work(int(sys.argv[2]))
    elif st == "wait":
        stage_wait(int(sys.argv[2]))
    elif st == "check42":
        stage_check42()
    elif st == "report":
        stage_report()
    else:
        raise SystemExit("unknown stage " + st)
