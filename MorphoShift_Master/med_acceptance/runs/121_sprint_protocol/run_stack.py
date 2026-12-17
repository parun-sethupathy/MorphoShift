"""Run 121 stage 9: exploratory stacks S1 and S2. Protocol: AMENDMENT.md Addendum I. Nothing is adopted.

  run_stack.py work     take the next unclaimed (stack, seed, fold) from the queue until it is empty; start at most 2 processes.
                        Per outer fold: inner OOF log-probabilities, offsets, outer refit with noise03 probabilities.
                        Caches work/cache/stk_<S>_<seed>_<k>.npz and stkin_<S>_<seed>_<k>_<split>.npz
  run_stack.py report   work/oof_stack_<seed>.csv, metrics_stack.json, REPORT_STACK.md

S1 = A0 + ring-wedge (fixed) + A4 (outer_bags=16, interactions=10) + x8 in the residual (A6) + kd=8 (A7) + A5 offsets.
S2 = S1 without ring-wedge. A7 is in both stacks because its seed-42 gain in metrics_a7.json is above 0.

Run with: prelock/.venv/Scripts/python.exe -I -B run_stack.py <stage>. Estimates (est_*) and all references are reused read-only.
Remove work/cache/stk_claim_* before restarting after a crash.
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
from morphoshift import arms, families, io, metrics, models, offsets  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R5 = _load("run121_a5_stack", "run_a5.py")
R6 = _load("run121_a6_stack", "run_a6.py")  # load_views only
S = R5.S

WORK, CACHE = S.WORK, S.CACHE
LOGFILE = HERE / "run_log_stack.txt"
BRIEF = ROOT / ".claude" / "handoffs" / "20261210-1520-stage9-stack.md"
SEED42_ONLY = WORK / "stk_seed42_only.flag"
KD = 8
EBM = {"outer_bags": 16, "interactions": 10, "n_jobs": 4}
STACKS = {"S1": ("ringwedge",), "S2": ()}
QUEUE = (("S1", 42), ("S2", 42), ("S1", 44), ("S2", 44))
MAX_HOURS = 8.5
REFS = {"A0": "A0", "A0+A5": "A0_A5"}


def log(*a):
    io.log(*a, file=LOGFILE)


def note(line):
    text = BRIEF.read_text(encoding="utf-8")
    text = text.replace("\n## Result", f"{time.strftime('%H:%M')} {line}\n\n## Result", 1)
    BRIEF.write_text(text, encoding="utf-8")


def cpath(head, seed, k):
    assert head in STACKS
    return CACHE / f"stk_{head}_{seed}_{k}.npz"


R5.cpath = cpath  # save_a5, have, pooled_a5 and fold_info of run_a5 now read and write the stack caches only


def check_a7_included():
    gain = io.read_json(HERE / "metrics_a7.json")["comparisons"]["42"]["diff_pp"]
    assert gain > 0, "Addendum I: A7 is in the stacks only if its seed-42 gain is above 0"
    return gain


def fit(name, D8, a, b, E, r105, F, Fn, **kw):
    """One fit of stack `name` on rows `a`, assessed on `b`; `D8` carries x8 for the residual."""
    fams = STACKS[name]
    augment = (lambda Xf, views, lay: families.add_columns(Xf, views, lay, a, F, Fn, fams, KD)) if fams else None
    return arms.run_arm_fold("A0", D8, a, b, E, r105, log, ebm_params=dict(EBM), kd=KD, augment=augment, **kw)


# ------------------------------------------------------------------ scoring

def inner_logp(name, D8, seed, k, a, E, r105, F, Fn):
    """Addendum F inner out-of-fold log-probabilities of the stack."""
    P = np.full((len(a), len(D8.classes)), np.nan)
    for i, (ia, ib) in enumerate(families.inner_splits(D8, a)):
        part = CACHE / f"stkin_{name}_{seed}_{k}_{i}.npz"
        ra, rb = a[ia], a[ib]
        if not part.exists():
            t0 = time.time()
            arms.assert_fold_isolation(ra, rb, D8.days)
            res = fit(name, D8, ra, rb, {"fit": E["fit"][ia], "assess": E["fit"][ib]}, r105, F, Fn)
            assert np.array_equal(res["clean"]["rows"], rb)
            tmp = part.with_name(part.stem + ".partial.npz")
            np.savez_compressed(tmp, proba=res["clean"]["proba"])
            tmp.replace(part)
            log(f"{name} inner seed {seed} fold {k} split {i}: {time.time() - t0:.0f}s")
        with np.load(part, allow_pickle=False) as z:
            P[ib] = z["proba"]
    assert np.isfinite(P).all()
    return offsets.logp_from_proba(P)


def claim(name, seed, k):
    try:
        (CACHE / f"stk_claim_{name}_{seed}_{k}").open("x").close()
        return True
    except FileExistsError:
        return False


def stage_work():
    check_a7_included()
    r105 = models.load_run105(HERE, WORK)
    D = S.inputs()
    D8 = R6.load_views(D)
    F, Fn = families.load_families(WORK, D.roi, D.has_noise)
    classes = D.classes
    for name, seed in QUEUE:
        fold = S.fold_sets(seed)
        for k in range(5):
            if seed != 42 and SEED42_ONLY.exists():
                continue
            if cpath(name, seed, k).exists() or not claim(name, seed, k):
                continue
            t0 = time.time()
            a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            arms.assert_fold_isolation(a, b, D.days, D.roi)
            assert (CACHE / f"est_{seed}_{k}.npz").exists(), "stage-2 estimates are reused, never refitted"
            E = S.get_estimates(D, seed, k, a, b)  # estimators keep the original x
            lp = inner_logp(name, D8, seed, k, a, E, r105, F, Fn)
            off, before, after = offsets.coordinate_ascent(lp, D.y[a], classes)
            log(f"{name} offsets seed {seed} fold {k}: inner macro-F1 {before:.4f} -> {after:.4f}; offsets {dict(zip(classes, off.round(1).tolist()))}")
            t1 = time.time()
            res = fit(name, D8, a, b, E, r105, F, Fn, noise_proba=True)
            meta = {"seconds_inner": t1 - t0, "seconds_outer": time.time() - t1, "kd": KD, "ebm_params": EBM,
                    "families": list(STACKS[name]), "n_terms": res["n_terms"], "n_pairs": res["n_pairs"], "pairs": res["pairs"],
                    "violations": res["violations"]}
            R5.save_a5(D, name, seed, k, res, off, before, after, meta)
            new, ref = arms.load_fold(cpath(name, seed, k)), arms.load_fold(CACHE / f"a5_A0_{seed}_{k}.npz")
            assert np.array_equal(new["rows"], ref["rows"]) and np.array_equal(new["rows_n"], ref["rows_n"])
            el = time.time() - t0
            log(f"{name} seed {seed} fold {k}: outer macro-F1 {metrics.macro_f1(D.y[b], ref['pred'], classes):.2f} (A0+A5) -> "
                f"{metrics.macro_f1(D.y[b], new['pred'], classes):.2f}, residual share {100 * new['share'].mean():.2f}% ({el:.0f}s)")
            try:
                (CACHE / "stk_note.flag").open("x").close()
            except FileExistsError:
                continue
            hours = 20 * el / 2 / 3600  # 4 stack-seeds x 5 folds at 2 processes
            if hours > MAX_HOURS:
                SEED42_ONLY.write_text("projection above budget\n", encoding="utf-8")
            note(f"step 2 started - {name} seed {seed} fold {k} done in {el:.0f}s (inner {t1 - t0:.0f}s); 20 folds at 2 processes "
                 f"about {hours:.1f} h - " + ("seed 42 only; seed 44 not run (budget)" if hours > MAX_HOURS else "remaining folds"))


# ------------------------------------------------------------------ report

def bal_accuracy(y, p, classes):
    y, p = np.asarray(y), np.asarray(p)
    return 100 * float(np.mean([(p[y == c] == c).mean() for c in classes]))


def scores(D, c):
    out = S.arm_scores(D, c, "A0")
    out["balanced_accuracy"] = bal_accuracy(D.y, c["pred"].astype(str), D.classes)
    return out


def ref_path(ref, seed, k):
    return CACHE / (f"A0_{seed}_{k}.npz" if ref == "A0" else f"a5_A0_{seed}_{k}.npz")


def pooled_ref(D, ref, seed):
    """Pooled reference predictions, checked against the stage CSV they were reported from."""
    c = arms.collect([arms.load_fold(ref_path(ref, seed, k)) for k in range(5)], len(D.y))
    csv = pd.read_csv(WORK / (f"oof_{seed}.csv" if ref == "A0" else f"oof_a5_{seed}.csv"), dtype=str, keep_default_na=False)
    col = REFS[ref]
    assert csv.ROI.tolist() == D.roi.tolist()
    assert (csv[col].to_numpy(str) == c["pred"].astype(str)).all() and (csv[col + "_noise03"].to_numpy(str) == c["pred_n"].astype(str)).all()
    return c


def verify_oof(D, seed):
    fj = io.read_json(HERE / "folds.json")
    df = pd.read_csv(WORK / f"oof_stack_{seed}.csv", dtype=str, keep_default_na=False)
    fo = np.array([fj["seeds"][str(seed)]["fold_of"][r] for r in df.ROI])
    return {"rows": int(len(df)), "reserved_rois": int(df.ROI.isin(D.reserved).sum()),
            "folds_equal_folds_json": bool((df.fold.astype(int).to_numpy() == fo).all())}


def stage_report():
    D = S.inputs()
    classes, n = D.classes, len(D.y)
    m6 = io.read_json(HERE / "metrics_a6.json")
    assert m6["adopted_configuration"]["IMG092"] == "IMG092+A6"
    run = {str(seed): [s for s in STACKS if R5.have(s, seed)] for seed in S.SEEDS}
    assert run["42"] == list(STACKS), "seed 42 must be complete for both stacks"
    if not SEED42_ONLY.exists():
        assert run["44"] == list(STACKS), "seed 44 is incomplete"
    out = {"status": "exploratory, not adopted (Addendum I)", "kd": KD, "ebm_params": EBM,
           "stacks": {k: {"families": list(v)} for k, v in STACKS.items()}, "a7_seed42_gain_pp": check_a7_included(),
           "stacks_run": run, "bootstrap": {"n_boot": 2000, "seed": 42}, "seeds": {}, "comparisons": {}, "s1_minus_s2": {},
           "image_gap": {}, "offsets": {}, "residual_share": {}, "rules": {}, "oof_check": {}}
    for seed in S.SEEDS:
        s = str(seed)
        if run[s] != list(STACKS):
            continue
        P = {ref: pooled_ref(D, ref, seed) for ref in REFS}
        P.update({name: R5.pooled_a5(name, seed, n) for name in STACKS})
        assert all((P[k]["fold"] == P["A0"]["fold"]).all() for k in P)
        img = pd.read_csv(WORK / f"oof_a6_{seed}.csv", dtype=str, keep_default_na=False)
        assert img.ROI.tolist() == D.roi.tolist()
        head = {"pred": img.IMG092_A6.to_numpy(str)}
        out["seeds"][s] = {k: scores(D, v) for k, v in P.items()}
        out["seeds"][s]["IMG092+A6"] = {"macro_f1": metrics.macro_f1(D.y, head["pred"], classes),
                                        "accuracy": metrics.accuracy(D.y, head["pred"]),
                                        "balanced_accuracy": bal_accuracy(D.y, head["pred"], classes)}
        out["comparisons"][s] = {name: {ref: S.paired(D, P[ref], P[name]) for ref in REFS} for name in STACKS}
        out["s1_minus_s2"][s] = S.paired(D, P["S2"], P["S1"])
        out["image_gap"][s] = {k: S.paired(D, P[k], head) for k in P}
        out["residual_share"][s] = {k: {"per_fold": [float(v["share"][v["fold"] == f].mean()) for f in range(5)],
                                        "mean": float(v["share"].mean())} for k, v in P.items()}
        out["offsets"][s] = {name: R5.fold_info(name, seed) for name in STACKS}
        for name in STACKS:
            for t in out["offsets"][s][name]:
                meta = arms.load_fold(cpath(name, seed, t["fold"]))["meta"]
                t.update({k: meta[k] for k in ("n_terms", "n_pairs", "violations")})
        df = {"ROI": D.roi, "day_group": D.days, "fold": P["A0"]["fold"], "class": D.y}
        for key, col in (("A0", "A0"), ("A0+A5", "A0_A5"), ("S1", "S1"), ("S2", "S2")):
            df[col], df[col + "_noise03"] = P[key]["pred"], P[key]["pred_n"]
        pd.DataFrame(df).to_csv(WORK / f"oof_stack_{seed}.csv", index=False)
        out["oof_check"][s] = verify_oof(D, seed)
    c44 = out["comparisons"].get("44")
    s42 = out["seeds"]["42"]
    for name in STACKS:
        out["rules"][name] = {}
        for ref in REFS:
            r, rise, share = R5.rules_for("A0", s42[ref], s42[name], out["comparisons"]["42"][name][ref],
                                          None if c44 is None else c44[name][ref])
            out["rules"][name][ref] = {"rules": r, "noise03_drop_rise_pp": rise, "residual_share_seed42": share,
                                       "failed": [k for k, v in r.items() if v is False]}
    log("stack oof verification", out["oof_check"])
    io.write_json(HERE / "metrics_stack.json", out)
    (HERE / "REPORT_STACK.md").write_text(report_text(io.read_json(HERE / "metrics_stack.json"), classes), encoding="utf-8")
    log("report_stack written (exploratory, nothing adopted)")


def report_text(m, classes):
    pc = lambda v: f"{100 * v:.2f}%"  # noqa: E731
    gap = lambda v: f"{v['diff_pp']:+.4f} ({v['lo']:.4f} to {v['hi']:.4f})"  # noqa: E731
    names = ("S1", "S2")
    seeds = list(m["seeds"])
    L = ["# Run 121 stage 9: stacks S1 and S2 (EXPLORATORY, NOT ADOPTED)", "",
         "**Exploratory measurement only (Addendum I).** Neither stack is adopted, neither enters the freeze, and none of these numbers "
         "belongs to v3. v3 remains the configuration the section 5 rule produced.", "",
         "| Name | Contents |", "|---|---|",
         "| S1, full stack | A0 + ring-wedge family (fixed, 20 columns, no interactions) + `outer_bags=16`, `interactions=10` + `x8` in the "
         "residual + 8 residual components + per-class offsets re-chosen on inner folds |",
         "| S2, noise-robust stack | S1 without the ring-wedge family |", "",
         f"A7 is in both stacks because its seed-42 gain over A0+A5 was {m['a7_seed42_gain_pp']:+.4f}. Scores are on pooled out-of-fold "
         "predictions of the 55-day pool (36,983 crops), 15 classes. Intervals are paired day-block bootstrap 95% intervals "
         f"({m['bootstrap']['n_boot']:,} resamples, seed {m['bootstrap']['seed']})."]
    for s in ("42", "44"):
        if s not in m["seeds"]:
            L += ["", f"**Seed {s}: not run (budget).**"]
    L += ["", "## Scores", "", "| Configuration | Seed | Macro-F1 | Accuracy | Balanced accuracy |", "|---|---|---|---|---|"]
    for s in seeds:
        for k in ("A0", "A0+A5", "S1", "S2", "IMG092+A6"):
            a = m["seeds"][s][k]
            L.append(f"| {k} | {s} | {a['macro_f1']:.4f} | {a['accuracy']:.4f} | {a['balanced_accuracy']:.4f} |")
    L += ["", "## Gains (macro-F1 points)", "", "| Stack | Reference | Seed | Gain (95% interval) | Fixes | Breaks | Net |",
          "|---|---|---|---|---|---|---|"]
    for name in names:
        for ref in REFS:
            for s in seeds:
                c = m["comparisons"][s][name][ref]
                L.append(f"| {name} | {ref} | {s} | {gap(c)} | {c['fixes']:,} | {c['breaks']:,} | {c['fixes'] - c['breaks']:+,} |")
    L += ["", "## S1 minus S2 (net contribution of ring-wedge in the stack)", "",
          "| Seed | Macro-F1 difference (95% interval) | Fixes | Breaks | noise03 drop S1 | noise03 drop S2 | Difference |",
          "|---|---|---|---|---|---|---|"]
    for s in seeds:
        c, a, b = m["s1_minus_s2"][s], m["seeds"][s]["S1"]["noise03"]["drop"], m["seeds"][s]["S2"]["noise03"]["drop"]
        L.append(f"| {s} | {gap(c)} | {c['fixes']:,} | {c['breaks']:,} | {a:.4f} | {b:.4f} | {a - b:+.4f} |")
    L += ["", "## noise03 drop", "", "| Stack | Seed | Drop | A0 drop | Rise over A0 | A0+A5 drop | Rise over A0+A5 |",
          "|---|---|---|---|---|---|---|"]
    for name in names:
        for s in seeds:
            d, a, b = (m["seeds"][s][k]["noise03"]["drop"] for k in (name, "A0", "A0+A5"))
            L.append(f"| {name} | {s} | {d:.4f} | {a:.4f} | {d - a:+.4f} | {b:.4f} | {d - b:+.4f} |")
    n_cov = m["seeds"]["42"]["A0"]["noise03"]["n_covered"]
    L += ["", f"The drop is clean minus noise03 macro-F1 on the {n_cov:,} training crops with a noise03 view. Estimated concepts and "
              "residual features stay clean under noise03 (run 105 harness); library and ring-wedge columns are re-measured on the noisy pixels."]
    L += ["", "## Mean residual decision share", "",
          "| Configuration | Seed | " + " | ".join(f"Fold {k}" for k in range(5)) + " | Mean |", "|---|---|" + "---|" * 6]
    for s in seeds:
        for k in ("A0", "A0+A5", "S1", "S2"):
            v = m["residual_share"][s][k]
            L.append(f"| {k} | {s} | " + " | ".join(pc(x) for x in v["per_fold"]) + f" | {pc(v['mean'])} |")
    L += ["", "## Section 5 rule outcomes (for information only; nothing is adopted)", "",
          "| Rule | " + " | ".join(f"{n} vs {r}" for n in names for r in REFS) + " |", "|---|" + "---|" * 4]
    for key in sorted(m["rules"]["S1"]["A0"]["rules"]):
        cells = []
        for n in names:
            for r in REFS:
                v = m["rules"][n][r]["rules"][key]
                cells.append("not run (budget)" if v is None else "pass" if v else "**fail**")
        L.append(f"| {key} | " + " | ".join(cells) + " |")
    L += ["", "## Gap to IMG092+A6 (image head minus the configuration; positive favours the image head)", "",
          "| Configuration | " + " | ".join(f"Seed {s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
    for k in ("A0", "A0+A5", "S1", "S2"):
        L.append(f"| {k} | " + " | ".join(gap(m["image_gap"][s][k]) for s in seeds) + " |")
    for s in seeds:
        L += ["", f"## Per-class F1, seed {s}", "", "| Class | A0 | A0+A5 | S1 | S2 | S1 - A0+A5 | S2 - A0+A5 |", "|---|---|---|---|---|---|---|"]
        for c in classes:
            v = {k: m["seeds"][s][k]["per_class_f1"][c] for k in ("A0", "A0+A5", "S1", "S2")}
            L.append(f"| {c} | {v['A0']:.4f} | {v['A0+A5']:.4f} | {v['S1']:.4f} | {v['S2']:.4f} | "
                     f"{v['S1'] - v['A0+A5']:+.4f} | {v['S2'] - v['A0+A5']:+.4f} |")
    for s in seeds:
        for n in names:
            o = m["offsets"][s][n]
            L += ["", f"## Offsets per fold, {n}, seed {s}", "", "| Class | " + " | ".join(f"Fold {k}" for k in range(5)) + " |",
                  "|---|" + "---|" * 5]
            for c in classes:
                L.append(f"| {c} | " + " | ".join(f"{t['offsets'][c]:+.1f}" for t in o) + " |")
            L += ["", "| Fold | Inner macro-F1 before | Inner after | Outer rows changed by the offsets | Pair terms | Non-monotone |",
                  "|---|---|---|---|---|---|"]
            for t in o:
                L.append(f"| {t['fold']} | {t['inner_before']:.4f} | {t['inner_after']:.4f} | {t['outer_rows_changed']:,} of {t['n_rows']:,} | "
                         f"{t['n_pairs']} | {t['violations']} |")
    L += ["", "## Limits", "",
          "- Exploratory: the components were chosen after seeing their single-arm results on these same folds, so the stack gains are "
          "optimistically biased.",
          "- Inner scores use the Addendum D approximation (fit-side estimates for inner assessment rows).",
          "- noise03 views exist only for training crops.",
          ("- Seed 44 is a different fold assignment, not a different fitting seed." if "44" in m["seeds"] else
           "- Seed 44 not run (budget): every number here is from one fold assignment, and rule 2 is not evaluated.")
          + " No multiplicity correction. No reserved crop was read."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "work":
        stage_work()
    elif st == "report":
        stage_report()
    else:
        raise SystemExit("unknown stage " + st)
