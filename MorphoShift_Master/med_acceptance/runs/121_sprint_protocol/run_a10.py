"""Run 121 stage 16: arm A10 (per-day prior adaptation over A8). Protocol: AMENDMENT.md section 5 and Addendum L.

  run_a10.py check <seed>  pre-checks on the A8 caches -> work/checks_a10_<seed>.json; stops if one fails
  run_a10.py work <seed>   per outer fold: BCTS, alpha and offsets on the inner folds, then clean and noise03 predictions.
                           Seed 44 first refits A8 per fold for the noise03 probabilities (work/cache/a10a8_44_<k>.npz);
                           for seed 44 at most 2 processes. Caches work/cache/a10_<seed>_<k>.npz
  run_a10.py check42       futility check on seed 42 against A8 (rules 1, 3, 4, 5, 6) -> work/futility_a10_42.json
  run_a10.py report        work/oof_a10_<seed>.csv, metrics_a10.json, REPORT_A10.md

Residual share (rule 6): every crop keeps A8's value, since no EBM term changes. Run with:
prelock/.venv/Scripts/python.exe -I -B run_a10.py <stage>. A8 and A9 caches are read only. Remove work/cache/a10_claim_*
before a restart.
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
from morphoshift import arms, families, io, metrics, models, offsets, prior_shift  # noqa: E402

_spec = importlib.util.spec_from_file_location("run121_a8_a10", HERE / "run_a8.py")
A8 = importlib.util.module_from_spec(_spec)  # read only: cache paths, fit settings and scores of A8
_spec.loader.exec_module(A8)
R5, R6, S = A8.R5, A8.R6, A8.S

WORK, CACHE = A8.WORK, A8.CACHE
LOGFILE = HERE / "run_log_a10.txt"
BUDGET = 0.10
LABEL = "selected after seeing results"
REF, NEW, CAL = "A8", "A10", "A10_cal"
A8_PROBA = "proba_base"  # Addendum L correction (3c6d0e2): field of a8_<seed>_<k>.npz holding as A8's probabilities before the offsets


def log(*a):
    io.log(*a, file=LOGFILE)


A8.log = log  # `A8.fit` logs through this module-level name; nothing may be appended to run_log_a8.txt


def cpath(seed, k):
    return CACHE / f"a10_{seed}_{k}.npz"


def a8path(seed, k):
    return A8.cpath("A0", seed, k)


def save_npz(path, **kw):
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, **kw)
    tmp.replace(path)


def fold_rows(D, fold, k):
    a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    arms.assert_fold_isolation(a, b, D.days, D.roi)
    return a, b


def inner_logp(D, seed, k, a):
    """`run_a8.inner_logp` itself. All three parts must exist, so that it only reads and never fits."""
    assert all((CACHE / f"a8in_{seed}_{k}_{i}.npz").exists() for i in range(3)), "A8 inner probabilities are reused"
    return A8.inner_logp(D, seed, k, a, None, None)


# ------------------------------------------------------------------ pre-checks

def argmax_differences(classes, proba, off, pred):
    return int((np.array(classes)[offsets.apply(offsets.logp_from_proba(proba), off)] != pred.astype(str)).sum())


def inner_check(D, seed, k, a):
    seen = np.zeros(len(a), int)
    finite = True
    for i, (_, ib) in enumerate(families.inner_splits(D, a)):
        with np.load(CACHE / f"a8in_{seed}_{k}_{i}.npz", allow_pickle=False) as z:
            P = z["proba"]
        assert P.shape == (len(ib), len(D.classes))
        finite = finite and bool(np.isfinite(P).all())
        seen[ib] += 1
    return {"finite": finite, "positions": int(len(a)), "covered_once": bool((seen == 1).all())}


def stage_check(seed):
    D = S.inputs()
    fold = S.fold_sets(seed)
    out = {"seed": seed, "outer_field": A8_PROBA, "folds": []}
    failed = []
    for k in range(5):
        a, b = fold_rows(D, fold, k)
        ref = arms.load_fold(a8path(seed, k))
        assert np.array_equal(ref["rows"], b)
        c = {"fold": k, "pred_differences": argmax_differences(D.classes, ref[A8_PROBA], ref["offsets"], ref["pred"]),
             # for the record only: the same identity on the field that run_a5.save_a5 writes before the offsets
             "pred_differences_proba_base": argmax_differences(D.classes, ref["proba_base"], ref["offsets"], ref["pred"]),
             "pred_differences_proba_without_offsets": argmax_differences(D.classes, ref["proba"], 0.0, ref["pred"]),
             "inner": inner_check(D, seed, k, a)}
        if c["pred_differences"]:
            failed.append(f"fold {k}: pred != argmax(log {A8_PROBA} + offsets) on {c['pred_differences']} of {len(b)} rows")
        if not (c["inner"]["finite"] and c["inner"]["covered_once"]):
            failed.append(f"fold {k}: inner probabilities not finite or not covering every position")
        if seed == 42:
            with np.load(CACHE / f"a9a8_{seed}_{k}.npz", allow_pickle=False) as z:
                P, Pn = z["proba"], z["proba_n"]
            assert len(P) == len(b) and len(Pn) == len(ref["rows_n"])
            c["a9a8_max_abs_diff"] = float(np.abs(P - ref[A8_PROBA]).max())
            c["a9a8_max_abs_diff_proba_base"] = float(np.abs(P - ref["proba_base"]).max())
            c["a9a8_noise03_pred_differences"] = argmax_differences(D.classes, Pn, ref["offsets"], ref["pred_n"])
            if c["a9a8_max_abs_diff"] > 1e-6:
                failed.append(f"fold {k}: a9a8 proba differs from A8 {A8_PROBA} by up to {c['a9a8_max_abs_diff']:.4f}")
        out["folds"].append(c)
        log("A10 pre-check", seed, c)
    out["failed"], out["passed"] = failed, not failed
    io.write_json(WORK / f"checks_a10_{seed}.json", out)
    if failed:
        log(f"BLOCKED: A10 pre-checks fail for seed {seed}: " + "; ".join(failed))
        raise SystemExit(f"BLOCKED: A10 pre-checks fail for seed {seed}")
    log(f"A10 pre-checks pass, seed {seed}")


# ------------------------------------------------------------------ one fold

def refit_a8(D8, seed, k, a, b, E, r105, ref):
    """run_a9.refit_a8 with new file names: A8's outer fit with noise03 probabilities, which must reproduce A8 exactly."""
    part = CACHE / f"a10a8_{seed}_{k}.npz"
    if not part.exists():
        res = A8.fit(D8, a, b, E, r105, noise_proba=True)
        classes = np.array(D8.classes)
        chk = {"seed": seed, "fold": k, "n_rows": int(len(b))}
        for view, key in (("clean", ""), ("noise03", "_n")):
            r = res[view]
            pred = classes[offsets.apply(offsets.logp_from_proba(r["proba"]), ref["offsets"])]
            chk[view] = {"rows_equal": bool(np.array_equal(r["rows"], ref["rows" + key])),
                         "pred_differences": int((pred != ref["pred" + key].astype(str)).sum()),
                         "base_pred_differences": int((r["pred"].astype(str) != ref["base_pred" + key].astype(str)).sum()),
                         "max_abs_share_diff": float(np.abs(r["share"] - ref["share" + key]).max())}
        chk["clean"]["max_abs_proba_diff"] = float(np.abs(res["clean"]["proba"] - ref["proba_base"]).max())
        io.write_json(WORK / f"checks_a10_refit_{seed}_{k}.json", chk)
        log("A10 reproduction check", chk)
        if any(not chk[v]["rows_equal"] or chk[v]["pred_differences"] for v in ("clean", "noise03")):
            raise SystemExit(f"BLOCKED: A8 refit does not reproduce the cached predictions, seed {seed} fold {k}: {chk}")
        save_npz(part, proba=res["clean"]["proba"], proba_n=res["noise03"]["proba"])
    with np.load(part, allow_pickle=False) as z:
        return z["proba_n"]


def jalpha(alpha):
    return "inf" if np.isinf(alpha) else float(alpha)


def run_fold(D, seed, k, a, b, ref, proba_n):
    t0 = time.time()
    classes = np.array(D.classes)
    lp_in = inner_logp(D, seed, k, a)
    fit = prior_shift.fit_fold(lp_in, D.y[a], D.days[a], D.classes)
    cal = next(g for g in fit["grid"] if np.isinf(g["alpha"]))
    T, b_, pi_s = fit["T"], fit["b"], fit["pi_s"]
    out = {}
    views = (("", ref[A8_PROBA], ref["rows"]), ("_n", proba_n, ref["rows_n"]))
    for key, proba, rows in views:
        for tag, alpha, off in (("", fit["alpha"], fit["offsets"]), ("_cal", np.inf, cal["offsets"])):
            idx, prob, names, pi, iters = prior_shift.predict_batch(proba, D.days[rows], T, b_, pi_s, alpha, off)
            out["pred" + tag + key] = classes[idx].astype(str)
            if not tag and not key:
                out["proba"], out["day_names"], out["day_pi"], out["day_iters"] = prob.astype(np.float32), names.astype(str), pi, iters
            if tag and not key:
                out["proba_cal"] = prob.astype(np.float32)
        out["rows" + key], out["share" + key] = rows, ref["share" + key]
    meta = {"seed": seed, "fold": k, "T": T, "b": b_.tolist(), "pi_s": pi_s.tolist(), "alpha": jalpha(fit["alpha"]),
            "grid": [{"alpha": jalpha(g["alpha"]), "inner_before": g["inner_before"], "inner_after": g["inner_after"]} for g in fit["grid"]],
            "offsets": dict(zip(D.classes, fit["offsets"].tolist())), "offsets_cal": dict(zip(D.classes, cal["offsets"].tolist())),
            "nll_before": fit["nll_before"], "nll_after": fit["nll_after"], "max_em_iterations": int(out["day_iters"].max()),
            "n_rows": int(len(b)), "seconds": time.time() - t0}
    save_npz(cpath(seed, k), meta=json.dumps(meta), **out)
    y = D.y[b]
    log(f"A10 seed {seed} fold {k}: T {T:.3f}, alpha {meta['alpha']}; inner after offsets " +
        ", ".join(f"{g['alpha']}: {g['inner_after']:.4f}" for g in meta["grid"]) +
        f"; outer macro-F1 {metrics.macro_f1(y, ref['pred'].astype(str), D.classes):.2f} (A8) -> "
        f"{metrics.macro_f1(y, out['pred'], D.classes):.2f}, calibration only "
        f"{metrics.macro_f1(y, out['pred_cal'], D.classes):.2f} ({time.time() - t0:.0f}s)")


def claim(seed, k):
    try:
        (CACHE / f"a10_claim_{seed}_{k}").open("x").close()
        return True
    except FileExistsError:
        return False


def stage_work(seed):
    if seed != 42:
        assert io.read_json(WORK / "futility_a10_42.json")["run_seed44"], "futility stop: seed 44 is not run"
    assert io.read_json(WORK / f"checks_a10_{seed}.json")["passed"], "pre-checks first"
    D = S.inputs()
    fold = S.fold_sets(seed)
    if seed != 42:
        r105 = models.load_run105(HERE, WORK)
        D8 = R6.load_views(D)
    for k in range(5):
        if cpath(seed, k).exists() or not claim(seed, k):
            continue
        a, b = fold_rows(D, fold, k)
        ref = arms.load_fold(a8path(seed, k))
        assert np.array_equal(ref["rows"], b)
        if seed == 42:
            with np.load(CACHE / f"a9a8_{seed}_{k}.npz", allow_pickle=False) as z:
                proba_n = z["proba_n"]
        else:
            assert (CACHE / f"est_{seed}_{k}.npz").exists(), "stage-2 estimates are reused, never refitted"
            proba_n = refit_a8(D8, seed, k, a, b, S.get_estimates(D, seed, k, a, b), r105, ref)
        run_fold(D, seed, k, a, b, ref, proba_n)


# ------------------------------------------------------------------ rules

def have(seed):
    return all(cpath(seed, k).exists() for k in range(5))


def pooled_a8(D, seed):
    """Pooled A8 predictions, checked against the stage CSV they were reported from."""
    c = R5.pooled_a5("A0", seed, len(D.y))
    csv = pd.read_csv(WORK / f"oof_a8_{seed}.csv", dtype=str, keep_default_na=False)
    assert csv.ROI.tolist() == D.roi.tolist()
    assert (csv.A8.to_numpy(str) == c["pred"].astype(str)).all() and (csv.A8_noise03.to_numpy(str) == c["pred_n"].astype(str)).all()
    return c


def pooled_a10(D, seed, tag=""):
    """Pooled A10 arrays (`tag` "_cal" for the calibration-only variant)."""
    files = [arms.load_fold(cpath(seed, k)) for k in range(5)]
    if tag:
        files = [{**f, "pred": f["pred" + tag], "pred_n": f["pred" + tag + "_n"], "proba": f["proba" + tag]} for f in files]
    return arms.collect(files, len(D.y))


def stage_check42():
    D = S.inputs()
    ref, new = pooled_a8(D, 42), pooled_a10(D, 42)
    s_ref, s_new = A8.scores(D, ref), A8.scores(D, new)
    c = S.paired(D, ref, new)
    r, drop_rise, share = R5.rules_for("A0", s_ref, s_new, c)
    failed = [x for x in R5.FUTILITY_KEYS + ("6_residual_share_le_10pct",) if not r[x]]
    out = {"rules_seed42": r, "failed": failed, "run_seed44": not failed, "seed42_gain_pp": c["diff_pp"], "ci": [c["lo"], c["hi"]],
           "fixes": c["fixes"], "breaks": c["breaks"], "noise03_drop_rise_pp": drop_rise, "residual_share": share,
           "ref_macro_f1": s_ref["macro_f1"], "a10_macro_f1": s_new["macro_f1"]}
    io.write_json(WORK / "futility_a10_42.json", out)
    log("futility check A10 seed 42", out)


# ------------------------------------------------------------------ report

def prior_distance(D, files):
    """L1 distance of each outer test day's estimated prior, and of pi_s, from the day's true class mix. Labels are read
    here only, after prediction."""
    est, src = [], []
    for f in files:
        days, y = D.days[f["rows"]], D.y[f["rows"]]
        pi_s = np.array(f["meta"]["pi_s"])
        for name, pi in zip(f["day_names"].astype(str), f["day_pi"]):
            true = np.array([(y[days == name] == c).mean() for c in D.classes])
            est.append(float(np.abs(pi - true).sum()))
            src.append(float(np.abs(pi_s - true).sum()))
    return {"n_days": len(est), "estimated": {"mean": float(np.mean(est)), "median": float(np.median(est))},
            "pi_s": {"mean": float(np.mean(src)), "median": float(np.median(src))},
            "days_closer_than_pi_s": int(sum(e < s for e, s in zip(est, src)))}


def changes(y, p0, p1):
    return {"changed": int((p0 != p1).sum()), "fixes": int(((p0 != y) & (p1 == y)).sum()), "breaks": int(((p0 == y) & (p1 != y)).sum())}


def stage_report():
    D = S.inputs()
    classes, n = D.classes, len(D.y)
    fut = io.read_json(WORK / "futility_a10_42.json")
    seeds = [s for s in S.SEEDS if have(s)]
    assert seeds == ([42, 44] if fut["run_seed44"] else [42]), (seeds, "seeds scored differ from the futility check")
    out = {"alpha_grid": [jalpha(a) for a in prior_shift.ALPHAS], "outer_field": A8_PROBA, "residual_budget": BUDGET,
           "selection_label": LABEL, "reference": REF, "seeds_run": seeds, "bootstrap": {"n_boot": 2000, "seed": 42},
           "futility_seed42": fut, "pre_checks": {}, "reproduction": None, "seeds": {}, "comparisons": {}, "calibration_only": {},
           "crops_changed": {}, "folds": {}, "prior_l1": {}, "image_gap": {}, "oof_check": {}}
    if 44 in seeds:
        checks = [io.read_json(WORK / f"checks_a10_refit_44_{k}.json") for k in range(5)]
        out["reproduction"] = {"folds": len(checks), "clean_pred_differences": sum(c["clean"]["pred_differences"] for c in checks),
                               "noise03_pred_differences": sum(c["noise03"]["pred_differences"] for c in checks),
                               "max_abs_proba_diff": max(c["clean"]["max_abs_proba_diff"] for c in checks)}
    fj = io.read_json(HERE / "folds.json")
    for seed in seeds:
        s = str(seed)
        out["pre_checks"][s] = io.read_json(WORK / f"checks_a10_{seed}.json")
        P = {REF: pooled_a8(D, seed), NEW: pooled_a10(D, seed), CAL: pooled_a10(D, seed, "_cal")}
        assert all((P[REF]["fold"] == P[k]["fold"]).all() for k in P)
        assert np.array_equal(P[REF]["share"], P[NEW]["share"])
        out["seeds"][s] = {k: A8.scores(D, v) for k, v in P.items()}
        out["comparisons"][s] = S.paired(D, P[REF], P[NEW])
        out["calibration_only"][s] = {"cal_minus_a8": S.paired(D, P[REF], P[CAL]), "a10_minus_cal": S.paired(D, P[CAL], P[NEW])}
        out["crops_changed"][s] = {k: changes(D.y, P[REF]["pred"].astype(str), P[k]["pred"].astype(str)) for k in (NEW, CAL)}
        files = [arms.load_fold(cpath(seed, k)) for k in range(5)]
        out["folds"][s] = [f["meta"] for f in files]
        out["prior_l1"][s] = prior_distance(D, files)
        img = A8.csv_pred(D, f"oof_a6_{seed}.csv", "IMG092_A6")
        out["image_gap"][s] = {k: S.paired(D, v, img) for k, v in P.items()}
        out["image_gap"][s]["IMG092+A6_macro_f1"] = metrics.macro_f1(D.y, img["pred"], classes)
        df = {"ROI": D.roi, "day_group": D.days, "fold": P[REF]["fold"], "class": D.y}
        for k in (REF, NEW):
            df[k], df[k + "_noise03"] = P[k]["pred"], P[k]["pred_n"]
        df[CAL], df["residual_value"] = P[CAL]["pred"], P[NEW]["share"]
        path = WORK / f"oof_a10_{seed}.csv"
        pd.DataFrame(df).to_csv(path, index=False)
        back = pd.read_csv(path, dtype={"ROI": str, "class": str, "A8": str, "A10": str})
        assert len(back) == n
        fo = np.array([fj["seeds"][s]["fold_of"][r] for r in back.ROI])
        out["oof_check"][s] = {"rows": int(len(back)), "reserved_rois": int(back.ROI.isin(D.reserved).sum()),
                               "folds_equal_folds_json": bool((back.fold.to_numpy() == fo).all()),
                               "macro_f1_from_csv": metrics.macro_f1(back["class"].to_numpy(str), back.A10.to_numpy(str), classes)}
        assert abs(out["oof_check"][s]["macro_f1_from_csv"] - out["seeds"][s][NEW]["macro_f1"]) < 1e-9
    s42 = out["seeds"]["42"]
    d = R5.head_decision("A0", s42, None, s42[REF], s42[NEW], out["comparisons"]["42"], out["comparisons"].get("44"))
    d["decision_reason"] = d["decision_reason"].replace("Addendum F", "Addendum L")
    out["decision"] = d
    out["adopted_configuration"] = NEW if d["passes"] else REF
    log("A10 oof verification", out["oof_check"])
    io.write_json(HERE / "metrics_a10.json", out)
    (HERE / "REPORT_A10.md").write_text(report_text(io.read_json(HERE / "metrics_a10.json"), classes), encoding="utf-8")
    log("report_a10 written; decision", d["decision"], d["decision_reason"])


def report_text(m, classes):
    pc = lambda v: f"{100 * v:.2f}%"  # noqa: E731
    gap = lambda v: f"{v['diff_pp']:+.4f} ({v['lo']:.4f} to {v['hi']:.4f})"  # noqa: E731
    d, seeds, names = m["decision"], list(m["seeds"]), (REF, NEW, CAL)
    L = ["# Run 121 stage 16: arm A10 (per-day prior adaptation over A8)", "",
         f"**Decision:** A10 against A8: **{d['decision']}** ({d['decision_reason']}). Our model's configuration is "
         f"{m['adopted_configuration']}" + (f" (**{m['selection_label']}**)" if d["passes"] else "") + ".", "",
         "A10 = A8 + bias-corrected temperature scaling (BCTS) fitted on A8's inner out-of-fold probabilities + EM prior correction "
         "run separately on each test day's unlabelled crops + A5 offsets refitted on the adapted inner scores. The Dirichlet strength "
         "alpha is chosen per fold on the inner folds (`inf` = calibration only).", "",
         "**Transductive:** a crop's prediction depends on the other crops of the same day group, so deployment must classify a day's "
         "crops as one batch.", "",
         f"**Post-hoc design (Addendum L):** the arm was designed after seeing A9's outer-fold loss. If adopted, it is labelled "
         f"**{m['selection_label']}**, and it rests on cross-validation alone.", "",
         "Scores are on pooled out-of-fold predictions of the 55-day pool (36,983 crops), 15 classes. Intervals are paired day-block "
         f"bootstrap 95% intervals ({m['bootstrap']['n_boot']:,} resamples, seed {m['bootstrap']['seed']}).", "",
         "## Rule outcomes (section 5, against A8)", "", "| Rule | Outcome |", "|---|---|"]
    for key, v in sorted(d["rules"].items()):
        L.append(f"| {key} | {'not run (seed 44 not run)' if v is None else 'pass' if v else '**fail**'} |")
    s44 = "not run (futility stop, Addendum L)" if not d["seed44_run"] else (
        f"{d['seed44_gain_pp']:+.4f} ({d['seed44_ci'][0]:.4f} to {d['seed44_ci'][1]:.4f})")
    L += ["", f"- Seed-42 gain: {d['seed42_gain_pp']:+.4f} (95% interval {d['seed42_ci'][0]:.4f} to {d['seed42_ci'][1]:.4f}).",
          f"- Seed-44 gain: {s44}.",
          f"- Fixes and breaks (seed 42): {d['fixes_seed42']:,} and {d['breaks_seed42']:,}.",
          f"- noise03 drop rise (seed 42): {d['noise03_drop_rise_pp']:+.4f} (limit +0.50).",
          f"- Residual decision share (seed 42): {pc(d['residual_share_seed42'])} (budget {pc(m['residual_budget'])}); every crop keeps "
          "A8's value, since no EBM term changes.",
          "", "## Scores", "", "| Configuration | Seed | Macro-F1 | Accuracy | Balanced accuracy | ECE |", "|---|---|---|---|---|---|"]
    for s in seeds:
        for k in names:
            a = m["seeds"][s][k]
            L.append(f"| {k} | {s} | {a['macro_f1']:.4f} | {a['accuracy']:.4f} | {a['balanced_accuracy']:.4f} | {a['ece']:.4f} |")
    L += ["", "ECE is that of the probabilities after the offsets.", "",
          "## Gains and crops changed", "", "| Comparison | Seed | Gain (95% interval) | Crops changed | Fixes | Breaks |",
          "|---|---|---|---|---|---|"]
    for s in seeds:
        for label, c, k in (("A10 vs A8", m["comparisons"][s], NEW), ("Calibration only vs A8", m["calibration_only"][s]["cal_minus_a8"], CAL)):
            x = m["crops_changed"][s][k]
            L.append(f"| {label} | {s} | {gap(c)} | {x['changed']:,} | {x['fixes']:,} | {x['breaks']:,} |")
    L += ["", "A10 minus the calibration-only variant (the share of the change due to the per-day adaptation): " +
          "; ".join(f"seed {s} {gap(m['calibration_only'][s]['a10_minus_cal'])}" for s in seeds) + ".",
          "", "## Per-class F1", "",
          "| Class | " + " | ".join(f"A8 ({s}) | A10 ({s}) | Change ({s}) | Calibration only ({s})" for s in seeds) + " |",
          "|---|" + "---|" * (4 * len(seeds))]
    for c in classes:
        cells = []
        for s in seeds:
            a, b, e = (m["seeds"][s][k]["per_class_f1"][c] for k in names)
            cells.append(f"{a:.4f} | {b:.4f} | {b - a:+.4f} | {e:.4f}")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "Per-class F1 is for interpretation only; adoption follows the rule."]
    for s in seeds:
        L += ["", f"## Calibration and alpha per fold, seed {s}", "", "Inner macro-F1 after offsets for each alpha:", "",
              "| Fold | T | NLL before | NLL after | Chosen alpha | " + " | ".join(f"alpha {a}" for a in m["alpha_grid"]) + " |",
              "|---|" + "---|" * (4 + len(m["alpha_grid"]))]
        for f in m["folds"][s]:
            L.append(f"| {f['fold']} | {f['T']:.4f} | {f['nll_before']:.4f} | {f['nll_after']:.4f} | {f['alpha']} | "
                     + " | ".join(f"{g['inner_after']:.4f}" for g in f["grid"]) + " |")
    L += ["", "## noise03 drop", "", "| Seed | A8 | A10 | Rise | Calibration only |", "|---|---|---|---|---|"]
    for s in seeds:
        a, b, e = (m["seeds"][s][k]["noise03"]["drop"] for k in names)
        L.append(f"| {s} | {a:.4f} | {b:.4f} | {b - a:+.4f} | {e:.4f} |")
    n_cov = m["seeds"]["42"][NEW]["noise03"]["n_covered"]
    L += ["", f"The drop is clean minus noise03 macro-F1 on the {n_cov:,} training crops with a noise03 view. Calibration, alpha and "
              "offsets come from the clean inner folds; EM runs per day on that day's noise03 rows."]
    L += ["", "## Estimated day priors", "", "L1 distance from each day's true class mix (labels are used for this distance only, "
          "after prediction):", "", "| Seed | Days | Estimated prior, mean | median | pi_s, mean | median | Days closer than pi_s |",
          "|---|---|---|---|---|---|---|"]
    for s in seeds:
        v = m["prior_l1"][s]
        L.append(f"| {s} | {v['n_days']} | {v['estimated']['mean']:.4f} | {v['estimated']['median']:.4f} | {v['pi_s']['mean']:.4f} | "
                 f"{v['pi_s']['median']:.4f} | {v['days_closer_than_pi_s']} |")
    L += ["", "## Gap to IMG092+A6 (image head minus the configuration; positive favours the image head)", "",
          "| Configuration | " + " | ".join(f"Seed {s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
    for k in names:
        L.append(f"| {k} | " + " | ".join(gap(m["image_gap"][s][k]) for s in seeds) + " |")
    L += ["", "IMG092+A6 macro-F1: " + ", ".join(f"seed {s} {m['image_gap'][s]['IMG092+A6_macro_f1']:.4f}" for s in seeds) + "."]
    r = m["reproduction"]
    if r:
        L += ["", "## Reproduction check", "",
              f"A8 was refitted on the {r['folds']} seed-44 outer folds for the noise03 probabilities. Predictions that differ from the "
              f"cached A8: {r['clean_pred_differences']} clean, {r['noise03_pred_differences']} noise03."]
    L += ["", "## Limits", "",
          "- Transductive within a day: predictions need the whole day's crops.",
          f"- A10 is {m['selection_label']} if adopted (Addendum L). The seed-44 rule is only a partial check against this bias.",
          "- The inner score is optimistic in the same way for every alpha, since calibration and offsets are fitted on it.",
          "- noise03 views exist only for training crops, so under noise03 a day's EM sees only those crops.",
          "- No multiplicity correction. No reserved crop was read.",
          ("- Seed 44 is a different fold assignment, not a different fitting seed." if d["seed44_run"] else
           "- Seed 44 not run (futility stop, Addendum L); rule 2 not evaluated.")]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "check":
        stage_check(int(sys.argv[2]))
    elif st == "work":
        stage_work(int(sys.argv[2]))
    elif st == "check42":
        stage_check42()
    elif st == "report":
        stage_report()
    else:
        raise SystemExit("unknown stage " + st)
