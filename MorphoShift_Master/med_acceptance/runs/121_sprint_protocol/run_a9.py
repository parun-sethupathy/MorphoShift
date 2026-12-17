"""Run 121 stage 15: arm A9 (three pair specialists over A8). Protocol: AMENDMENT.md section 5 and Addendum K.

  run_a9.py work <seed>   take the next unclaimed outer fold of the seed until none is left; start at most 2 processes.
                          Per outer fold: A8 outer refit with noise03 probabilities (+ exact reproduction check), inner
                          specialists and the pair biases, outer specialists, clean and noise03 predictions.
                          Caches work/cache/a9_<seed>_<k>.npz, a9a8_<seed>_<k>.npz and a9in_<seed>_<k>_<split>.npz
  run_a9.py check42       futility check on seed 42 against A8 (rules 1, 3, 4, 5, 6) -> work/futility_a9_42.json
  run_a9.py report        work/oof_a9_<seed>.csv, metrics_a9.json, REPORT_A9.md

Residual value of a routed crop: max(A8's per-crop residual share, 1 if zeroing the specialist's residual terms flips its
decision); every other crop keeps A8's share; rule 6 reads the mean over crops, as before. Inner routing uses the cached
A8 inner probabilities plus the offsets of the same outer fold. Run with: prelock/.venv/Scripts/python.exe -I -B
run_a9.py <stage>. A8 caches, estimates and references are read only. Remove work/cache/a9_claim_* before a restart.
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
from morphoshift import arms, families, io, metrics, models, offsets, pairs  # noqa: E402

_spec = importlib.util.spec_from_file_location("run121_a8_a9", HERE / "run_a8.py")
A8 = importlib.util.module_from_spec(_spec)  # read only: cache paths, fit settings and scores of A8
_spec.loader.exec_module(A8)
R5, R6, S = A8.R5, A8.R6, A8.S

WORK, CACHE = A8.WORK, A8.CACHE
LOGFILE = HERE / "run_log_a9.txt"
BUDGET = 0.10
LABEL = "selected after seeing results"
REF, NEW = "A8", "A9"
PAIRS = pairs.PAIRS
SHORT = ("C. curvisetus vs Chaetoceros spp", "Leptocylindrus vs Proboscia/Rhizosolenia", "Centric diatoms vs Scrippsiella")
ADDENDUM_ERRORS = {"42": [704, 222, 132], "44": [760, 254, 104]}


def log(*a):
    io.log(*a, file=LOGFILE)


A8.log = log  # `A8.fit` logs through this module-level name; nothing may be appended to run_log_a8.txt

def cpath(seed, k):
    return CACHE / f"a9_{seed}_{k}.npz"


def a8path(seed, k):
    return A8.cpath("A0", seed, k)


def save_npz(path, **kw):
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, **kw)
    tmp.replace(path)


# ------------------------------------------------------------------ one fold

def refit_a8(D8, seed, k, a, b, E, r105, ref):
    """A8's outer fit with noise03 probabilities. The refit must reproduce the cached A8 predictions exactly."""
    part = CACHE / f"a9a8_{seed}_{k}.npz"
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
        io.write_json(WORK / f"checks_a9_{seed}_{k}.json", chk)
        log("A9 reproduction check", chk)
        bad = [v for v in ("clean", "noise03") if not chk[v]["rows_equal"] or chk[v]["pred_differences"]]
        if bad:
            raise SystemExit(f"BLOCKED: A8 refit does not reproduce the cached predictions, seed {seed} fold {k}: {chk}")
        save_npz(part, proba=res["clean"]["proba"], proba_n=res["noise03"]["proba"])
    with np.load(part, allow_pickle=False) as z:
        return z["proba"], z["proba_n"]


def specialists(D8, seed, k, tag, ra, rb, E, r105, routed):
    """Fit the three specialists on rows `ra` and score the routed rows of `rb`. `routed` = {view: pair index per row of the
    view}. Returns {view: (logit, residual contribution)} over the view's rows (0 where not routed) and the fit info."""
    arms.assert_fold_isolation(ra, rb, D8.days)
    lay, F, Nf, named = pairs.named_design(D8, ra, rb, E, r105)
    xh = arms.head_x(D8)
    out = {v: (np.zeros(len(named[v][0])), np.zeros(len(named[v][0]))) for v in routed}
    info = []
    for p, (na, nb) in enumerate(PAIRS):
        t0 = time.time()
        m = np.isin(D8.y[ra], (na, nb))
        labels = D8.y[ra][m]
        Xf, transform = pairs.pair_residual(F[m], Nf[m], xh[ra[m]])
        model = pairs.fit_specialist(D8.ref_ebm, Xf, labels, na, lay, r105, arms.r094().weights(labels))
        for v in routed:
            rows, N = named[v]
            sel = routed[v] == p
            logit, resid = pairs.specialist_scores(model, transform(N[sel], xh[rows[sel]]))
            out[v][0][sel], out[v][1][sel] = logit, resid
        info.append({"pair": p, "n_a": int((labels == na).sum()), "n_b": int((labels == nb).sum()), "n_terms": len(model.term_features_),
                     "n_interactions": sum(len(t) == 2 for t in model.term_features_), "monotone_terms": len(pairs.mono_terms(model, lay, r105, na)),
                     "violations": pairs.violations(model, lay, r105, na), "seconds": time.time() - t0})
        log(f"A9 specialist seed {seed} fold {k} {tag} pair {p}: n {len(labels)}, routed " +
            ", ".join(f"{v} {int((routed[v] == p).sum())}" for v in routed) + f" ({time.time() - t0:.0f}s)")
    return out, info


def inner_oof(D8, seed, k, a, E, r105, off):
    """Pooled inner out-of-fold A8 predictions, routing and specialist logits over the outer fitting rows (aligned with `a`)."""
    classes = np.array(D8.classes)
    base = np.full(len(a), "", dtype=object)
    routed = np.full(len(a), -9)
    logit = np.zeros(len(a))
    for i, (ia, ib) in enumerate(families.inner_splits(D8, a)):
        with np.load(CACHE / f"a8in_{seed}_{k}_{i}.npz", allow_pickle=False) as z:
            scores = offsets.logp_from_proba(z["proba"]) + off
        assert len(scores) == len(ib)
        base[ib] = classes[scores.argmax(1)]
        routed[ib] = pairs.route(scores, D8.classes)
        part = CACHE / f"a9in_{seed}_{k}_{i}.npz"
        if not part.exists():
            res, _ = specialists(D8, seed, k, f"inner {i}", a[ia], a[ib], {"fit": E["fit"][ia], "assess": E["fit"][ib]}, r105,
                                 {"clean": routed[ib]})
            save_npz(part, rows=a[ib], routed=routed[ib], logit=res["clean"][0])
        with np.load(part, allow_pickle=False) as z:
            assert np.array_equal(z["rows"], a[ib]) and np.array_equal(z["routed"], routed[ib])
            logit[ib] = z["logit"]
    assert (routed >= -1).all()
    return base.astype(str), routed, logit


def run_fold(D8, seed, k, a, b, E, r105):
    t0 = time.time()
    classes = D8.classes
    ref = arms.load_fold(a8path(seed, k))
    assert np.array_equal(ref["rows"], b)
    proba, proba_n = refit_a8(D8, seed, k, a, b, E, r105, ref)
    t_refit = time.time() - t0
    off = ref["offsets"]
    base_in, routed_in, logit_in = inner_oof(D8, seed, k, a, E, r105, off)
    bias, before, after = pairs.bias_ascent(D8.y[a], base_in, routed_in, logit_in, classes)
    log(f"A9 biases seed {seed} fold {k}: inner macro-F1 {before:.4f} -> {after:.4f}; biases {bias.round(1).tolist()}; "
        f"inner routed {[int((routed_in == p).sum()) for p in range(len(PAIRS))]}")
    scores = {"clean": offsets.logp_from_proba(proba) + off, "noise03": offsets.logp_from_proba(proba_n) + off}
    routed = {v: pairs.route(s, classes) for v, s in scores.items()}
    for v, key in (("clean", ""), ("noise03", "_n")):
        assert (np.array(classes)[scores[v].argmax(1)] == ref["pred" + key].astype(str)).all()
    res, info = specialists(D8, seed, k, "outer", a, b, E, r105, routed)
    out = {}
    for v, key in (("clean", ""), ("noise03", "_n")):
        r, (logit, resid) = routed[v], res[v]
        flip = pairs.flips(r, logit, resid, bias)
        out["rows" + key] = ref["rows" + key]
        out["base_pred" + key] = ref["pred" + key].astype(str)
        out["pred" + key] = pairs.decide(ref["pred" + key].astype(str), r, logit, bias)
        out["base_share" + key] = ref["share" + key]
        out["share" + key] = pairs.residual_value(ref["share" + key], r, flip)
        out["routed" + key], out["logit" + key], out["resid" + key], out["flip" + key] = r, logit, resid, flip
    # A8's probabilities with the pair's two entries exchanged where the specialist overrules, so that the arg-max is A9's
    P = ref["proba"].copy()
    for i in np.flatnonzero(out["pred"] != out["base_pred"]):
        x, y = classes.index(out["base_pred"][i]), classes.index(out["pred"][i])
        P[i, x], P[i, y] = P[i, y], P[i, x]
    meta = {"seed": seed, "fold": k, "biases": bias.tolist(), "inner_before": before, "inner_after": after,
            "inner_routed": [int((routed_in == p).sum()) for p in range(len(PAIRS))], "specialists": info,
            "seconds_refit": t_refit, "seconds": time.time() - t0}
    save_npz(cpath(seed, k), proba=P, meta=json.dumps(meta), **out)
    y = D8.y[b]
    log(f"A9 seed {seed} fold {k}: outer macro-F1 {metrics.macro_f1(y, out['base_pred'], classes):.2f} (A8) -> "
        f"{metrics.macro_f1(y, out['pred'], classes):.2f}, routed {int((routed['clean'] >= 0).sum())}, flips {int(out['flip'].sum())}, "
        f"residual share {100 * out['base_share'].mean():.2f}% -> {100 * out['share'].mean():.2f}% ({time.time() - t0:.0f}s)")


def claim(seed, k):
    try:
        (CACHE / f"a9_claim_{seed}_{k}").open("x").close()
        return True
    except FileExistsError:
        return False


def stage_work(seed):
    if seed != 42:
        assert io.read_json(WORK / "futility_a9_42.json")["run_seed44"], "futility stop: seed 44 is not run"
    r105 = models.load_run105(HERE, WORK)
    D = S.inputs()
    D8 = R6.load_views(D)
    fold = S.fold_sets(seed)
    for k in range(5):
        if cpath(seed, k).exists() or not claim(seed, k):
            continue
        a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        arms.assert_fold_isolation(a, b, D.days, D.roi)
        assert (CACHE / f"est_{seed}_{k}.npz").exists(), "stage-2 estimates are reused, never refitted"
        assert all((CACHE / f"a8in_{seed}_{k}_{i}.npz").exists() for i in range(3)), "A8 inner probabilities are reused"
        E = S.get_estimates(D, seed, k, a, b)
        run_fold(D8, seed, k, a, b, E, r105)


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


def pooled_a9(D, seed):
    """Pooled A9 arrays; `collect` plus the routing columns."""
    files = [arms.load_fold(cpath(seed, k)) for k in range(5)]
    c = arms.collect(files, len(D.y))
    for key, fill in (("routed", -1), ("flip", False), ("routed_n", -1), ("flip_n", False)):
        v = np.full(len(D.y), fill)
        for f in files:
            v[f["rows_n" if key.endswith("_n") else "rows"]] = f[key]
        c[key] = v
    return c


def stage_check42():
    D = S.inputs()
    ref, new = pooled_a8(D, 42), pooled_a9(D, 42)
    s_ref, s_new = A8.scores(D, ref), A8.scores(D, new)
    c = S.paired(D, ref, new)
    r, drop_rise, share = R5.rules_for("A0", s_ref, s_new, c)
    failed = [x for x in R5.FUTILITY_KEYS + ("6_residual_share_le_10pct",) if not r[x]]
    out = {"rules_seed42": r, "failed": failed, "run_seed44": not failed, "seed42_gain_pp": c["diff_pp"], "ci": [c["lo"], c["hi"]],
           "fixes": c["fixes"], "breaks": c["breaks"], "noise03_drop_rise_pp": drop_rise, "residual_share": share,
           "ref_macro_f1": s_ref["macro_f1"], "a9_macro_f1": s_new["macro_f1"]}
    io.write_json(WORK / "futility_a9_42.json", out)
    log("futility check A9 seed 42", out)


# ------------------------------------------------------------------ report

def pair_errors(y, pred, na, nb):
    return int(((y == na) & (pred == nb)).sum() + ((y == nb) & (pred == na)).sum())


def routing_info(D, ref, new):
    y, p0, p1 = D.y, ref["pred"].astype(str), new["pred"].astype(str)
    out = []
    for p, (na, nb) in enumerate(PAIRS):
        m = new["routed"] == p
        out.append({"pair": [na, nb], "errors_a8": pair_errors(y, p0, na, nb), "errors_a9": pair_errors(y, p1, na, nb),
                    "routed": int(m.sum()), "routed_noise03": int((new["routed_n"] == p).sum()),
                    "routed_true_in_pair": int((m & np.isin(y, (na, nb))).sum()), "changed": int((m & (p0 != p1)).sum()),
                    "fixes": int((m & (p0 != y) & (p1 == y)).sum()), "breaks": int((m & (p0 == y) & (p1 != y)).sum()),
                    "residual_flips": int((m & new["flip"]).sum())})
    return out


def share_info(ref, new):
    m = new["routed"] >= 0
    return {"a8_mean": float(ref["share"].mean()), "a9_mean": float(new["share"].mean()),
            "a8_per_fold": [float(ref["share"][ref["fold"] == k].mean()) for k in range(5)],
            "a9_per_fold": [float(new["share"][new["fold"] == k].mean()) for k in range(5)],
            "routed_rows": int(m.sum()), "flip_rows": int(new["flip"].sum()),
            "flip_fraction_of_routed": float(new["flip"][m].mean()) if m.any() else 0.0,
            "a8_mean_on_routed": float(ref["share"][m].mean()) if m.any() else 0.0}


def stage_report():
    D = S.inputs()
    classes, n = D.classes, len(D.y)
    fut = io.read_json(WORK / "futility_a9_42.json")
    seeds = [s for s in S.SEEDS if have(s)]
    assert seeds == ([42, 44] if fut["run_seed44"] else [42]), (seeds, "seeds scored differ from the futility check")
    checks = [io.read_json(WORK / f"checks_a9_{s}_{k}.json") for s in seeds for k in range(5)]
    out = {"pairs": [list(p) for p in PAIRS], "ebm_params": pairs.EBM, "pair_residual_components": pairs.KD, "residual_budget": BUDGET,
           "selection_label": LABEL, "reference": REF, "seeds_run": seeds, "bootstrap": {"n_boot": 2000, "seed": 42}, "futility_seed42": fut,
           "reproduction": {"folds": len(checks), "clean_pred_differences": sum(c["clean"]["pred_differences"] for c in checks),
                            "noise03_pred_differences": sum(c["noise03"]["pred_differences"] for c in checks),
                            "max_abs_share_diff": max(max(c["clean"]["max_abs_share_diff"], c["noise03"]["max_abs_share_diff"]) for c in checks),
                            "max_abs_proba_diff": max(c["clean"]["max_abs_proba_diff"] for c in checks)},
           "seeds": {}, "comparisons": {}, "residual_share": {}, "routing": {}, "folds": {}, "image_gap": {}, "oof_check": {}}
    fj = io.read_json(HERE / "folds.json")
    for seed in seeds:
        s = str(seed)
        P = {REF: pooled_a8(D, seed), NEW: pooled_a9(D, seed)}
        assert (P[REF]["fold"] == P[NEW]["fold"]).all()
        out["seeds"][s] = {k: A8.scores(D, v) for k, v in P.items()}
        for v in out["seeds"][s].values():
            del v["ece"]  # A9 has no calibrated probability on routed crops
        out["comparisons"][s] = S.paired(D, P[REF], P[NEW])
        out["residual_share"][s] = share_info(P[REF], P[NEW])
        out["routing"][s] = routing_info(D, P[REF], P[NEW])
        assert [r["errors_a8"] for r in out["routing"][s]] == ADDENDUM_ERRORS[s], "A8 pair errors differ from Addendum K"
        out["folds"][s] = []
        for k in range(5):
            f = arms.load_fold(cpath(seed, k))
            out["folds"][s].append({**f["meta"], "routed": [int((f["routed"] == p).sum()) for p in range(len(PAIRS))], "n_rows": int(len(f["rows"]))})
        img = A8.csv_pred(D, f"oof_a6_{seed}.csv", "IMG092_A6")
        out["image_gap"][s] = {k: S.paired(D, v, img) for k, v in P.items()}
        out["image_gap"][s]["IMG092+A6_macro_f1"] = metrics.macro_f1(D.y, img["pred"], classes)
        df = {"ROI": D.roi, "day_group": D.days, "fold": P[REF]["fold"], "class": D.y}
        for k, v in P.items():
            df[k], df[k + "_noise03"] = v["pred"], v["pred_n"]
        df["routed_pair"], df["residual_flip"] = P[NEW]["routed"], P[NEW]["flip"].astype(int)
        df["residual_value_A8"], df["residual_value_A9"] = P[REF]["share"], P[NEW]["share"]
        pd.DataFrame(df).to_csv(WORK / f"oof_a9_{seed}.csv", index=False)
        back = pd.read_csv(WORK / f"oof_a9_{seed}.csv", dtype={"ROI": str, "class": str, "A8": str, "A9": str})
        assert len(back) == n
        fo = np.array([fj["seeds"][s]["fold_of"][r] for r in back.ROI])
        out["oof_check"][s] = {"rows": int(len(back)), "reserved_rois": int(back.ROI.isin(D.reserved).sum()),
                               "folds_equal_folds_json": bool((back.fold.to_numpy() == fo).all()),
                               "macro_f1_from_csv": metrics.macro_f1(back["class"].to_numpy(str), back.A9.to_numpy(str), classes),
                               "residual_value_mean_from_csv": float(back.residual_value_A9.mean())}
        assert abs(out["oof_check"][s]["macro_f1_from_csv"] - out["seeds"][s][NEW]["macro_f1"]) < 1e-9
    s42 = out["seeds"]["42"]
    d = R5.head_decision("A0", s42, None, s42[REF], s42[NEW], out["comparisons"]["42"], out["comparisons"].get("44"))
    d["decision_reason"] = d["decision_reason"].replace("Addendum F", "Addendum K")
    out["decision"] = d
    out["adopted_configuration"] = NEW if d["passes"] else REF
    log("A9 oof verification", out["oof_check"])
    io.write_json(HERE / "metrics_a9.json", out)
    (HERE / "REPORT_A9.md").write_text(report_text(io.read_json(HERE / "metrics_a9.json"), classes), encoding="utf-8")
    log("report_a9 written; decision", d["decision"], d["decision_reason"])


def report_text(m, classes):
    pc = lambda v: f"{100 * v:.2f}%"  # noqa: E731
    gap = lambda v: f"{v['diff_pp']:+.4f} ({v['lo']:.4f} to {v['hi']:.4f})"  # noqa: E731
    d, seeds = m["decision"], list(m["seeds"])
    L = ["# Run 121 stage 15: arm A9 (pair specialists over A8)", "",
         f"**Decision:** A9 against A8: **{d['decision']}** ({d['decision_reason']}). Our model's configuration is "
         f"{m['adopted_configuration']}" + (f" (**{m['selection_label']}**)" if d["passes"] else "") + ".", "",
         f"**Post-hoc selection (Addendum K):** the three pairs were chosen by looking at A8's cross-validation errors on the same folds "
         f"that judge A9. If adopted, A9 is labelled **{m['selection_label']}**, and it would rest on cross-validation alone, since no "
         "external test remains.", "",
         "A9 = A8 + three binary EBM specialists (`outer_bags=16`, up to 10 interactions on A8's allowed group pairs). Each reads A8's named "
         f"inputs plus {m['pair_residual_components']} residual components of `x8` fitted on the pair's training crops. A crop is routed only "
         "if A8's top two classes after offsets are exactly the pair; it takes the first class if the specialist logit plus a bias c_ab is "
         "above 0. The biases are chosen on A8's inner folds.", "",
         "Scores are on pooled out-of-fold predictions of the 55-day pool (36,983 crops), 15 classes. Intervals are paired day-block "
         f"bootstrap 95% intervals ({m['bootstrap']['n_boot']:,} resamples, seed {m['bootstrap']['seed']}).", "",
         "## Rule outcomes (section 5, against A8)", "", "| Rule | Outcome |", "|---|---|"]
    for key, v in sorted(d["rules"].items()):
        L.append(f"| {key} | {'not run (seed 44 not run)' if v is None else 'pass' if v else '**fail**'} |")
    s44 = "not run (futility stop, Addendum K)" if not d["seed44_run"] else (
        f"{d['seed44_gain_pp']:+.4f} ({d['seed44_ci'][0]:.4f} to {d['seed44_ci'][1]:.4f})")
    L += ["", f"- Seed-42 gain: {d['seed42_gain_pp']:+.4f} (95% interval {d['seed42_ci'][0]:.4f} to {d['seed42_ci'][1]:.4f}).",
          f"- Seed-44 gain: {s44}.",
          f"- Fixes and breaks (seed 42): {d['fixes_seed42']:,} and {d['breaks_seed42']:,}.",
          f"- noise03 drop rise (seed 42): {d['noise03_drop_rise_pp']:+.4f} (limit +0.50).",
          f"- Residual decision share (seed 42): {pc(d['residual_share_seed42'])} (budget {pc(m['residual_budget'])}).",
          "", "## Scores", "", "| Configuration | Seed | Macro-F1 | Accuracy | Balanced accuracy |", "|---|---|---|---|---|"]
    for s in seeds:
        for k in (REF, NEW):
            a = m["seeds"][s][k]
            L.append(f"| {k} | {s} | {a['macro_f1']:.4f} | {a['accuracy']:.4f} | {a['balanced_accuracy']:.4f} |")
    L += ["", "| Seed | A9 gain (95% interval) | Fixes | Breaks | Net |", "|---|---|---|---|---|"]
    for s in seeds:
        c = m["comparisons"][s]
        L.append(f"| {s} | {gap(c)} | {c['fixes']:,} | {c['breaks']:,} | {c['fixes'] - c['breaks']:+,} |")
    L += ["", "## Per-class F1", "", "| Class | " + " | ".join(f"A8 ({s}) | A9 ({s}) | Change ({s})" for s in seeds) + " |",
          "|---|" + "---|" * (3 * len(seeds))]
    for c in classes:
        cells = []
        for s in seeds:
            a, b = (m["seeds"][s][k]["per_class_f1"][c] for k in (REF, NEW))
            cells.append(f"{a:.4f} | {b:.4f} | {b - a:+.4f}")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "Per-class F1 is for interpretation only; adoption follows the rule.", "", "## Pairs: errors and routed crops", "",
          "Errors are crops of one class of the pair predicted as the other, over all crops. Fixes and breaks are among routed crops.", "",
          "| Seed | Pair | A8 errors | A9 errors | Change | Routed | Routed, true class in pair | Changed | Fixes | Breaks | Residual flips |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in seeds:
        for name, r in zip(SHORT, m["routing"][s]):
            L.append(f"| {s} | {name} | {r['errors_a8']:,} | {r['errors_a9']:,} | {r['errors_a9'] - r['errors_a8']:+,} | {r['routed']:,} | "
                     f"{r['routed_true_in_pair']:,} | {r['changed']:,} | {r['fixes']:,} | {r['breaks']:,} | {r['residual_flips']:,} |")
    L += ["", "Routed crops under noise03 (training crops only): " + "; ".join(
        f"seed {s}: " + ", ".join(f"{r['routed_noise03']:,}" for r in m["routing"][s]) for s in seeds) + " (pair order as above).",
          "", "## Residual decision share", "",
          "| Seed | Configuration | " + " | ".join(f"Fold {k}" for k in range(5)) + " | Mean |", "|---|---|" + "---|" * 6]
    for s in seeds:
        v = m["residual_share"][s]
        for k, key in ((REF, "a8"), (NEW, "a9")):
            L.append(f"| {s} | {k} | " + " | ".join(pc(x) for x in v[key + "_per_fold"]) + f" | {pc(v[key + '_mean'])} |")
    L += [""] + [f"- Seed {s}: {m['residual_share'][s]['routed_rows']:,} routed crops, of which {m['residual_share'][s]['flip_rows']:,} "
                 f"({pc(m['residual_share'][s]['flip_fraction_of_routed'])}) flip when the specialist's residual terms are zeroed; A8's mean "
                 f"share on the routed crops is {pc(m['residual_share'][s]['a8_mean_on_routed'])}." for s in seeds]
    L += ["", "A8's per-crop value is a continuous share of absolute term contributions, not a yes/no indicator. A routed crop therefore "
              "takes the larger of that share and the flip indicator (0 or 1); every other crop keeps A8's share. The mean over crops is "
              "judged against the budget.",
          "", "## noise03 drop", "", "| Seed | A8 | A9 | Rise |", "|---|---|---|---|"]
    for s in seeds:
        a, b = (m["seeds"][s][k]["noise03"]["drop"] for k in (REF, NEW))
        L.append(f"| {s} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
    n_cov = m["seeds"]["42"][NEW]["noise03"]["n_covered"]
    L += ["", f"The drop is clean minus noise03 macro-F1 on the {n_cov:,} training crops with a noise03 view. Estimated concepts and "
              "residual features stay clean under noise03 (run 105 harness)."]
    L += ["", "## Gap to IMG092+A6 (image head minus the configuration; positive favours the image head)", "",
          "| Configuration | " + " | ".join(f"Seed {s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
    for k in (REF, NEW):
        L.append(f"| {k} | " + " | ".join(gap(m["image_gap"][s][k]) for s in seeds) + " |")
    L += ["", "IMG092+A6 macro-F1: " + ", ".join(f"seed {s} {m['image_gap'][s]['IMG092+A6_macro_f1']:.4f}" for s in seeds) + "."]
    for s in seeds:
        L += ["", f"## Biases and specialists per fold, seed {s}", "",
              "| Fold | " + " | ".join(f"c ({n})" for n in SHORT) + " | Inner macro-F1 before | Inner after | Routed | Interactions |",
              "|---|" + "---|" * 7]
        for f in m["folds"][s]:
            L.append(f"| {f['fold']} | " + " | ".join(f"{v:+.1f}" for v in f["biases"]) + f" | {f['inner_before']:.4f} | {f['inner_after']:.4f} | "
                     + ", ".join(f"{v:,}" for v in f["routed"]) + " | " + ", ".join(str(t["n_interactions"]) for t in f["specialists"]) + " |")
    r = m["reproduction"]
    L += ["", "## Reproduction check", "",
          f"A8 was refitted on {r['folds']} outer folds. Predictions that differ from the cached A8: {r['clean_pred_differences']} clean, "
          f"{r['noise03_pred_differences']} noise03.", "", "## Limits", "",
          f"- A9 is {m['selection_label']} if adopted (Addendum K). The seed-44 rule is only a partial check against this bias.",
          "- Only the first class's monotone declarations are applied to a specialist, because the binary logit is that class's score. "
          "In the first two pairs the second class declares the same direction on the same input, which cannot hold at the same time. The "
          "second class's other declarations (Solidity for Chaetoceros spp and for Scrippsiella) do not conflict but are not applied either.",
          "- Inner routing uses the A8 inner probabilities with the offsets that were chosen on those same inner scores.",
          "- Inner scores use the Addendum D approximation (fit-side estimates for inner assessment rows).",
          "- noise03 views exist only for training crops.",
          "- No multiplicity correction. No reserved crop was read.",
          ("- Seed 44 is a different fold assignment, not a different fitting seed." if d["seed44_run"] else
           "- Seed 44 not run (futility stop, Addendum K); rule 2 not evaluated.")]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "work":
        stage_work(int(sys.argv[2]))
    elif st == "check42":
        stage_check42()
    elif st == "report":
        stage_report()
    else:
        raise SystemExit("unknown stage " + st)
