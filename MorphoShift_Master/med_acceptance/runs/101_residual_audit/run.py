"""Run 101 (exploratory, development-only): residual audit of the frozen LIB-R4. See AMENDMENT.md (4 December 2026).

  run.py dev      metrics 1, 2, 4 (localisation, sufficiency a) on Med development with the frozen models -> work/dev.json
  run.py ci       metric 3 (conditional information test + leakage probe) on the 42 training days -> work/ci.json
  run.py ci2      metric 3 under Addendum 1 (declared vs stabilised classifier, per fold) -> work/ci2.json
  run.py budget [tags]  metric 5 (k-PC budget curve) and sufficiency b on the training days -> work/budget.json (resumable)
  run.py merge    metrics.json from the three parts

No frozen model is refitted or overwritten; refits in `ci` and `budget` are diagnostic and live only in memory and work/.
"""

import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import devdata as dd  # noqa: E402

ev, prior = dd.ev, dd.prior
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
KS = (0, 1, 2, 4, 6, 8)


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(HERE / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def f1(y, p, classes):
    return round(100 * f1_score(y, p, labels=classes, average="macro", zero_division=0), 2)


def training(models):
    """Run 094 training cohort with the frozen run 096 library columns, estimates and (frozen) residual PCs."""
    pilots = load("pilots_101", ev.STEP3 / "pilots.py")
    r094 = pilots.r094
    d = r094.data()
    with np.load(r094.CACHE / "estimates.npz", allow_pickle=False) as z:
        E = {k: z[k] for k in z.files}
    b = models["bundle"]
    n1, L1 = pilots.load_library(d)
    Lraw = L1[:, [n1.index(c) for c in b["library_columns"]]]
    est = r094.inputs(d, E, None, "E", np.arange(len(d["roi"])), "assess")
    L = np.where(np.isnan(Lraw), b["library_fill_median"], Lraw)
    R = b["pca"].transform(d["x"] - b["ridge"].predict(np.column_stack((est, L))))
    return pilots, r094, d, est, Lraw, L, R


def folds(d):
    return list(GroupKFold(5).split(d["x"], d["label"], d["day"]))


def day_boot(values, days, draws=2000, seed=42):
    """Day-clustered bootstrap (multinomial day weights, as run 042) of a per-crop mean. Returns (lo, hi)."""
    g = sorted(set(days))
    idx = pd.Series(np.arange(len(g)), index=g).loc[days].to_numpy()
    s, n = np.bincount(idx, values, len(g)), np.bincount(idx, minlength=len(g))
    w = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), size=draws)
    return np.quantile((w @ s) / (w @ n), [.025, .975]).tolist()


# ---------------------------------------------------------------- dev: metrics 1, 2, 4

def stage_dev():
    models = ev.load_models()
    D = dd.development(models)
    b = models["bundle"]
    M, M0 = b["LIB_R4"], b["LIB_R0"]
    classes = list(M.classes_)
    y, days = D["y"], D["days"]
    cidx = pd.Series(np.arange(len(classes)), index=classes).loc[y].to_numpy()
    N = np.column_stack((D["est"], D["L"]))
    R = b["pca"].transform(D["x"] - b["ridge"].predict(N))
    X = np.column_stack((N, R))
    base = M.predict(X)
    assert (base == D["pred"]["LIB_R4"]).all()
    pilots, r094, d, est_tr, _, L_tr, R_tr = training(models)
    rmean = R_tr.mean(0)
    nres = R.shape[1]
    out = {"n": len(y), "days": int(len(set(days))), "gate_agreement_with_saved": D["agreement"],
           "training_pc_mean": np.round(rmean, 8).tolist()}

    # metric 1: residual share and decisive rates
    share = D["share"]
    T = M.eval_terms(X)
    extra = set(range(X.shape[1] - nres, X.shape[1]))
    rmask = np.array([any(f in extra for f in t) for t in M.term_features_])
    dec_wo = M.intercept_ + T[:, ~rmask].sum(1)
    pred_wo = np.asarray(classes)[dec_wo.argmax(1)]
    XR0 = X.copy()
    XR0[:, -nres:] = rmean
    pred_r0 = M.predict(XR0)
    q = np.quantile(share, [.05, .5, .95, .99])
    out["m1_residual_share"] = {
        "mean": round(float(share.mean()), 4), "p05": round(float(q[0]), 4), "p50": round(float(q[1]), 4),
        "p95": round(float(q[2]), 4), "p99": round(float(q[3]), 4), "max": round(float(share.max()), 4),
        "share_of_crops_above_10pct": round(float((share > .10).mean()), 4),
        "by_true_class": {c: round(float(share[y == c].mean()), 4) for c in classes},
        "by_predicted_class": {c: round(float(share[base == c].mean()), 4) for c in classes if (base == c).any()},
        "residual_terms": [M.term_names_[i] for i in np.flatnonzero(rmask)],
        "decisive_rate_terms_removed_pct": round(100 * float((pred_wo != base).mean()), 2),
        "decisive_rate_pcs_at_training_mean_pct": round(100 * float((pred_r0 != base).mean()), 2),
        "decisive_by_true_class_terms_removed_pct": {c: round(100 * float((pred_wo != base)[y == c].mean()), 2) for c in classes},
        "f1_terms_removed": f1(y, pred_wo, classes)}
    m1 = out["m1_residual_share"]
    out["m1_rule_minor_channel"] = bool(m1["mean"] <= .10 and m1["decisive_rate_terms_removed_pct"] <= 10
                                        and m1["decisive_rate_pcs_at_training_mean_pct"] <= 10)
    log("m1", {k: m1[k] for k in ("mean", "p95", "p99", "decisive_rate_terms_removed_pct",
                                  "decisive_rate_pcs_at_training_mean_pct")})

    # metric 2: intervention triplet
    rec16 = D["rec"][:, :16]
    cm = pd.DataFrame(d["rec"][:, :16]).groupby(d["label"]).mean().loc[classes].to_numpy()
    rng = np.random.default_rng(42)
    other = (cidx + 1 + rng.integers(0, len(classes) - 1, len(y))) % len(classes)
    assert (other != cidx).all()
    Xcp, Xcm, Xrm = X.copy(), X.copy(), X.copy()
    Xcp[:, :16] = rec16
    Xcm[:, :16] = cm[other]
    perm = np.random.default_rng(42).permutation(len(y))
    Xrm[:, -nres:] = R[perm]
    variants = {"C_plus": Xcp, "C_minus": Xcm, "R_minus": Xrm, "R0": XR0}
    preds = {k: M.predict(v) for k, v in variants.items()}
    assert (preds["C_plus"] == D["pred"]["LIB_R4_intervened"]).all()
    trip = {"base_f1": f1(y, base, classes), "base_accuracy": round(100 * float((base == y).mean()), 2)}
    for k, p in preds.items():
        trip[k] = {**ev.paired(y, p, base, days, classes), "f1": f1(y, p, classes),
                   "accuracy": round(100 * float((p == y).mean()), 2),
                   "accuracy_diff_pp": round(100 * float((p == y).mean() - (base == y).mean()), 2)}
    trip["C_plus_reproduces_096"] = {"run096_pp": 2.05, "here_pp": trip["C_plus"]["diff_pp"],
                                     "within_0.05": bool(abs(trip["C_plus"]["diff_pp"] - 2.05) <= .05)}
    trip["rule_named_inputs_signature"] = bool(trip["C_minus"]["diff_pp"] <= -20 and abs(trip["R_minus"]["diff_pp"]) <= 5)
    out["m2_triplet"] = trip
    log("m2", {k: (trip[k]["diff_pp"], trip[k]["lo_pp"], trip[k]["hi_pp"]) for k in variants})

    # intervention curve
    scale = np.subtract(*np.quantile(d["rec"][:, :16], [.75, .25], axis=0))
    unc = D["seeds"].std(0) / scale
    order_u = np.argsort(-unc, axis=1, kind="stable")
    order_r = np.argsort(np.random.default_rng(42).random(unc.shape), axis=1)
    curve = {}
    rows_i = np.arange(len(y))[:, None]
    for name, order in (("uncertainty", order_u), ("random", order_r)):
        pts = []
        for k in range(0, 17, 2):
            Xk = X.copy()
            if k:
                cols = order[:, :k]
                Xk[rows_i, cols] = rec16[rows_i, cols]
            pts.append(f1(y, M.predict(Xk), classes))
        ks = np.arange(0, 17, 2) / 16
        auc = float(np.trapezoid(pts, ks)) if hasattr(np, "trapezoid") else float(np.trapz(pts, ks))
        curve[name] = {"k": list(range(0, 17, 2)), "macro_f1": pts, "auc_f1_points": round(auc, 3),
                       "auc_gain_over_k0": round(auc - pts[0], 3)}
    curve["rule_uncertainty_ordering_informative"] = bool(curve["uncertainty"]["auc_f1_points"] > curve["random"]["auc_f1_points"])
    out["m2_intervention_curve"] = curve
    log("curve", curve["uncertainty"]["macro_f1"], curve["random"]["macro_f1"])

    # metric 4a: sufficiency on development (true PCs vs shuffled PCs, frozen model)
    out["m4_sufficiency_dev_frozen"] = {**ev.paired(y, base, preds["R_minus"], days, classes),
                                        "passes": None}
    out["m4_sufficiency_dev_frozen"]["passes"] = bool(out["m4_sufficiency_dev_frozen"]["lo_pp"] > 0)

    # metric 4b: localisation (single-concept intervention effects with and without the residual)
    def effects(model, Xb):
        pb = model.predict_proba(Xb)
        lp0 = np.log(np.clip(pb[np.arange(len(y)), cidx], 1e-12, None))
        f0 = f1(y, model.predict(Xb), classes)
        dlp, df = [], []
        for j in range(16):
            Xj = Xb.copy()
            Xj[:, j] = rec16[:, j]
            pj = model.predict_proba(Xj)
            dlp.append(float((np.log(np.clip(pj[np.arange(len(y)), cidx], 1e-12, None)) - lp0).mean()))
            df.append(round(f1(y, np.asarray(classes)[pj.argmax(1)], classes) - f0, 2))
        return np.array(dlp), np.array(df)
    assert list(M0.classes_) == classes
    e4, f4 = effects(M, X)
    e0, f0 = effects(M0, N)
    er, fr = effects(M, XR0)
    rho0, rhor = spearmanr(e4, e0).statistic, spearmanr(e4, er).statistic
    out["m4_localisation"] = {
        "operational_version": "per-concept single intervention effect, LIB-R4 vs LIB-R0 and vs LIB-R4 with PCs at mean",
        "concepts": D["schema"][:16],
        "dlogp_LIB_R4": np.round(e4, 4).tolist(), "dlogp_LIB_R0": np.round(e0, 4).tolist(),
        "dlogp_LIB_R4_pcs_at_mean": np.round(er, 4).tolist(),
        "df1_LIB_R4": f4.tolist(), "df1_LIB_R0": f0.tolist(), "df1_LIB_R4_pcs_at_mean": fr.tolist(),
        "spearman_dlogp_R4_vs_R0": round(float(rho0), 3), "spearman_dlogp_R4_vs_R4mean": round(float(rhor), 3),
        "spearman_df1_R4_vs_R0": round(float(spearmanr(f4, f0).statistic), 3),
        "mean_abs_diff_dlogp_R4_vs_R0": round(float(np.abs(e4 - e0).mean()), 4),
        "passes": bool(rho0 >= .7 and rhor >= .7)}
    log("localisation", out["m4_localisation"]["spearman_dlogp_R4_vs_R0"], out["m4_localisation"]["spearman_dlogp_R4_vs_R4mean"])
    ev.write_json(WORK / "dev.json", out)


# ---------------------------------------------------------------- ci: metric 3

def stage_ci():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    models = ev.load_models()
    pilots, r094, d, est, Lraw, L, R = training(models)
    y, days = d["label"], d["day"]
    F = folds(d)
    named = np.column_stack((est, L))
    names = list(d["schema"]) + list(models["bundle"]["library_columns"])
    assert named.shape[1] == 46 == len(names)
    classes = sorted(set(y))
    yi = pd.Series(np.arange(len(classes)), index=classes).loc[y].to_numpy()
    nll = {}
    for tag, Xf in (("named46", named), ("named_plus_residual50", np.column_stack((named, R)))):
        P = np.zeros((len(y), len(classes)))
        for k, (a, bb) in enumerate(F):
            m = HistGradientBoostingClassifier(random_state=42).fit(Xf[a], yi[a])
            P[np.ix_(bb, m.classes_)] = m.predict_proba(Xf[bb])
            log("ci", tag, "fold", k)
        nll[tag] = -np.log(np.clip(P[np.arange(len(y)), yi], 1e-15, None))
    diff = nll["named46"] - nll["named_plus_residual50"]
    lo, hi = day_boot(diff, days)
    out = {"n": len(y), "days": int(len(set(days))), "folds": "GroupKFold(5) over training days",
           "nll_named46": round(float(nll["named46"].mean()), 5),
           "nll_named_plus_residual50": round(float(nll["named_plus_residual50"].mean()), 5),
           "delta_nats_per_crop": round(float(diff.mean()), 5), "lo": round(lo, 5), "hi": round(hi, 5),
           "delta_bits_per_crop": round(float(diff.mean() / np.log(2)), 5)}
    out["rule_residual_carries_label_info"] = bool(lo > 0)
    log("ci", out)
    r2n, r2l = {}, {}
    for j, nm in enumerate(names):
        t = named[:, j]
        pn, pl = np.zeros(len(t)), np.zeros(len(t))
        for a, bb in F:
            pn[bb] = HistGradientBoostingRegressor(random_state=42).fit(R[a], t[a]).predict(R[bb])
            pl[bb] = LinearRegression().fit(R[a], t[a]).predict(R[bb])
        sst = ((t - t.mean()) ** 2).sum()
        r2n[nm] = round(float(1 - ((t - pn) ** 2).sum() / sst), 4) if sst > 0 else None
        r2l[nm] = round(float(1 - ((t - pl) ** 2).sum() / sst), 4) if sst > 0 else None
    vals = {k: v for k, v in r2n.items() if v is not None}
    out["leakage_probe"] = {"nonlinear_r2": r2n, "linear_r2": r2l, "max_nonlinear_r2": max(vals.values()),
                            "argmax": max(vals, key=vals.get),
                            "n_inputs_r2_ge_0.10": int(sum(v >= .10 for v in vals.values())),
                            "inputs_r2_ge_0.10": sorted([k for k, v in vals.items() if v >= .10], key=lambda k: -vals[k])}
    log("probe max", out["leakage_probe"]["max_nonlinear_r2"], out["leakage_probe"]["argmax"],
        out["leakage_probe"]["n_inputs_r2_ge_0.10"])
    ev.write_json(WORK / "ci.json", out)


# ---------------------------------------------------------------- ci2: metric 3, Addendum 1 (post hoc)

def stage_ci2():
    from sklearn.ensemble import HistGradientBoostingClassifier
    models = ev.load_models()
    pilots, r094, d, est, Lraw, L, R = training(models)
    y, days = d["label"], d["day"]
    F = folds(d)
    named = np.column_stack((est, L))
    classes = sorted(set(y))
    k = len(classes)
    yi = pd.Series(np.arange(k), index=classes).loc[y].to_numpy()
    prior_nll = []
    for a, b in F:
        pr = np.bincount(yi[a], minlength=k) + .5
        prior_nll.append(float(-np.log((pr / pr.sum())[yi[b]]).mean()))
    out = {"prior_only_nll_by_fold": np.round(prior_nll, 5).tolist()}
    for variant, kw in (("declared", {}), ("stabilised", {"learning_rate": .05, "l2_regularization": 1.0})):
        res, nll = {}, {}
        for tag, Xf in (("named46", named), ("named_plus_residual50", np.column_stack((named, R)))):
            loss, rows = np.zeros(len(y)), []
            for i, (a, b) in enumerate(F):
                m = HistGradientBoostingClassifier(random_state=42, **kw).fit(Xf[a], yi[a])
                P = np.zeros((len(b), k))
                P[:, m.classes_] = m.predict_proba(Xf[b])
                loss[b] = -np.log(np.clip(P[np.arange(len(b)), yi[b]], 1e-15, None))
                v = -np.asarray(m.validation_score_)
                rows.append({"nll": round(float(loss[b].mean()), 5), "accuracy": round(100 * float((P.argmax(1) == yi[b]).mean()), 2),
                             "n_iter": int(m.n_iter_), "val_loss_min": round(float(v.min()), 4),
                             "val_loss_final": round(float(v[-1]), 4),
                             "valid": bool(loss[b].mean() < prior_nll[i] and v[-1] <= 1.5 * v.min())})
                log("ci2", variant, tag, "fold", i, rows[-1])
                del m
                gc.collect()
            nll[tag], res[tag] = loss, rows
        diff = nll["named46"] - nll["named_plus_residual50"]
        lo, hi = day_boot(diff, days)
        valid = all(r["valid"] for rows in res.values() for r in rows)
        out[variant] = {"folds": res, "nll_named46": round(float(nll["named46"].mean()), 5),
                        "nll_named_plus_residual50": round(float(nll["named_plus_residual50"].mean()), 5),
                        "delta_nats_per_crop": round(float(diff.mean()), 5), "lo": round(lo, 5), "hi": round(hi, 5),
                        "delta_bits_per_crop": round(float(diff.mean() / np.log(2)), 5),
                        "delta_by_fold": [round(float(diff[b].mean()), 5) for _, b in F],
                        "all_folds_valid": bool(valid),
                        "rule_result": ("residual carries label information" if lo > 0 else "not shown") if valid else "inconclusive"}
        log("ci2", variant, {q: v for q, v in out[variant].items() if q != "folds"})
    ev.write_json(WORK / "ci2.json", out)


# ---------------------------------------------------------------- budget: metric 5 + sufficiency b

def stage_budget(only=()):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    models = ev.load_models()
    pilots, r094, d, est, Lraw, _, _ = training(models)
    y, days, classes = d["label"], d["day"], d["classes"]
    F = folds(d)
    lnames = list(models["bundle"]["library_columns"])
    configs = [(f"k{k}", k, False) for k in KS] + [("k4_shuffled_pcs", 4, True)]
    for tag, kd, shuffle in configs:
        path = WORK / f"budget_{tag}.npz"
        if path.exists() or (only and tag not in only):
            continue
        pred = np.empty(len(y), dtype=object)
        shares = np.full(len(y), np.nan)
        t0 = time.time()
        for k, (a, bb) in enumerate(F):
            Lk = pilots.filled(Lraw, a)
            Nf, Nb = np.column_stack((est[a], Lk[a])), np.column_stack((est[bb], Lk[bb]))
            if kd:
                reg = Ridge(alpha=1.0).fit(Nf, d["x"][a])
                pca = PCA(kd, random_state=42).fit(d["x"][a] - reg.predict(Nf))
                rf, rb = pca.transform(d["x"][a] - reg.predict(Nf)), pca.transform(d["x"][bb] - reg.predict(Nb))
                if shuffle:
                    rng = np.random.default_rng(42 + k)
                    rf, rb = rf[rng.permutation(len(rf))], rb[rng.permutation(len(rb))]
            else:
                rf, rb = np.zeros((len(a), 0)), np.zeros((len(bb), 0))
            names = list(d["schema"]) + lnames + [f"residual_{i}" for i in range(kd)]
            m = pilots.ebm(d, np.column_stack((d["rec"][a], Lk[a], rf)), y[a], names)
            Xb = np.column_stack((est[bb], Lk[bb], rb))
            pred[bb] = m.predict(Xb)
            if kd:
                c = np.abs(m.eval_terms(Xb))
                c = c.sum(axis=2) if c.ndim == 3 else c
                extra = set(range(Xb.shape[1] - kd, Xb.shape[1]))
                mask = np.array([any(f in extra for f in t) for t in m.term_features_])
                shares[bb] = c[:, mask].sum(1) / np.maximum(c.sum(1), 1e-12)
            log("budget", tag, "fold", k, f"{time.time() - t0:.0f}s")
            del m, Xb, Nf, Nb, Lk
            gc.collect()
        tmp = WORK / f"budget_{tag}.partial.npz"
        np.savez(tmp, pred=pred.astype(str), share=shares)
        os.replace(tmp, path)
        log("budget", tag, "macro-F1", f1(y, pred, classes))
    res = {}
    done = [c for c in configs if (WORK / f"budget_{c[0]}.npz").exists()]
    missing = [c[0] for c in configs if c not in done]
    if set(missing) - {"k6", "k8"}:
        log("budget: still missing", missing)
        return
    for tag, kd, _ in done:
        with np.load(WORK / f"budget_{tag}.npz", allow_pickle=False) as z:
            p, s = z["pred"].astype(object), z["share"]
        res[tag] = {"k": kd, "cv_macro_f1": f1(y, p, classes), "accuracy": round(100 * float((p == y).mean()), 2),
                    "mean_residual_share": round(float(np.nanmean(s)), 4) if kd else 0.0, "_pred": p}
    k4, sh = res["k4"]["_pred"], res["k4_shuffled_pcs"]["_pred"]
    suff = ev.paired(y, k4, sh, days, classes)
    for v in res.values():
        v.pop("_pred")
    out = {"dropped_points": missing,
           "folds": "GroupKFold(5) over the 42 training days; ridge+PCA refitted per fold; head on recorded inputs, "
                    "assessed on run 094 out-of-fold estimates", "curve": res,
           "sufficiency_cv_k4_vs_shuffled": {**suff, "passes": bool(suff["lo_pp"] > 0)}}
    log("budget", {k: (v["cv_macro_f1"], v["mean_residual_share"]) for k, v in res.items()}, "suff", suff)
    ev.write_json(WORK / "budget.json", out)


def merge():
    parts = {k: json.loads((WORK / f"{k}.json").read_text()) for k in ("dev", "ci", "budget")}
    dev, ci, bud = parts["dev"], parts["ci"], parts["budget"]
    metrics = {"run": "101_residual_audit", "status": "exploratory, development-only", "amendment": "AMENDMENT.md",
               "m1_residual_share": dev["m1_residual_share"], "m1_rule_minor_channel": dev["m1_rule_minor_channel"],
               "m2_triplet": dev["m2_triplet"], "m2_intervention_curve": dev["m2_intervention_curve"],
               "m3_conditional_information": ci, "m3_addendum1_post_hoc": json.loads((WORK / "ci2.json").read_text()),
               "m5_dropped_points": bud["dropped_points"],
               "m4_sufficiency": {"a_dev_frozen_true_vs_shuffled_pcs": dev["m4_sufficiency_dev_frozen"],
                                  "b_training_cv_k4_vs_shuffled_pcs": bud["sufficiency_cv_k4_vs_shuffled"],
                                  "operational_version": "closest implementable version of Espinosa Zarlenga 2026"},
               "m4_localisation": dev["m4_localisation"], "m5_budget_curve": bud["curve"],
               "development_gate": dev["gate_agreement_with_saved"], "training_pc_mean": dev["training_pc_mean"],
               "reserved_accessed": False}
    ev.write_json(HERE / "metrics.json", metrics)
    log("metrics.json written")


if __name__ == "__main__":
    stages = {"dev": stage_dev, "ci": stage_ci, "ci2": stage_ci2, "budget": stage_budget, "merge": merge}
    stages[sys.argv[1]](*([sys.argv[2:]] if sys.argv[2:] else []))
