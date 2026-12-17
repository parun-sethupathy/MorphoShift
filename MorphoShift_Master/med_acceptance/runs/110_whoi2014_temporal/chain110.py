"""Run 110 chain: features (training pool, then 2014 test) -> fits -> one scoring pass -> metrics.json.
Resumable from files in work/. Models and arrays loaded here were written by this run (trusted, local)."""

import copy
import json
import time

import joblib
import numpy as np
import pandas as pd

import importlib.util
import sys
from pathlib import Path

_s = importlib.util.spec_from_file_location("run110", Path(__file__).resolve().parent / "run.py")
R = importlib.util.module_from_spec(_s)  # not named `run`: earlier run folders do `from run import ...`
sys.modules["run110"] = R
_s.loader.exec_module(R)


def feats(rows, name, ev, Image, ImageFilter, Swin, thr, cols):
    folder = R.WORK / name
    n = len(rows)
    nch = -(-n // R.CHUNK)
    if all((folder / f"chunk_{c:04d}.npz").exists() for c in range(nch)):
        return R.load_features(rows, folder)
    return R.features(rows, folder, ev, Image, ImageFilter, Swin, thr, cols)


def stage_fit(ev, models, schema, tr, te, ftr, fte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    r5 = R.r105()
    (R.WORK / "models").mkdir(exist_ok=True)
    classes = R.jread(R.WORK / "cohort_stats.json")["eligible_classes"]
    ok_tr, ok_te = ~ftr["failed"], ~fte["failed"]
    R.log("failed dropped: train", int((~ok_tr).sum()), "test", int((~ok_te).sum()))
    tr, te = tr[ok_tr].reset_index(drop=True), te[ok_te].reset_index(drop=True)
    ftr = {k: v[ok_tr] for k, v in ftr.items()}
    fte = {k: v[ok_te] for k, v in fte.items()}
    y = tr.folder.to_numpy()
    assert sorted(set(y)) == sorted(classes), "training pool lost a class"
    est_tr = ev.prior.forecast(models["ensemble"], ftr["x"], ftr["direct"])
    est_te = ev.prior.forecast(models["ensemble"], fte["x"], fte["direct"])
    cols = R.lib_columns(ev)
    ref = models["bundle"]["LIB_R4"]  # frozen EBM settings, cloned unfitted
    out_file = R.WORK / "preds.npz"
    if out_file.exists():
        return tr, te, fte, classes
    preds, probas, extra = {}, {}, {}
    for kind, tag, restrict in (("v2", "V2", True), ("r4", "R4", False), ("lib_d", "LIB_D", True)):
        t0 = time.time()
        Xtr, Xte, names, g, aux = R.build_inputs(kind, est_tr, ftr["L"], ftr["x"], est_te, fte["L"], fte["x"], schema, cols, r5)
        m = R.fit_ebm(ref, Xtr, y, names, g, r5, restrict)
        r5.check_binning(m, Xtr)
        assert list(m.classes_) == sorted(classes)
        joblib.dump({"model": m, "names": names, "aux": aux}, R.WORK / "models" / f"{tag}.joblib", compress=3)
        probas[tag] = m.predict_proba(Xte)
        preds[tag] = np.asarray(m.predict(Xte), dtype=str)
        c = []
        for s in range(0, len(Xte), 2000):
            a = np.abs(m.eval_terms(Xte[s:s + 2000]))
            a = a.sum(axis=2) if a.ndim == 3 else a
            c.append(a)
        a = np.concatenate(c)
        res = set(range(len(names) - R.KD, len(names)))
        mask = np.array([any(f in res for f in t) for t in m.term_features_])
        extra[f"share_{tag}"] = a[:, mask].sum(1) / np.maximum(a.sum(1), 1e-12)
        extra[f"terms_{tag}"] = np.array([len(m.term_features_)])
        R.log(f"fit {tag} done in {time.time() - t0:.0f}s; terms {len(m.term_features_)}; names {len(names)}")
        if tag == "V2":
            m2, applied = R.monotonize_whoi(m, names)
            probas["V2_G1"] = m2.predict_proba(Xte)
            preds["V2_G1"] = np.asarray(m2.predict(Xte), dtype=str)
            extra["g1_applied"] = np.array(json.dumps(applied))
            R.log("G1 variant applied", applied)
    t0 = time.time()
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42))
    lr.fit(ftr["x"], y)
    assert list(lr.classes_) == sorted(classes)
    joblib.dump(lr, R.WORK / "models" / "IMG.joblib", compress=3)
    probas["IMG"], preds["IMG"] = lr.predict_proba(fte["x"]), np.asarray(lr.predict(fte["x"]), dtype=str)
    R.log(f"fit IMG done in {time.time() - t0:.0f}s")
    np.savez(R.WORK / "preds.partial.npz", **{f"pred_{k}": v for k, v in preds.items()},
             **{f"proba_{k}": v.astype(np.float32) for k, v in probas.items()}, **extra)
    import os
    os.replace(R.WORK / "preds.partial.npz", out_file)
    return tr, te, fte, classes


# ---------------------------------------------------------------- scoring

def vec_stats(y_i, p_i, b_i, nb, C):
    tp, tr, pr = np.zeros((nb, C)), np.zeros((nb, C)), np.zeros((nb, C))
    np.add.at(tr, (b_i, y_i), 1)
    np.add.at(pr, (b_i, p_i), 1)
    m = y_i == p_i
    np.add.at(tp, (b_i[m], y_i[m]), 1)
    return tp, tr, pr


def dvals(tp, tr, pr):
    """Rows = units (days). D1: classes with a true or predicted image; D2: classes with a true image; D3: all classes."""
    den = tr + pr
    f1 = np.divide(2 * tp, den, out=np.zeros_like(den), where=den > 0)
    d1 = (f1 * (den > 0)).sum(1) / np.maximum((den > 0).sum(1), 1)
    d2 = (f1 * (tr > 0)).sum(1) / np.maximum((tr > 0).sum(1), 1)
    return d1, d2, f1.mean(1)


def pooled(tp, tr, pr):
    den = tr + pr
    f1 = np.divide(2 * tp, den, out=np.zeros_like(den), where=den > 0)
    return f1.mean(-1)


def day_arrays(S, day_of_bin, nd):
    out = []
    for a in S:
        d = np.zeros((nd, a.shape[1]))
        np.add.at(d, day_of_bin, a)
        out.append(d)
    return out


def point(S, day_of_bin, nd):
    tp, tr, pr = day_arrays(S, day_of_bin, nd)
    d1, d2, d3 = dvals(tp, tr, pr)
    T, Tr, P = tp.sum(0, keepdims=True), tr.sum(0, keepdims=True), pr.sum(0, keepdims=True)
    bc_day = np.abs(pr - tr).sum(1) / np.maximum((pr + tr).sum(1), 1)
    return {"D1": float(d1.mean()), "D2": float(d2.mean()), "D3": float(d3.mean()),
            "pooled_macro_f1": float(pooled(T, Tr, P)[0]), "accuracy": float(T.sum() / Tr.sum()),
            "bray_curtis_mean_day": float(bc_day.mean()), "bray_curtis_pooled": float(np.abs(P - Tr).sum() / (P + Tr).sum()),
            "per_day_D1": d1.tolist()}


def stats_for_draw(day_stats, counts):
    """day_stats: (tp,tr,pr) per day arrays; counts: draws x nd resampling counts."""
    tp, tr, pr = day_stats
    d1, d2, d3 = dvals(tp, tr, pr)
    n = counts.sum(1)
    T, Tr, P = counts @ tp, counts @ tr, counts @ pr
    return {"D1": counts @ d1 / n, "D2": counts @ d2 / n, "D3": counts @ d3 / n, "pooled_macro_f1": pooled(T, Tr, P),
            "accuracy": T.sum(1) / Tr.sum(1)}


def day_bootstrap(Sm, a, b, day_of_bin, nd, draws=2000, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nd, size=(draws, nd))
    counts = np.stack([np.bincount(r, minlength=nd) for r in idx]).astype(float)
    A = stats_for_draw(day_arrays(Sm[a], day_of_bin, nd), counts)
    B = stats_for_draw(day_arrays(Sm[b], day_of_bin, nd), counts) if b else None
    out = {}
    for k in A:
        v = A[k] - (B[k] if B else 0)
        out[k] = [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    return out


def bin_bootstrap(Sm, a, b, day_of_bin, nd, draws=1000, seed=43):
    """Two stage: resample days, then bins inside each drawn day (D1/D2/D3 and pooled macro-F1 differences)."""
    rng = np.random.default_rng(seed)
    bins_of_day = [np.flatnonzero(day_of_bin == d) for d in range(nd)]
    res = {k: [] for k in ("D1", "D2", "D3", "pooled_macro_f1")}
    for _ in range(draws):
        days = rng.integers(0, nd, nd)
        rows = []
        for d in days:
            bb = bins_of_day[d]
            rows.append(rng.choice(bb, size=len(bb), replace=True))
        vals = {}
        for key in (a, b):
            if key is None:
                continue
            tp, tr, pr = Sm[key]
            T = np.stack([tp[r].sum(0) for r in rows])
            Tr = np.stack([tr[r].sum(0) for r in rows])
            P = np.stack([pr[r].sum(0) for r in rows])
            d1, d2, d3 = dvals(T, Tr, P)
            vals[key] = (d1.mean(), d2.mean(), d3.mean(), float(pooled(T.sum(0, keepdims=True), Tr.sum(0, keepdims=True), P.sum(0, keepdims=True))[0]))
        for i, k in enumerate(res):
            res[k].append(vals[a][i] - (vals[b][i] if b else 0))
    return {k: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] for k, v in res.items()}


def score(ev, te, fte, classes):
    R.log("=== scoring ===")
    P = np.load(R.WORK / "preds.npz", allow_pickle=False)
    models = [k[5:] for k in P.files if k.startswith("pred_")]
    C = len(classes)
    cidx = {c: i for i, c in enumerate(classes)}
    scored = te.folder.isin(classes).to_numpy()
    te = te.copy()
    te["instrument"] = te["bin"].str.split("_").str[0]
    te["daynum"] = te["day"].astype(int)
    sc = te[scored].reset_index(drop=True)
    y = sc.folder.to_numpy()
    y_i = np.array([cidx[c] for c in y])
    bins = sorted(set(sc["bin"]))
    bidx = {b: i for i, b in enumerate(bins)}
    b_i = sc["bin"].map(bidx).to_numpy()
    days = sorted(set(sc.daynum))
    didx = {d: i for i, d in enumerate(days)}
    bin_day = np.zeros(len(bins), int)
    for b, d in zip(sc["bin"], sc.daynum):
        bin_day[bidx[b]] = didx[d]
    nd = len(days)
    bin_inst = np.array([b.split("_")[0] for b in bins])
    P_idx = {k: np.array([cidx[c] for c in P[f"pred_{k}"][scored]]) for k in models}
    proba = {k: P[f"proba_{k}"][scored].astype(np.float64) for k in models}
    Sm = {k: vec_stats(y_i, P_idx[k], b_i, len(bins), C) for k in models}
    metrics = {"n_scored": int(scored.sum()), "n_test_plankton_after_dedup": int(len(te)), "days": nd, "bins": len(bins),
               "classes_scored": {c: int((y == c).sum()) for c in classes}, "scored_by_instrument": sc.instrument.value_counts().to_dict(),
               "models": {}, "comparisons": {}, "published_context": {"RF_229": {"accuracy": 90.8, "daily_f1": .27},
                                                                      "CNN_P": {"accuracy": 92.8, "daily_f1": .36},
                                                                      "CNN_FT": {"accuracy": 93.8, "daily_f1": .42}}}
    for k in models:
        pm = point(Sm[k], bin_day, nd)
        tp, tr, pr = Sm[k]
        T, Tr, Pp = tp.sum(0), tr.sum(0), pr.sum(0)
        recall = np.divide(T, Tr, out=np.zeros(C), where=Tr > 0)
        pc = P_idx[k]
        den = Tr + Pp
        f1 = np.divide(2 * T, den, out=np.zeros(C), where=den > 0)
        cal = ev.calibration(y, proba[k], classes)
        pm.update({"balanced_accuracy": float(recall[Tr > 0].mean()), "ece_15": cal["ece_15"], "brier": cal["brier"],
                   "per_class_f1": {c: round(float(f1[i]), 4) for i, c in enumerate(classes)},
                   "per_class_recall": {c: round(float(recall[i]), 4) for i, c in enumerate(classes)},
                   "day_bootstrap_vs_nothing": day_bootstrap(Sm, k, None, bin_day, nd)})
        pm["day_bootstrap_ci"] = pm.pop("day_bootstrap_vs_nothing")
        if f"share_{k}" in P.files:
            pm["residual_share_mean"] = float(P[f"share_{k}"][scored].mean())
            pm["terms"] = int(P[f"terms_{k}"][0])
        metrics["models"][k] = pm
        R.log("model", k, {x: round(pm[x], 4) for x in ("D1", "D2", "D3", "pooled_macro_f1", "accuracy")})
    pairs = [("V2", "IMG"), ("V2", "R4"), ("V2_G1", "V2"), ("R4", "IMG"), ("LIB_D", "IMG"), ("V2", "LIB_D")]
    for a, b in pairs:
        d = {k: metrics["models"][a][k] - metrics["models"][b][k] for k in ("D1", "D2", "D3", "pooled_macro_f1", "accuracy")}
        metrics["comparisons"][f"{a}_minus_{b}"] = {
            "point": d, "day_bootstrap_ci": day_bootstrap(Sm, a, b, bin_day, nd),
            "bin_bootstrap_ci": bin_bootstrap(Sm, a, b, bin_day, nd),
            "same_sign_D1_D2": bool(np.sign(d["D1"]) == np.sign(d["D2"]))}
    # IFCB1-only descriptive sensitivity
    sens = {}
    for inst in ("IFCB1", "IFCB5"):
        bsel = np.flatnonzero(bin_inst == inst)
        dsel = sorted(set(bin_day[bsel]))
        remap = {d: i for i, d in enumerate(dsel)}
        Ssub = {k: tuple(a[bsel] for a in Sm[k]) for k in models}
        dob = np.array([remap[bin_day[b]] for b in bsel])
        sens[inst] = {"days": len(dsel), "n": int(Ssub[models[0]][1].sum()),
                      "models": {k: {x: v for x, v in point(Ssub[k], dob, len(dsel)).items() if x != "per_day_D1"} for k in models}}
        sens[inst]["V2_minus_IMG_day_bootstrap_ci"] = day_bootstrap(Ssub, "V2", "IMG", dob, len(dsel))
    metrics["instrument_sensitivity"] = sens
    # unseen-class folders (descriptive): prediction distribution
    un = te[~scored]
    unseen = {}
    for k in ("V2", "IMG"):
        pu = P[f"pred_{k}"][~scored]
        unseen[k] = {f: pd.Series(pu[(un.folder == f).to_numpy()]).value_counts().head(5).to_dict() for f in sorted(set(un.folder))}
    metrics["unseen_folders_n"] = un.folder.value_counts().to_dict()
    metrics["unseen_folders_top5_predictions"] = unseen
    metrics["g1_variant_pairs_applied"] = json.loads(str(P["g1_applied"]))
    metrics["library_nan_rate_test"] = float(np.isnan(fte["L"]).mean())
    metrics["noise_gated_share_test"] = float(fte["gated"].mean())
    metrics["day_numbers"] = days
    R.jwrite(R.OUT / "metrics.json", metrics)
    out = sc[["member", "folder", "bin", "day", "instrument"]].copy()
    for k in models:
        out[f"pred_{k}"] = P[f"pred_{k}"][scored]
    out.to_csv(R.OUT / "predictions.csv", index=False)
    R.log("DONE", {k: round(metrics["models"][k]["D1"], 4) for k in models},
          "V2-IMG D1", metrics["comparisons"]["V2_minus_IMG"]["point"]["D1"], metrics["comparisons"]["V2_minus_IMG"]["day_bootstrap_ci"]["D1"])


def main():
    t0 = time.time()
    R.WORK.mkdir(exist_ok=True)
    if not (R.OUT / "AMENDMENT.md").exists():
        raise SystemExit("AMENDMENT.md missing")
    cap = R.protocol()["cap"]
    R.log("=== run 110 chain, cap", cap, "===")
    cfgp = R.OUT / "config.json"
    if not cfgp.exists():
        R.jwrite(cfgp, {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "cap": cap, "seed": 42,
                        "run_py_sha256": R.sha(R.OUT / "run.py"), "chain110_py_sha256": R.sha(R.OUT / "chain110.py"),
                        "libworker110_py_sha256": R.sha(R.OUT / "libworker110.py"),
                        "amendment_sha256": R.sha(R.OUT / "AMENDMENT.md"), "protocol_sha256": R.sha(R.PROTOCOL),
                        "hashes": R.jread(R.WORK / "hashes.json"), "cohort": R.jread(R.WORK / "cohort_stats.json")})
    ev, Image, ImageFilter, Swin = R.setup()
    R.check_frozen(ev)
    cfg = R.jread(ev.LEAD / "config.json")
    schema, thr = cfg["schema"], cfg["noise_threshold"]
    cols = R.lib_columns(ev)
    tr = R.train_pool(cap)
    te = R.test_set()
    ftr = feats(tr, "features_train", ev, Image, ImageFilter, Swin, thr, cols)
    R.log("train features done", len(tr), f"{time.time() - t0:.0f}s")
    fte = feats(te, "features_test", ev, Image, ImageFilter, Swin, thr, cols)
    R.log("test features done", len(te), f"{time.time() - t0:.0f}s")
    models = ev.load_models()
    tr2, te2, fte2, classes = stage_fit(ev, models, schema, tr, te, ftr, fte)
    score(ev, te2, fte2, classes)
    R.log("chain finished", f"{time.time() - t0:.0f}s")
