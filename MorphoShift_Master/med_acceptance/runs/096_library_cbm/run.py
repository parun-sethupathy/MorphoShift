"""Run 096: one-shot development scoring of LIB-R4 (see AMENDMENT.md, dated 3 December 2026).

Usage: run.py            gates, training-side fits, then one development scoring (refuses if metrics.json exists)
       run.py --verify   reload saved models and check predictions.csv reproduces exactly
Reserved crops are never loaded: every input is restricted to the train and development roles.
"""

import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ROOT = RUNS.parents[2]
STEP3 = ROOT / "research" / "novelty_search" / "step3"
SPLIT_SHA = "cee2fa301502a8a16815a19f0e1f8afd04064cb20642797c920afd6131700161"
ORIGINAL = RUNS / "044_noise_robustness"
R092 = RUNS / "092_full_training"
PRUNE = ("topology", "protrusion", "qc")
K_RES = 4


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


blur = load("blur_096", RUNS / "049_spatial_adapter/run.py")
prior = blur.pilot
sys.path.insert(0, str(STEP3))
pilots = load("pilots_096", STEP3 / "pilots.py")
r094 = pilots.r094
log = r094.log


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def gate(cond, msg):
    if not cond:
        raise SystemExit(f"GATE FAILED: {msg}")
    log("gate ok:", msg)


def f1(y, p, classes):
    return round(100 * r094.macro(y, p, classes), 2)


def compare(y, after, before, days, classes):
    lo, hi = prior.interval(y, before, after, days, classes)
    return {"diff_pp": round(f1(y, after, classes) - f1(y, before, classes), 2),
            "lo_pp": round(100 * lo, 2), "hi_pp": round(100 * hi, 2),
            "fixes": int(((before != y) & (after == y)).sum()), "breaks": int(((before == y) & (after != y)).sum())}


def share_by_class(m, X, extra, pred, classes):
    c = np.abs(m.eval_terms(X))
    c = c.sum(axis=2) if c.ndim == 3 else c
    mask = np.array([any(f in extra for f in t) for t in m.term_features_])
    s = c[:, mask].sum(1) / np.maximum(c.sum(1), 1e-12)
    return float(s.mean()), {k: round(float(s[pred == k].mean()), 4) for k in classes if (pred == k).any()}


def main(verify=False):
    if not verify and (OUT / "metrics.json").exists():
        raise SystemExit("metrics.json exists: development was already scored once (AMENDMENT §6). Use --verify.")
    t0 = time.time()
    # ---- gate 1: split, roles
    split_path = RUNS / "007_day_group_baseline/split_manifest.csv"
    gate(sha(split_path) == SPLIT_SHA, "split manifest SHA-256")
    split = pd.read_csv(split_path, usecols=["ROI", "role"])
    sealed = set(split.ROI[split.role.eq("reserved_test")])
    dev_roi = set(split.ROI[split.role.eq("development")])

    # ---- training side (run 094 cohort, cached out-of-fold estimates)
    d = r094.data()
    classes = d["classes"]
    with np.load(r094.CACHE / "estimates.npz", allow_pickle=False) as z:
        E = {k: z[k] for k in z.files}
    gate(not (sealed & set(d["roi"])) and len(d["roi"]) == 27385, "training cohort has 27,385 crops and no reserved ROI")
    n1, L1 = pilots.load_library(d)
    drop = {i for g in PRUNE for i in pilots.v1_group_cols(n1, g, len(n1))}
    keep = [i for i in range(len(n1)) if i not in drop]
    lnames = [n1[i] for i in keep]
    gate(len(lnames) == 23, "pruned library has 23 columns")
    Ltr_raw = L1[:, keep]
    med = np.nanmedian(Ltr_raw, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Ltr = np.where(np.isnan(Ltr_raw), med, Ltr_raw)
    Ntr_est = r094.inputs(d, E, None, "E", np.arange(len(d["roi"])), "assess")
    Ntr = np.column_stack((Ntr_est, Ltr))
    ytr = d["label"]
    schema = d["schema"]
    names = schema + lnames + [f"residual_{i}" for i in range(K_RES)]

    # ---- gate 5: all training-side fits before any development row is used
    if verify:
        bundle = joblib.load(OUT / "models.joblib")
        reg, pca, m_c, m_h, m_0 = (bundle[k] for k in ("ridge", "pca", "LIB_R4", "H23", "LIB_R0"))
    else:
        reg = Ridge(alpha=1.0).fit(Ntr, d["x"])
        pca = PCA(K_RES, random_state=42).fit(d["x"] - reg.predict(Ntr))
        rtr = pca.transform(d["x"] - reg.predict(Ntr))
        log("residual fitted; explained variance", np.round(pca.explained_variance_ratio_, 4).tolist())
        m_c = pilots.ebm(d, np.column_stack((d["rec"], Ltr, rtr)), ytr, names)
        log("LIB-R4 head fitted")
        m_h = pilots.ebm(d, d["rec"], ytr, schema)
        log("H23 head fitted")
        m_0 = pilots.ebm(d, np.column_stack((d["rec"], Ltr)), ytr, schema + lnames)
        log("LIB-R0 head fitted")
        tmp = OUT / "models.joblib.partial"
        joblib.dump({"ridge": reg, "pca": pca, "LIB_R4": m_c, "H23": m_h, "LIB_R0": m_0,
                     "library_columns": lnames, "library_fill_median": med, "names": names}, tmp)
        os.replace(tmp, OUT / "models.joblib")
    gate(True, "training-side fits complete before development rows are loaded")

    # ---- development side
    ref = pd.read_csv(R092 / "clean_predictions.csv")
    with np.load(R092 / "clean_inputs.npz", allow_pickle=False) as z:
        droi, xdev, direct = z["ROI"].astype(str), z["x"].astype(np.float32), z["direct"]
    gate(droi.tolist() == ref.ROI.tolist() and set(droi) == dev_roi and len(droi) == 9598,
         "clean_inputs ROIs equal the 9,598 development ROIs in run 092 predictions")
    gate(not (sealed & set(droi)), "no reserved ROI in development inputs")
    idx, x_all, target, train_mask, dev_mask, *_ = prior.load_inputs()
    pos = pd.Series(np.arange(len(idx)), index=idx.ROI.to_numpy())
    rows = pos.loc[droi].to_numpy()
    gate(np.array_equal(x_all[rows], xdev), "development features equal the run 008 cache")
    with np.load(RUNS / "026_concept_capacity/symmetry_cues.npz", allow_pickle=False) as s:
        np.testing.assert_array_equal(s["ROI"], idx.ROI)
        measured = np.column_stack((target, s["cues"]))
    rec_dev = measured[rows]
    old = [blur.restore(ORIGINAL / f"noise_seed{s}.pt", 386, 16) for s in prior.SEEDS]
    est_dev = prior.forecast(old, xdev, direct)
    reference = joblib.load(ORIGINAL / "matched_ebm.joblib")
    ref_pred = reference.predict(est_dev)
    gate((ref_pred == ref.reference.to_numpy()).all(), "run 044 inputs reproduce all 9,598 stored reference predictions")

    with np.load(STEP3 / "cache" / "library_dev.npz", allow_pickle=False) as z:
        lroi, lcols, LX = z["roi"].astype(str), [str(c) for c in z["names"]], z["X"].astype(np.float64)
    gate(lcols == n1, "development library has the v1 column order")
    lpos = pd.Series(np.arange(len(lroi)), index=lroi)
    Ldev_raw = LX[lpos.loc[droi].to_numpy()][:, keep]
    Ldev_raw = np.where(np.isfinite(Ldev_raw), Ldev_raw, np.nan)
    nan_tr, nan_dev = np.isnan(Ltr_raw).mean(0), np.isnan(Ldev_raw).mean(0)
    gate(bool((nan_dev <= nan_tr + 0.01).all()), "development library NaN rate <= training rate + 1 point per column")
    Ldev = np.where(np.isnan(Ldev_raw), med, Ldev_raw)

    Ndev = np.column_stack((est_dev, Ldev))
    rdev = pca.transform(xdev - reg.predict(Ndev))
    Xc = np.column_stack((est_dev, Ldev, rdev))
    Xc_int = np.column_stack((np.column_stack((rec_dev[:, :16], est_dev[:, 16:])), Ldev, rdev))
    y = ref["class"].to_numpy()
    days = ref.day_group.to_numpy()
    pred = {"REF044": ref_pred, "LIB_R4": m_c.predict(Xc), "LIB_R4_intervened": m_c.predict(Xc_int),
            "H23": m_h.predict(est_dev), "LIB_R0": m_0.predict(np.column_stack((est_dev, Ldev))),
            "FULL092": ref.full_cbm.to_numpy(), "IMG090": ref.reference_image.to_numpy(),
            "IMG092": ref.full_image.to_numpy()}
    out = pd.DataFrame({"ROI": droi, "day_group": days, "class": y, **pred})
    if verify:
        saved = pd.read_csv(OUT / "predictions.csv")
        pd.testing.assert_frame_equal(out.reset_index(drop=True), saved)
        log("verify: predictions.csv reproduced exactly")
        return

    extra = set(range(23 + len(lnames), len(names)))
    share_mean, share_cls = share_by_class(m_c, Xc, extra, pred["LIB_R4"], classes)
    scale = np.subtract(*np.quantile(d["rec"][:, :16], [.75, .25], axis=0))
    nmae = float((np.abs(est_dev[:, :16] - rec_dev[:, :16]) / scale).mean())
    scores = {k: {"macro_f1": f1(y, p, classes), "accuracy": round(100 * float((p == y).mean()), 2),
                  "per_class_f1": {c: round(100 * v, 2) for c, v in zip(classes, f1_score(
                      y, p, labels=classes, average=None, zero_division=0))}} for k, p in pred.items()}
    cmp = {"LIB_R4_vs_REF044": compare(y, pred["LIB_R4"], ref_pred, days, classes),
           "LIB_R4_vs_H23": compare(y, pred["LIB_R4"], pred["H23"], days, classes),
           "LIB_R4_vs_LIB_R0": compare(y, pred["LIB_R4"], pred["LIB_R0"], days, classes),
           "H23_vs_REF044": compare(y, pred["H23"], ref_pred, days, classes),
           "intervention_LIB_R4": compare(y, pred["LIB_R4_intervened"], pred["LIB_R4"], days, classes),
           "IMG090_vs_LIB_R4": compare(y, pred["IMG090"], pred["LIB_R4"], days, classes)}
    g = cmp["LIB_R4_vs_REF044"]
    rules = {"1_gain_ge_1_and_lower_bound_pos": bool(g["diff_pp"] >= 1.0 and g["lo_pp"] > 0),
             "2_concept_error_not_5pct_worse": True,
             "3_fixes_gt_breaks": bool(g["fixes"] > g["breaks"]),
             "4_intervention_not_lower": bool(cmp["intervention_LIB_R4"]["diff_pp"] >= 0),
             "5_residual_share_le_10pct": bool(share_mean <= 0.10)}
    metrics = {"scores": scores, "comparisons": cmp, "rules": rules, "promoted": all(rules.values()),
               "residual_share_mean": round(share_mean, 4), "residual_share_by_predicted_class": share_cls,
               "concept_nmae_dev": {"REF044": round(nmae, 4), "LIB_R4": round(nmae, 4),
                                    "note": "same run 044 estimator; identical by construction"},
               "library_nan_rate_dev": dict(zip(lnames, np.round(nan_dev, 4).tolist())),
               "n_dev": len(y), "seconds": round(time.time() - t0)}
    config = {"amendment": "AMENDMENT.md", "amendment_sha256": sha(OUT / "AMENDMENT.md"),
              "code_sha256": sha(Path(__file__)), "pilots_sha256": sha(STEP3 / "pilots.py"),
              "library_code_sha256": sha(STEP3 / "library.py"),
              "library_train_sha256": sha(STEP3 / "cache" / "library.npz"),
              "library_dev_sha256": sha(STEP3 / "cache" / "library_dev.npz"),
              "estimates_094_sha256": sha(r094.CACHE / "estimates.npz"),
              "split_sha256": SPLIT_SHA, "library_columns": lnames, "k_res": K_RES,
              "reserved_accessed": False}
    out.to_csv(OUT / "predictions.csv", index=False)
    write_json(OUT / "config.json", config)
    write_json(OUT / "metrics.json", metrics)
    log("LIB_R4", scores["LIB_R4"]["macro_f1"], "REF044", scores["REF044"]["macro_f1"], "H23", scores["H23"]["macro_f1"],
        "LIB_R0", scores["LIB_R0"]["macro_f1"], "gain", g, "interv", cmp["intervention_LIB_R4"]["diff_pp"],
        "share", round(share_mean, 4), "promoted", metrics["promoted"])


if __name__ == "__main__":
    main(verify="--verify" in sys.argv)
