"""Run 094: split the concept-model gap into information, estimation and head-capacity parts.

Training role only. Development and reserved crops are never fitted, selected or scored.
Usage: run.py --stage estimates | pilot | heads | analyze | all  [--verify]
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0, str(RUNS / "025_full_direct"))
sys.path.insert(0, str(RUNS / "023_grid_swin"))
from scale import load_inputs  # noqa: E402
from grid_models import fit_projection, project  # noqa: E402

SPLIT_SHA = "cee2fa301502a8a16815a19f0e1f8afd04064cb20642797c920afd6131700161"
SEEDS = (42, 43, 44)
CS = (0.1, 1.0, 10.0)
CACHE = OUT / "cache"
RES = OUT  # where config/metrics/predictions go; seed44/ for the pre-declared repeat
OUTER_SEED = 42
ARMS = ("R", "E", "I")
SPLIT = "stratified"  # or "random": the genuine repeat (StratifiedGroupKFold ignores its seed here)
SPLIT_DRAW = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sha(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- data

def data():
    if sha(RUNS / "007_day_group_baseline/split_manifest.csv") != SPLIT_SHA:
        raise ValueError("Split manifest changed")
    idx, x, y, train, dev, *_ , ref_ebm, names, classes = load_inputs()
    with np.load(RUNS / "026_concept_capacity/symmetry_cues.npz", allow_pickle=False) as s:
        if s["ROI"].tolist() != idx.ROI.tolist():
            raise ValueError("Symmetry cache order changed")
        cues = s["cues"]
    schema = json.loads((RUNS / "042_adaptive_cbm/config.json").read_text())["schema"]
    if schema[:19] != names or len(schema) != 23:
        raise ValueError("Schema mismatch")
    t = np.flatnonzero(idx.role.eq("train").to_numpy())
    if len(t) != 27385:
        raise ValueError("Unexpected training count")
    split = pd.read_csv(RUNS / "007_day_group_baseline/split_manifest.csv", usecols=["ROI", "role"])
    sealed = set(split.ROI[~split.role.eq("train")])
    if sealed & set(idx.ROI.iloc[t]):
        raise ValueError("Non-training ROI in cohort")
    rec = np.column_stack((y, cues))[t].astype(np.float64)
    if not np.isfinite(rec).all():
        raise ValueError("Nonfinite recorded values")
    return dict(roi=idx.ROI.iloc[t].to_numpy(), day=idx.day_group.iloc[t].to_numpy(),
                label=idx["class"].iloc[t].to_numpy(), x=x[t], rec=rec, schema=schema,
                classes=classes, ref_ebm=ref_ebm)


def random_day_split(d, seed, tries=10000):
    """Assign the 42 days to 3 folds of 14 at random; keep the first draw where every
    assessment fold has all 15 classes and holds 20-45% of crops. Deterministic in seed."""
    rng = np.random.default_rng(seed)
    days = np.unique(d["day"])
    for t in range(1, tries + 1):
        perm = rng.permutation(days)
        fold_of = {day: i % 3 for i, day in enumerate(perm)}
        f = np.array([fold_of[v] for v in d["day"]])
        ok = all(len(set(d["label"][f == k])) == 15 and .20 <= np.mean(f == k) <= .45 for k in range(3))
        if ok:
            log("random day split accepted on draw", t)
            return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(3)], t
    raise ValueError("No acceptable random day split")


def folds(d):
    global SPLIT_DRAW
    if SPLIT == "random":
        outer, SPLIT_DRAW = random_day_split(d, OUTER_SEED)
    else:
        outer = list(StratifiedGroupKFold(3, shuffle=True, random_state=OUTER_SEED).split(d["x"], d["label"], d["day"]))
    res = []
    for a, b in outer:
        inner = [(a[i], a[j]) for i, j in StratifiedGroupKFold(3, shuffle=True, random_state=43)
                 .split(d["x"][a], d["label"][a], d["day"][a])]
        res.append((a, b, inner))
    seen = np.concatenate([b for _, b, _ in res])
    if len(seen) != len(d["x"]) or len(np.unique(seen)) != len(seen):
        raise ValueError("Crops not assessed exactly once")
    for a, b, inner in res:
        if set(d["day"][a]) & set(d["day"][b]):
            raise ValueError("Outer day overlap")
        for ia, ib in inner:
            if set(d["day"][ia]) & set(d["day"][ib]) or len(set(d["label"][ia])) != 15:
                raise ValueError("Inner fold problem")
    return res


def weights(labels):
    w = pd.Series(labels).map(pd.Series(labels).value_counts()).to_numpy(float) ** -1
    return w / w.mean()


# ---------------------------------------------------------------- estimates

def estimate(d, a, b):
    preds = []
    for seed in SEEDS:
        m = fit_projection(d["x"][a], d["rec"][a, :16], seed, "wide", DEVICE, 40)
        preds.append(project(m, d["x"][b], DEVICE))
    return np.mean(preds, axis=0), np.stack(preds)


def stage_estimates(d, F):
    """est_assess: estimates for every crop from its outer fitting portion.
    est_fit[k]: out-of-fold estimates for outer fold k's fitting crops (inner cross-fitting)."""
    path = CACHE / "estimates.npz"
    if path.exists():
        return dict(np.load(path, allow_pickle=False))
    n = len(d["x"])
    est_assess = np.full((n, 16), np.nan)
    seed_assess = np.full((3, n, 16), np.nan)
    out = {}
    for k, (a, b, inner) in enumerate(F):
        log("estimates outer", k)
        est_assess[b], seed_assess[:, b] = estimate(d, a, b)
        fit_est = np.full((n, 16), np.nan)
        for ia, ib in inner:
            fit_est[ib], _ = estimate(d, ia, ib)
        if not np.isfinite(fit_est[a]).all():
            raise ValueError("Missing inner estimate")
        out[f"fit{k}"] = fit_est
    if not np.isfinite(est_assess).all():
        raise ValueError("Missing assessment estimate")
    out.update(assess=est_assess, seeds=seed_assess, roi=np.asarray(d["roi"], dtype=str))
    CACHE.mkdir(exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return out


def inputs(d, E, k, arm, rows, role):
    """Matrix for arm on rows. role='fit' uses inner cross-fitted estimates, 'assess' outer ones."""
    if arm == "I":
        return d["x"][rows]
    if arm == "R":
        return d["rec"][rows]
    est = E[f"fit{k}"][rows] if role == "fit" else E["assess"][rows]
    return np.column_stack((est, d["rec"][rows, 16:]))


# ---------------------------------------------------------------- heads

def fit_ebm(d, X, y, interactions):
    m = clone(d["ref_ebm"]).set_params(feature_names=d["schema"], interactions=interactions)
    m.fit(X, y, sample_weight=weights(y))
    return m


def macro(y, p, classes):
    return f1_score(y, p, labels=classes, average="macro", zero_division=0)


def fit_logistic(d, Xf, yf, inner_sets, classes):
    """inner_sets: list of (Xa, ya, Xb, yb) for C selection on grouped inner folds."""
    scores = {}
    for c in CS:
        s = []
        for Xa, ya, Xb, yb in inner_sets:
            m = make_pipeline(StandardScaler(), LogisticRegression(
                l1_ratio=1.0, solver="saga", C=c, max_iter=2000, tol=1e-3, random_state=42))
            m.fit(Xa, ya, logisticregression__sample_weight=weights(ya))
            s.append(macro(yb, m.predict(Xb), classes))
        scores[c] = float(np.mean(s))
    best = max(CS, key=lambda c: (scores[c], -c))
    m = make_pipeline(StandardScaler(), LogisticRegression(
        l1_ratio=1.0, solver="saga", C=best, max_iter=2000, tol=1e-3, random_state=42))
    m.fit(Xf, yf, logisticregression__sample_weight=weights(yf))
    return m, {"C_scores": scores, "C": best}


def fit_flexible(Xf, yf, inner_set, classes):
    Xa, ya, Xb, yb = inner_set
    base = dict(learning_rate=0.05, max_iter=500, early_stopping=False, random_state=42)
    m = HistGradientBoostingClassifier(**base).fit(Xa, ya, sample_weight=weights(ya))
    curve = [macro(yb, p, classes) for p in m.staged_predict(Xb)]
    n_iter = int(np.argmax(curve)) + 1
    final = HistGradientBoostingClassifier(**{**base, "max_iter": n_iter}).fit(Xf, yf, sample_weight=weights(yf))
    return final, {"n_iter": n_iter, "inner_best_f1": float(max(curve))}


def head_specs():
    specs = [(arm, "logistic") for arm in ("R", "E", "I")]
    specs += [(arm, "flexible") for arm in ("R", "E", "I")]
    specs += [(arm, f"ebm{i}") for arm in ("R", "E") for i in (3, 0)]
    return [s for s in specs if s[0] in ARMS]


def stage_heads(d, F, E, only=None):
    classes = d["classes"]
    n = len(d["x"])
    for k, (a, b, inner) in enumerate(F):
        for arm, head in head_specs():
            if only and (k, arm, head) not in only:
                continue
            path = CACHE / f"pred_f{k}_{arm}_{head}.npz"
            if path.exists():
                continue
            t0 = time.time()
            Xf, yf = inputs(d, E, k, arm, a, "fit"), d["label"][a]
            Xb = inputs(d, E, k, arm, b, "assess")
            info = {}
            if head == "logistic":
                sets = [(inputs(d, E, k, arm, ia, "fit"), d["label"][ia],
                         inputs(d, E, k, arm, ib, "fit"), d["label"][ib]) for ia, ib in inner]
                m, info = fit_logistic(d, Xf, yf, sets, classes)
            elif head == "flexible":
                ia, ib = inner[0]
                m, info = fit_flexible(Xf, yf, (inputs(d, E, k, arm, ia, "fit"), d["label"][ia],
                                                inputs(d, E, k, arm, ib, "fit"), d["label"][ib]), classes)
            else:
                m = fit_ebm(d, Xf, yf, int(head[3:]))
            extra = {}
            if arm == "R" and head == "ebm3":  # run 044 policy: recorded-trained head on estimates
                extra["RE"] = np.asarray(m.predict(inputs(d, E, k, "E", b, "assess")), dtype=str)
            if arm == "R" and head == "flexible":
                extra["perm"] = permutation(m, Xb, d["label"][b], classes)
            info["seconds"] = round(time.time() - t0, 1)
            tmp = path.with_name(path.stem + ".partial.npz")
            np.savez_compressed(tmp, rows=b, pred=np.asarray(m.predict(Xb), dtype=str), info=json.dumps(info), **extra)
            os.replace(tmp, path)  # atomic: an interrupted save never leaves a file that looks complete
            log(f"fold {k} {arm} {head}", info)


def permutation(m, X, y, classes, repeats=5):
    rng = np.random.default_rng(42)
    base = macro(y, m.predict(X), classes)
    drops = np.zeros((X.shape[1], repeats))
    for j in range(X.shape[1]):
        for r in range(repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops[j, r] = base - macro(y, m.predict(Xp), classes)
    return drops


# ---------------------------------------------------------------- analysis

def collect(d):
    n = len(d["x"])
    preds, infos, perm = {}, {}, []
    for arm, head in head_specs():
        p = np.empty(n, dtype=object)
        infos[f"{arm}_{head}"] = []
        for k in range(3):
            with np.load(CACHE / f"pred_f{k}_{arm}_{head}.npz", allow_pickle=False) as s:
                p[s["rows"]] = s["pred"]
                infos[f"{arm}_{head}"].append(json.loads(str(s["info"])))
                if arm == "R" and head == "ebm3":
                    preds.setdefault("RE_ebm3", np.empty(n, dtype=object))[s["rows"]] = s["RE"]
                if arm == "R" and head == "flexible":
                    perm.append(s["perm"])
        if any(v is None for v in p):
            raise ValueError(f"Missing predictions {arm} {head}")
        preds[f"{arm}_{head}"] = p
    return preds, infos, perm


def day_counts(y, p, days, classes):
    ud = np.unique(days)
    di = {v: i for i, v in enumerate(ud)}
    ci = {c: i for i, c in enumerate(classes)}
    tp = np.zeros((len(ud), len(classes)))
    fp, fn = tp.copy(), tp.copy()
    for t, q, dd in zip(y, p, days):
        i = di[dd]
        if t == q:
            tp[i, ci[t]] += 1
        else:
            fn[i, ci[t]] += 1
            fp[i, ci[q]] += 1
    return tp, fp, fn


def f1_from(tp, fp, fn):
    denom = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(denom > 0, 2 * tp / denom, 0.0)
    return f.mean(axis=-1)


def paired(cA, cB, draws):
    """cA, cB: (tp, fp, fn) per day. draws: (B, ndays) day indices. Returns point, lo, hi of A-B in points."""
    def boot(c):
        return f1_from(*(m[draws].sum(axis=1) for m in c))
    point = f1_from(*(m.sum(0) for m in cA)) - f1_from(*(m.sum(0) for m in cB))
    diff = boot(cA) - boot(cB)
    return {"diff_pp": round(100 * float(point), 2),
            "lo_pp": round(100 * float(np.quantile(diff, .025)), 2),
            "hi_pp": round(100 * float(np.quantile(diff, .975)), 2)}


def stage_analyze(d, F, E):
    preds, infos, perm = collect(d)
    classes, y, days = d["classes"], d["label"], d["day"]
    counts = {k: day_counts(y, p, days, classes) for k, p in preds.items()}
    nd = len(np.unique(days))
    draws = np.random.default_rng(42).integers(0, nd, size=(2000, nd))
    scores = {k: {"macro_f1": round(100 * macro(y, p, classes), 2),
                  "accuracy": round(100 * float(np.mean(p == y)), 2),
                  "per_fold_macro_f1": [round(100 * macro(y[b], p[b], classes), 2) for _, b, _ in F]}
              for k, p in preds.items()}

    def gap(a, b):
        if a not in counts or b not in counts:  # arm not fitted in this repeat
            return None
        return paired(counts[a], counts[b], draws)

    gaps = {
        "information (I_flexible - R_flexible)": gap("I_flexible", "R_flexible"),
        "information, logistic (I_logistic - R_logistic)": gap("I_logistic", "R_logistic"),
        "estimation, flexible (R - E)": gap("R_flexible", "E_flexible"),
        "estimation, logistic (R - E)": gap("R_logistic", "E_logistic"),
        "estimation, ebm3 (R - E)": gap("R_ebm3", "E_ebm3"),
        "capacity on R (flexible - ebm3)": gap("R_flexible", "R_ebm3"),
        "capacity on E (flexible - ebm3)": gap("E_flexible", "E_ebm3"),
        "interactions on R (ebm3 - ebm0)": gap("R_ebm3", "R_ebm0"),
        "interactions on E (ebm3 - ebm0)": gap("E_ebm3", "E_ebm0"),
        "policy preview (E_ebm3 - RE_ebm3)": gap("E_ebm3", "RE_ebm3"),
        "total, run 044 style (I_logistic - RE_ebm3)": gap("I_logistic", "RE_ebm3"),
        "total, matched (I_logistic - E_ebm3)": gap("I_logistic", "E_ebm3"),
    }
    gaps = {k: v for k, v in gaps.items() if v is not None}
    for g in gaps.values():
        g["material"] = bool(g["diff_pp"] >= 2.0 and g["lo_pp"] > 0)
        g["near_threshold"] = bool(abs(g["diff_pp"] - 2.0) <= 1.0)

    # concept-level estimation quality (assessment estimates vs recorded)
    rec, est = d["rec"][:, :16], E["assess"]
    concept = {}
    for j, name in enumerate(d["schema"][:16]):
        scale = []
        for a, b, _ in F:
            q = np.quantile(rec[a, j], [.25, .75])
            scale.append((b, q[1] - q[0]))
        nmae = np.mean(np.concatenate([np.abs(est[b, j] - rec[b, j]) / s for b, s in scale]))
        r2 = 1 - np.sum((est[:, j] - rec[:, j]) ** 2) / np.sum((rec[:, j] - rec[:, j].mean()) ** 2)
        rho = pd.Series(est[:, j]).corr(pd.Series(rec[:, j]), method="spearman")
        seed_sd = float(np.mean(np.std(E["seeds"][:, :, j], axis=0)) / np.mean([s for _, s in scale]))
        per_class = {c: round(float(np.mean(np.abs(est[y == c, j] - rec[y == c, j])) / np.mean([s for _, s in scale])), 3)
                     for c in classes}
        concept[name] = {"nmae_iqr": round(float(nmae), 3), "r2": round(float(r2), 3),
                         "spearman": round(float(rho), 3), "seed_sd_iqr": round(seed_sd, 3),
                         "per_class_nmae_iqr": per_class}
    pm = np.concatenate([p.mean(axis=1, keepdims=True) for p in perm], axis=1)  # features x folds
    importance = {name: {"mean_drop_pp": round(100 * float(pm[j].mean()), 2),
                         "per_fold_pp": [round(100 * float(v), 2) for v in pm[j]]}
                  for j, name in enumerate(d["schema"])}
    per_class = {k: dict(zip(classes, np.round(100 * f1_score(y, p, labels=classes, average=None, zero_division=0), 2).tolist()))
                 for k, p in preds.items()}
    metrics = {"scores": scores, "gaps": gaps, "concepts": concept, "importance_R_flexible": importance,
               "per_class_f1": per_class, "head_info": infos, "bootstrap": {"draws": 2000, "seed": 42, "days": nd}}
    write_json(RES / "metrics.json", metrics)
    out = pd.DataFrame({"ROI": d["roi"], "day_group": days, "class": y, **{k: preds[k] for k in sorted(preds)}})
    return metrics, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("estimates", "pilot", "heads", "analyze", "all"), default="all")
    ap.add_argument("--verify", action="store_true", help="recompute analysis and require identical predictions.csv")
    ap.add_argument("--outer-seed", type=int, default=42,
                    help="44 = the pre-declared repeat; fits R and E arms only, into seed44/")
    ap.add_argument("--split", choices=("stratified", "random"), default="stratified",
                    help="random = random 14/14/14 day assignment (genuine repeat)")
    args = ap.parse_args()
    global OUTER_SEED, CACHE, RES, ARMS, SPLIT
    if args.outer_seed != 42 or args.split != "stratified":
        OUTER_SEED, ARMS, SPLIT = args.outer_seed, ("R", "E"), args.split
        RES = OUT / (f"seed{OUTER_SEED}" + ("_random" if SPLIT == "random" else ""))
        CACHE = RES / "cache"
        RES.mkdir(exist_ok=True)
    d = data()
    F = folds(d)
    config = {
        "split_sha256": SPLIT_SHA, "code_sha256": sha(Path(__file__)),
        "feature_cache_sha256": sha(RUNS / "008_image_pilot/features.npy"),
        "symmetry_sha256": sha(RUNS / "026_concept_capacity/symmetry_cues.npz"),
        "reference_ebm_sha256": sha(RUNS / "022_additive_tuning/selected_ebm.joblib"),
        "cohort": "training role only", "crops": len(d["x"]), "days": int(len(np.unique(d["day"]))),
        "outer": f"StratifiedGroupKFold(3, shuffle, seed {OUTER_SEED}) on day_group",
        "inner": "StratifiedGroupKFold(3, shuffle, seed 43) inside each outer fitting portion",
        "fold_sizes": [[int(len(a)), int(len(b))] for a, b, _ in F],
        "schema": d["schema"], "device": DEVICE,
        "torch": torch.__version__, "development_scored": False, "reserved_test_evaluated": False,
    }
    if OUTER_SEED != 42:
        config["arms"] = list(ARMS)
        config["purpose"] = "pre-declared repeat: near-threshold gaps at outer seed 42"
    if SPLIT == "random":
        config["outer"] = (f"random 14/14/14 day assignment, numpy default_rng({OUTER_SEED}), first draw with all "
                           f"15 classes per assessment fold and 20-45% of crops; accepted draw {SPLIT_DRAW}")
        config["assessment_days"] = [sorted(map(str, np.unique(d["day"][b]))) for _, b, _ in F]
    cfg_path = RES / "config.json"
    if cfg_path.exists() and not args.verify:
        old = json.loads(cfg_path.read_text())
        if {k: v for k, v in old.items() if k != "code_sha256"} != {k: v for k, v in config.items() if k != "code_sha256"}:
            raise ValueError("Configuration changed since cache was built")
    if not args.verify:
        write_json(cfg_path, config)
    E = stage_estimates(d, F)
    if args.stage == "estimates":
        return
    if args.stage == "pilot":
        stage_heads(d, F, E, only={(0, "R", "ebm3")})
        return
    if args.stage in ("heads", "all"):
        stage_heads(d, F, E)
    if args.stage in ("analyze", "all"):
        metrics, out = stage_analyze(d, F, E)
        pred_path = RES / "predictions.csv"
        if args.verify:
            pd.testing.assert_frame_equal(out.reset_index(drop=True), pd.read_csv(pred_path))
            log("verify: predictions.csv reproduced exactly")
        else:
            out.to_csv(pred_path, index=False)
        for k, g in metrics["gaps"].items():
            log(f"{k}: {g}")
        for k, s in metrics["scores"].items():
            log(k, s["macro_f1"], s["accuracy"])


if __name__ == "__main__":
    main()
