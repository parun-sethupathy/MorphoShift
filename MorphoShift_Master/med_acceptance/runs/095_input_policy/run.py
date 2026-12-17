"""Run 095: class-head input policy, intervention response and leakage in estimation differences.

Training role only. Reuses run 094's data loader, folds and cached cross-fitted estimates.
Usage: run.py --stage heads | analyze | all  [--verify] [--only SPLIT:FOLD]
"""

import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
R094 = RUNS / "094_concept_information"
CACHE = OUT / "cache"
SPLITS = {"S42": dict(seed=42, split="stratified", cache=R094 / "cache"),
          "S44r": dict(seed=44, split="random", cache=R094 / "seed44_random" / "cache")}
TOP4 = ("MinorAxisLength", "Solidity", "half_turn_asymmetry_over_span", "Eccentricity")
SHUFFLES = (0, 1, 2)

spec = importlib.util.spec_from_file_location("r094", R094 / "run.py")
r094 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r094)
log = r094.log


def sha(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


def setup(d, name):
    s = SPLITS[name]
    r094.OUTER_SEED, r094.SPLIT = s["seed"], s["split"]
    F = r094.folds(d)
    with np.load(s["cache"] / "estimates.npz", allow_pickle=False) as z:
        E = {k: z[k] for k in z.files}
    if E["roi"].tolist() != np.asarray(d["roi"], dtype=str).tolist():
        raise ValueError(f"{name}: estimate order differs from cohort")
    return F, E, s["cache"]


def save(path, **arrays):
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def ebm(d, X, y, w, names):
    m = clone(d["ref_ebm"]).set_params(feature_names=names, interactions=3)
    m.fit(X, y, sample_weight=w)
    return m


def as_str(p):
    return np.asarray(p, dtype=str)


# ---------------------------------------------------------------- part A

def part_a(d, name, k, F, E, ref_cache):
    path = CACHE / f"{name}_f{k}_A.npz"
    if path.exists():
        return
    t0 = time.time()
    a, b, _ = F[k]
    rec, schema, yf = d["rec"], d["schema"], d["label"][a]
    R_fit, E_fit = r094.inputs(d, E, k, "R", a, "fit"), r094.inputs(d, E, k, "E", a, "fit")
    R_b, E_b = rec[b], r094.inputs(d, E, k, "E", b, "assess")
    top = [schema.index(c) for c in TOP4]
    T_b = E_b.copy()
    T_b[:, top] = R_b[:, top]
    w = r094.weights(yf)
    heads = {"P_R": ebm(d, R_fit, yf, w, schema),
             "P_E": ebm(d, E_fit, yf, w, schema),
             "P_M": ebm(d, np.vstack((R_fit, E_fit)), np.concatenate((yf, yf)),
                        np.concatenate((w, w)) / 2, schema)}
    out = {f"{h}_{v}": as_str(m.predict(X)) for h, m in heads.items()
           for v, X in (("est", E_b), ("full", R_b), ("top4", T_b))}
    # exact-match gate against run 094
    with np.load(ref_cache / f"pred_f{k}_R_ebm3.npz", allow_pickle=False) as z:
        ok = np.array_equal(z["rows"], b) and np.array_equal(z["RE"], out["P_R_est"]) \
            and np.array_equal(z["pred"], out["P_R_full"])
    with np.load(ref_cache / f"pred_f{k}_E_ebm3.npz", allow_pickle=False) as z:
        ok = ok and np.array_equal(z["pred"], out["P_E_est"])
    if not ok:
        raise ValueError(f"{name} fold {k}: refitted P_R/P_E differ from run 094")
    save(path, rows=b, info=json.dumps({"seconds": round(time.time() - t0, 1)}), **out)
    log(f"{name} fold {k} part A, gate passed", round(time.time() - t0, 1), "s")


# ---------------------------------------------------------------- part B

def diff_arrays(d, E, k, a, b, shuffle):
    n = len(d["x"])
    Df, Da = np.full((n, 16), np.nan), np.full((n, 16), np.nan)
    Df[a] = E[f"fit{k}"][a] - d["rec"][a, :16]
    Da[b] = E["assess"][b] - d["rec"][b, :16]
    if shuffle is not None:
        rng = np.random.default_rng(shuffle)
        Df[a] = Df[a][rng.permutation(len(a))]
        Da[b] = Da[b][rng.permutation(len(b))]
    return Df, Da


def part_b(d, name, k, F, E, arm, shuffle):
    path = CACHE / f"{name}_f{k}_{arm}.npz"
    if path.exists():
        return
    t0 = time.time()
    a, b, inner = F[k]
    Df, Da = diff_arrays(d, E, k, a, b, shuffle)
    rec, classes = d["rec"], d["classes"]

    def X(rows, D):
        return np.column_stack((rec[rows], D[rows]))

    names = d["schema"] + ["D_" + c for c in d["schema"][:16]]
    yf = d["label"][a]
    ia, ib = inner[0]
    flex, info = r094.fit_flexible(X(a, Df), yf, (X(ia, Df), d["label"][ia], X(ib, Df), d["label"][ib]), classes)
    e = ebm(d, X(a, Df), yf, r094.weights(yf), names)
    Xb = X(b, Da)
    extra = {}
    if shuffle is None:
        extra["perm"] = r094.permutation(flex, Xb, d["label"][b], classes)
    info["seconds"] = round(time.time() - t0, 1)
    save(path, rows=b, flexible=as_str(flex.predict(Xb)), ebm3=as_str(e.predict(Xb)),
         info=json.dumps(info), **extra)
    log(f"{name} fold {k} {arm}", info)


def arms_b():
    return [("RD", None)] + [(f"RDs{s}", s) for s in SHUFFLES]


def stage_heads(d, only=None):
    CACHE.mkdir(exist_ok=True)
    for name in SPLITS:
        F, E, ref = setup(d, name)
        for k in range(3):
            if only and (name, k) != only:
                continue
            part_a(d, name, k, F, E, ref)
        for k in range(3):
            if only and (name, k) != only:
                continue
            for arm, s in arms_b():
                part_b(d, name, k, F, E, arm, s)


# ---------------------------------------------------------------- analysis

def macro(y, p, classes):
    return f1_score(y, p, labels=classes, average="macro", zero_division=0)


def fixes_breaks(y, base, cand):
    fix = (base != y) & (cand == y)
    brk = (base == y) & (cand != y)
    return int(fix.sum()), int(brk.sum())


def analyze_split(d, name):
    F, E, _ = setup(d, name)
    n, y, days, classes = len(d["x"]), d["label"], d["day"], d["classes"]
    preds, perm, fold = {}, [], np.full(n, -1)
    for k in range(3):
        with np.load(CACHE / f"{name}_f{k}_A.npz", allow_pickle=False) as z:
            for key in z.files:
                if key.startswith("P_"):
                    preds.setdefault(key, np.empty(n, dtype=object))[z["rows"]] = z[key]
            fold[z["rows"]] = k
        for arm, _ in arms_b():
            with np.load(CACHE / f"{name}_f{k}_{arm}.npz", allow_pickle=False) as z:
                for h in ("flexible", "ebm3"):
                    preds.setdefault(f"{arm}_{h}", np.empty(n, dtype=object))[z["rows"]] = z[h]
                if arm == "RD":
                    perm.append(z["perm"])
    for key, p in preds.items():
        if any(v is None for v in p):
            raise ValueError(f"{name}: missing {key}")
    counts = {k: r094.day_counts(y, p, days, classes) for k, p in preds.items()}
    nd = len(np.unique(days))
    draws = np.random.default_rng(42).integers(0, nd, size=(2000, nd))

    def gap(a, b):
        return r094.paired(counts[a], counts[b], draws)

    def per_fold(a, b):
        return [round(100 * (macro(y[fold == k], preds[a][fold == k], classes)
                             - macro(y[fold == k], preds[b][fold == k], classes)), 2) for k in range(3)]

    scores = {k: {"macro_f1": round(100 * macro(y, p, classes), 2),
                  "accuracy": round(100 * float(np.mean(p == y)), 2),
                  "per_fold_macro_f1": [round(100 * macro(y[fold == f], p[fold == f], classes), 2) for f in range(3)]}
              for k, p in preds.items()}
    policy = {}
    for pol in ("P_E", "P_M"):
        g = gap(f"{pol}_est", "P_R_est")
        g["per_fold_pp"] = per_fold(f"{pol}_est", "P_R_est")
        g["fixes"], g["breaks"] = fixes_breaks(y, preds["P_R_est"], preds[f"{pol}_est"])
        per_class = {}
        for c in classes:
            m = y == c
            per_class[c] = dict(zip(("fixes", "breaks"), fixes_breaks(y[m], preds["P_R_est"][m], preds[f"{pol}_est"][m])))
        g["per_class"] = per_class
        policy[pol] = g
    intervention = {}
    for pol in ("P_R", "P_E", "P_M"):
        f_full, b_full = fixes_breaks(y, preds[f"{pol}_est"], preds[f"{pol}_full"])
        f_top, b_top = fixes_breaks(y, preds[f"{pol}_est"], preds[f"{pol}_top4"])
        intervention[pol] = {"full": {**gap(f"{pol}_full", f"{pol}_est"), "fixes": f_full, "breaks": b_full},
                             "top4": {**gap(f"{pol}_top4", f"{pol}_est"), "fixes": f_top, "breaks": b_top}}
    leakage = {}
    for h in ("flexible", "ebm3"):
        per_shuffle = {f"RDs{s}": gap(f"RD_{h}", f"RDs{s}_{h}") for s in SHUFFLES}
        worst = min(per_shuffle, key=lambda s: per_shuffle[s]["diff_pp"])
        leakage[h] = {"per_shuffle": per_shuffle, "min_shuffle": worst, "min": per_shuffle[worst],
                      "per_fold_vs_min_pp": per_fold(f"RD_{h}", f"{worst}_{h}")}
    pm = np.concatenate([p.mean(axis=1, keepdims=True) for p in perm], axis=1)
    names = d["schema"] + ["D_" + c for c in d["schema"][:16]]
    importance = {nm: round(100 * float(pm[j].mean()), 2) for j, nm in enumerate(names)}
    frame = pd.DataFrame({"ROI": d["roi"], "split": name, "fold": fold, "day_group": days, "class": y,
                          **{k: preds[k] for k in sorted(preds)}})
    return {"scores": scores, "policy_vs_P_R": policy, "intervention": intervention,
            "leakage": leakage, "importance_RD_flexible": importance}, frame


def decide(res):
    dec = {}
    for pol in ("P_E", "P_M"):
        s = [res[n]["policy_vs_P_R"][pol] for n in SPLITS]
        iv = [res[n]["intervention"][pol] for n in SPLITS]
        c1 = all(g["diff_pp"] >= 1.0 and g["lo_pp"] > 0 for g in s)
        c2 = sum(g["fixes"] for g in s) > sum(g["breaks"] for g in s)
        c3 = all(v["full"]["fixes"] > v["full"]["breaks"] for v in iv)
        c4 = all(v["top4"]["diff_pp"] >= -0.5 for v in iv)
        dec[pol] = {"gain_both_splits": c1, "fixes_gt_breaks": c2, "full_intervention_helps": c3,
                    "top4_not_worse": c4, "qualifies": c1 and c2 and c3 and c4,
                    "mean_est_macro_f1": round(float(np.mean([res[n]["scores"][f"{pol}_est"]["macro_f1"] for n in SPLITS])), 3)}
    q = [p for p in ("P_E", "P_M") if dec[p]["qualifies"]]
    if not q:
        chosen = "P_R"
    elif len(q) == 1:
        chosen = q[0]
    else:
        e, m = dec["P_E"]["mean_est_macro_f1"], dec["P_M"]["mean_est_macro_f1"]
        chosen = "P_M" if m - e > 0.25 else "P_E"
    leak = {}
    for h in ("flexible", "ebm3"):
        g = [res[n]["leakage"][h]["min"] for n in SPLITS]
        if all(x["diff_pp"] >= 2.0 and x["lo_pp"] > 0 for x in g):
            leak[h] = "material"
        elif all(x["diff_pp"] >= 1.0 and x["lo_pp"] > 0 for x in g):
            leak[h] = "present"
        else:
            leak[h] = "absent"
    return {"policy": dec, "chosen_policy": chosen, "leakage": leak}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("heads", "analyze", "all"), default="all")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--only", help="SPLIT:FOLD, e.g. S42:0 (smoke test)")
    args = ap.parse_args()
    d = r094.data()
    config = {
        "split_sha256": r094.SPLIT_SHA, "code_sha256": sha(Path(__file__)), "run094_code_sha256": sha(R094 / "run.py"),
        "estimates_sha256": {n: sha(s["cache"] / "estimates.npz") for n, s in SPLITS.items()},
        "reference_ebm_sha256": sha(RUNS / "022_additive_tuning/selected_ebm.joblib"),
        "splits": {n: {k: str(v) if k == "cache" else v for k, v in s.items()} for n, s in SPLITS.items()},
        "top4": list(TOP4), "shuffle_seeds": list(SHUFFLES), "cohort": "training role only",
        "development_scored": False, "reserved_test_evaluated": False,
    }
    if not args.verify:
        cfg = OUT / "config.json"
        if cfg.exists():
            old = json.loads(cfg.read_text())
            drop = ("code_sha256", "run094_code_sha256")
            if {k: v for k, v in old.items() if k not in drop} != {k: v for k, v in config.items() if k not in drop}:
                raise ValueError("Configuration changed since cache was built")
        r094.write_json(cfg, config)
    if args.stage in ("heads", "all"):
        only = None
        if args.only:
            sp, f = args.only.split(":")
            only = (sp, int(f))
        stage_heads(d, only)
        if only:
            return
    if args.stage in ("analyze", "all"):
        res, frames = {}, []
        for name in SPLITS:
            res[name], fr = analyze_split(d, name)
            frames.append(fr)
        out = pd.concat(frames, ignore_index=True)
        res["decision"] = decide(res)
        res["bootstrap"] = {"draws": 2000, "seed": 42}
        pred_path = OUT / "predictions.csv"
        if args.verify:
            pd.testing.assert_frame_equal(out, pd.read_csv(pred_path))
            log("verify: predictions.csv reproduced exactly")
        else:
            out.to_csv(pred_path, index=False)
            r094.write_json(OUT / "metrics.json", res)
        for name in SPLITS:
            r = res[name]
            for pol, g in r["policy_vs_P_R"].items():
                log(name, pol, "vs P_R", {k: g[k] for k in ("diff_pp", "lo_pp", "hi_pp", "fixes", "breaks")})
            for pol, v in r["intervention"].items():
                log(name, pol, "full", {k: v["full"][k] for k in ("diff_pp", "fixes", "breaks")},
                    "top4", {k: v["top4"][k] for k in ("diff_pp", "fixes", "breaks")})
            for h, v in r["leakage"].items():
                log(name, "leakage", h, v["min_shuffle"], v["min"])
        log("decision", json.dumps(res["decision"]))


if __name__ == "__main__":
    main()
