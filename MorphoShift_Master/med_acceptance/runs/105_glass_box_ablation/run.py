"""Run 105: glass-box ablation G1-G9 on the 42 training days. See AMENDMENT.md (5 December 2026).

  run.py gate       baseline refit; stops unless CV macro-F1 is 91.44 +/- 0.02
  run.py acc        G1-G4 configurations (resumable per fold)
  run.py nam        G5
  run.py corr       G8 part 1 correlations, then the swap configuration
  run.py saliency   G8 part 2
  run.py desc       G6, G7, G9 (numbers and figures)
  run.py combine    keep rules, combined model, decision rule
  run.py report     metrics.json and REPORT.md

Only run 094 training crops are loaded. Earlier run folders are imported read-only (run with -B).
Every joblib/pickle load is of a model this run wrote into work/models/ (or the frozen project bundle): trusted, local.
"""

import gc
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
WORK = HERE / "work"
MODELS = WORK / "models"
BASE_F1 = 91.44
KD = 4


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r103 = load("r103_105", RUNS / "103_measurement_repair" / "run.py")  # only Data, f1, drop_interval (nothing that logs)
ev = r103.ev
f1 = r103.f1
CHAETO = r103.CHAETO
CURV, CSPP = CHAETO


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(HERE / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_npz(path, **kw):
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def jwrite(path, value):
    ev.write_json(path, value)


def jread(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- declared lists

MONO = [("skel_end_pts", CSPP, 1), ("skel_end_pts", CURV, 1), ("Solidity", CSPP, -1), ("chain_width_minima", CURV, 1),
        ("FeretDiameter", "Pyramimonas_spp", -1), ("Area", "Cryptophyceae", -1),
        ("Eccentricity", "Leptocylindrus_spp", 1), ("Eccentricity", "Centric_diatoms", -1),
        ("Eccentricity", "Proboscia_spp._Rhizosolenia_spp", 1), ("Solidity", "Scrippsiella_acuminata_like", 1)]
SIZE = ["Area", "FeretDiameter", "MinorAxisLength", "estimated_biovolume"]
SHAPE = ["Eccentricity", "Solidity", "Extent", "Area_over_PerimeterSquared", *[f"efd_h{k}" for k in range(2, 9)],
         "efd_entropy", "mirror_asymmetry_over_span", "half_turn_asymmetry_over_span", "quarter_turn_asymmetry_over_span",
         "sym_rot_best_iou", "sym_mirror_best_iou"]
TEXTURE = ["texture_entropy", "texture_average_contrast", "texture_average_gray_level", "gray_level_skew",
           "grid_edge_density", "grid_edge_alignment", "contrast_vertical_reflection_difference",
           "contrast_horizontal_reflection_difference", "contrast_half_turn_difference", "contrast_quarter_turn_difference"]
ALLOWED = [{"SIZE", "SHAPE"}, {"SIZE", "CHAIN"}, {"SIZE", "TEXTURE"}, {"SHAPE", "CHAIN"}, {"CHAIN", "TEXTURE"}]


def group(name):
    if name in SIZE:
        return "SIZE"
    if name in SHAPE:
        return "SHAPE"
    if name in TEXTURE:
        return "TEXTURE"
    if name == "numBlobs" or name.startswith(("skel_", "chain_")) or name == "grid_repetition_strength":
        return "CHAIN"
    return None


S = {"s1": {"min_samples_leaf": 50, "max_bins": 64},
     "s2": {"min_samples_leaf": 200, "max_bins": 32, "max_interaction_bins": 16},
     "s3": {"min_samples_leaf": 50, "max_bins": 128, "outer_bags": 8, "smoothing_rounds": 500,
            "interaction_smoothing_rounds": 200}}
KS = (10, 15, 20, 30)


def spec(params=None, allowed=False, swap=False, select=None, mono=False, parent=None):
    """select = (kind, K) uses `parent`'s fold models; mono without refit post-processes `parent`'s fold models."""
    return {"params": params or {}, "allowed": allowed, "swap": swap, "select": select, "mono": mono, "parent": parent}


CONFIGS = {"base": spec(), "g1": spec(mono=True, parent="base")}
CONFIGS.update({f"top{k}": spec(select=("rank", k), parent="base") for k in KS})
CONFIGS.update({f"l1_{k}": spec(select=("l1", k), parent="base") for k in KS})
CONFIGS.update({t: spec(params=p) for t, p in S.items()})
CONFIGS["g4"] = spec(allowed=True)


# ---------------------------------------------------------------- data and matrices

class Data(r103.Data):
    def __init__(self):
        super().__init__()
        self.rec = self.d["rec"]
        self.schema = list(self.d["schema"])
        self.roi = np.asarray(self.d["roi"], dtype=str)

    def candidates(self):
        """Every measurement: {name: (clean, noise03)}. Direct inputs stay clean under noise03 (harness)."""
        out = {}
        n1, L1 = self.pilots.load_library(self.d)
        with np.load(r103.WORK / r103.CACHES["noise03"], allow_pickle=False) as z:
            r = pd.Series(np.arange(len(z["roi"])), index=z["roi"].astype(str)).loc[self.roi].to_numpy()
            v1n = [str(s) for s in z["v1_names"]]
            V1 = z["V1"][r].astype(np.float64)
        for i, n in enumerate(n1):
            out[n] = (L1[:, i].astype(np.float64), V1[:, v1n.index(n)])
        for j in range(16, 23):
            out[self.schema[j]] = (self.rec[:, j], self.rec[:, j])
        for n in self.new["clean"]:
            out[n] = (self.new["clean"][n], self.new["noise03"][n])
        eq = {}
        for tag in ("clean", "noise03"):
            with np.load(WORK / f"equiv_{tag}.npz", allow_pickle=False) as z:
                r = pd.Series(np.arange(len(z["roi"])), index=z["roi"].astype(str)).loc[self.roi].to_numpy()
                eq[tag] = {str(n): z["X"][r, i] for i, n in enumerate(z["names"])}
        for n in eq["clean"]:
            out[n] = (eq["clean"][n], eq["noise03"][n])
        return out


def swaps(D):
    """{estimated input index: (candidate, sign, replace_column)} from the G8 correlation table."""
    table = jread(WORK / "g8_corr.json")["inputs"]
    present = set(D.lnames) | set(D.schema[16:])
    out = {}
    for j, name in enumerate(D.schema[:16]):
        row = table[name]
        if not row["qualifies"]:
            continue
        c = row["best"]
        out[j] = (c, 1 if row["best_r"] > 0 else -1, c not in present)
        present.add(c)
    return out


def layout(D, use_swap):
    """Column names, the original name each column stands for, and the swap table."""
    sw = swaps(D) if use_swap else {}
    keep = [j for j in range(23) if not (j in sw and not sw[j][2])]
    names, orig, sign = [], {}, {}
    for j in keep:
        n = D.schema[j]
        col = sw[j][0] if j in sw else n
        names.append(col)
        orig[n] = col
        sign[n] = sw[j][1] if j in sw else 1
    names += list(D.lnames) + [f"residual_{i}" for i in range(KD)]
    for n in D.lnames:
        orig[n], sign[n] = n, 1
    for j, (c, s, replace) in sw.items():
        if not replace:  # the estimated input is dropped; the existing column stands for it
            orig[D.schema[j]], sign[D.schema[j]] = c, s
    group_of = {c: group(c) for c in names}
    for j, (c, _, replace) in sw.items():
        if replace:
            group_of[c] = group(D.schema[j])
    return {"names": names, "orig": orig, "sign": sign, "keep": keep, "swap": sw, "group": group_of}


def matrices(D, k, lay, cand=None):
    """Fold k: fitting matrix, {clean, noise03} assessment matrices. Copy of run 103 fit_config."""
    a, b = D.F[k]
    d, rec = D.d, D.rec
    Lc, _ = D.matrix((), "clean")
    Ln, _ = D.matrix((), "noise03")
    med = np.nanmedian(Lc[a], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Lk, Lnk = np.where(np.isnan(Lc), med, Lc), np.where(np.isnan(Ln), med, Ln)
    fit23, est23, estn23 = rec[:, :23].copy(), D.est.copy(), D.est.copy()
    for j, (c, _, replace) in lay["swap"].items():
        if not replace:
            continue
        v, vn = cand[c]
        m = np.nanmedian(v[a])
        v, vn = np.where(np.isfinite(v), v, m), np.where(np.isfinite(vn), vn, m)
        fit23[:, j], est23[:, j], estn23[:, j] = v, v, vn
    keep = lay["keep"]
    Nf = np.column_stack((est23[a][:, keep], Lk[a]))
    reg = Ridge(alpha=1.0).fit(Nf, d["x"][a])
    pca = PCA(KD, random_state=42).fit(d["x"][a] - reg.predict(Nf))
    Xf = np.column_stack((fit23[a][:, keep], Lk[a], pca.transform(d["x"][a] - reg.predict(Nf))))
    Xb = {}
    for view, e, L in (("clean", est23, Lk), ("noise03", estn23, Lnk)):
        N = np.column_stack((e[b][:, keep], L[b]))
        Xb[view] = np.column_stack((N, pca.transform(d["x"][b] - reg.predict(N))))
    assert Xf.shape[1] == len(lay["names"])
    return a, b, Xf, Xb


# ---------------------------------------------------------------- term selection, measures, post-processing

def rank_terms(m, Xf, K):
    c = np.abs(m.eval_terms(Xf)).sum(axis=2)
    return np.argsort(-c.mean(0), kind="stable")[:K]


def l1_terms(D, m, Xf, y, K):
    """Non-negative garrote on the full model's term contributions: one weight per term, L1 penalty, FISTA."""
    import torch
    classes = list(m.classes_)
    C = torch.tensor(m.eval_terms(Xf), dtype=torch.float32, device="cuda")
    b0 = torch.tensor(m.intercept_, dtype=torch.float32, device="cuda")
    yi = torch.tensor(pd.Series(np.arange(len(classes)), index=classes).loc[y].to_numpy(), device="cuda")
    sw = torch.tensor(D.pilots.r094.weights(y), dtype=torch.float32, device="cuda")

    def smooth(w):
        w = w.detach().requires_grad_(True)
        z = b0 + torch.einsum("ntk,t->nk", C, w)
        loss = (torch.nn.functional.cross_entropy(z, yi, reduction="none") * sw).mean()
        loss.backward()
        return float(loss), w.grad

    def solve(lam, iters=300):
        w = torch.ones(C.shape[1], device="cuda")
        v, t, step = w.clone(), 1.0, 1.0
        for _ in range(iters):
            fv, g = smooth(v)
            while True:
                nw = torch.clamp(v - step * g - step * lam, min=0)
                dw = nw - v
                with torch.no_grad():
                    fn = float((torch.nn.functional.cross_entropy(b0 + torch.einsum("ntk,t->nk", C, nw), yi,
                                                                  reduction="none") * sw).mean())
                if fn <= fv + float(g @ dw) + float(dw @ dw) / (2 * step) + 1e-7 or step < 1e-6:
                    break
                step /= 2
            nt = (1 + (1 + 4 * t * t) ** .5) / 2
            v = nw + (t - 1) / nt * (nw - w)
            moved = float((nw - w).abs().max())
            w, t, step = nw, nt, step * 1.5
            if moved < 1e-5:
                break
        return w.cpu().numpy()

    lo, hi = 1e-6, 1.0  # penalty bounds
    while (solve(hi) > 1e-8).sum() >= K:
        hi *= 4
    best = solve(lo)
    for _ in range(25):
        mid = float(np.sqrt(lo * hi))
        w = solve(mid)
        n = int((w > 1e-8).sum())
        if n >= K:
            lo, best = mid, w
        else:
            hi = mid
        if n == K:
            break
    chosen = np.argsort(-best, kind="stable")[:K]
    info = {"penalty": lo, "nonzero": int((best > 1e-8).sum())}
    del C
    torch.cuda.empty_cache()
    return chosen, info


def k90(c, logits):
    """Number of terms reaching 90% of the absolute contribution, for the predicted class and for the margin."""
    n = np.arange(len(logits))
    order = np.argsort(-logits, axis=1, kind="stable")
    out = []
    for v in (np.abs(c[n, :, order[:, 0]]), np.abs(c[n, :, order[:, 0]] - c[n, :, order[:, 1]])):
        s = np.cumsum(-np.sort(-v, axis=1), axis=1)
        out.append((s < 0.9 * s[:, -1:]).sum(1) + 1)
    return out


def roughness(m, Xf):
    q = np.arange(1, 65) / 65
    native, grid = [], []
    for i, t in enumerate(m.term_features_):
        if len(t) != 1:
            continue
        f = t[0]
        T = np.asarray(m.term_scores_[i])
        native.append(float((np.diff(T[1:-1], n=2, axis=0) ** 2).sum()))
        idx = np.searchsorted(m.bins_[f][0], np.quantile(Xf[:, f], q), side="right") + 1
        grid.append(float((np.diff(T[idx], n=2, axis=0) ** 2).sum()))
    return float(np.mean(native)), float(np.mean(grid))


def check_binning(m, X):
    i, t = next((i, t) for i, t in enumerate(m.term_features_) if len(t) == 1)
    x = X[:200]
    idx = np.searchsorted(m.bins_[t[0]][0], x[:, t[0]], side="right") + 1
    assert np.allclose(np.asarray(m.term_scores_[i])[idx], m.eval_terms(x)[:, i]), "binning mismatch"


def mono_terms(m, lay):
    """(pair row, term index, class index, direction) for every declared pair still in the model."""
    classes = list(m.classes_)
    where = {t: i for i, t in enumerate(m.term_features_)}
    out = []
    for r, (name, cls, direction) in enumerate(MONO):
        col = lay["orig"].get(name)
        if col is None:
            continue
        f = lay["names"].index(col)
        if (f,) in where:
            out.append((r, where[(f,)], classes.index(cls), direction * lay["sign"][name]))
    return out


def violations(m, lay):
    v = np.full(len(MONO), -1)  # -1: term not in the model
    for r, i, ci, direction in mono_terms(m, lay):
        s = np.asarray(m.term_scores_[i])[1:-1, ci]
        v[r] = int((direction * np.diff(s) < -1e-12).any())
    return v


def monotonize(m, lay):
    for _, i, ci, direction in mono_terms(m, lay):
        T = np.array(m.term_scores_[i])
        s = T[1:-1, ci]
        w = np.asarray(m.bin_weights_[i], float)[1:-1] + 1e-12
        T[1:-1, ci] = IsotonicRegression(increasing=bool(direction > 0)).fit_transform(np.arange(len(s)), s, sample_weight=w)
        m.term_scores_[i] = T


def assess(classes, c, intercept, residual_mask):
    logits = intercept + c.sum(axis=1)
    a = np.abs(c).sum(axis=2)
    share = a[:, residual_mask].sum(1) / np.maximum(a.sum(1), 1e-12)
    p = np.asarray(classes)[logits.argmax(1)].astype(str)
    return p, share, k90(c, logits)


# ---------------------------------------------------------------- EBM configurations

def fit_fold(D, tag, sp, k, cand):
    fp = WORK / f"fold_{tag}_{k}.npz"
    mp = MODELS / f"{tag}_{k}.joblib"
    if fp.exists() and mp.exists():
        return
    t0 = time.time()
    lay = layout(D, sp["swap"])
    a, b, Xf, Xb = matrices(D, k, lay, cand)
    y, names = D.y, lay["names"]
    n = len(names)
    info = {}
    if sp["mono"] and not sp["select"] and sp["parent"]:
        m = joblib.load(MODELS / f"{sp['parent']}_{k}.joblib")
        assert list(m.feature_names_in_) == names
        monotonize(m, lay)
    else:
        params = {"feature_names": names, "interactions": 3, **sp["params"]}
        if sp["allowed"]:
            g = lay["group"]
            params["exclude"] = [(i, j) for i, j in combinations(range(n), 2) if {g[names[i]], g[names[j]]} not in ALLOWED]
        if sp["select"]:
            kind, K = sp["select"]
            full = joblib.load(MODELS / f"{sp['parent']}_{k}.joblib")
            assert list(full.feature_names_in_) == names
            if kind == "rank":
                chosen = rank_terms(full, Xf, K)
            else:
                chosen, info = l1_terms(D, full, Xf, y[a], K)
            terms = [tuple(int(f) for f in full.term_features_[i]) for i in chosen]
            info["terms"] = [full.term_names_[i] for i in chosen]
            mains = {t[0] for t in terms if len(t) == 1}
            params["exclude"] = [(i,) for i in range(n) if i not in mains] or None
            params["interactions"] = [t for t in terms if len(t) == 2] or 0
            del full
        m = clone(D.d["ref_ebm"]).set_params(**params)
        m.fit(Xf, y[a], sample_weight=D.pilots.r094.weights(y[a]))
        if sp["select"]:
            assert len(m.term_features_) == sp["select"][1], (len(m.term_features_), info)
        if sp["allowed"]:
            g = lay["group"]
            assert all({g[names[t[0]]], g[names[t[1]]]} in ALLOWED for t in m.term_features_ if len(t) == 2)
        if sp["mono"]:
            monotonize(m, lay)
    check_binning(m, Xf)
    resid = set(range(n - KD, n))
    rmask = np.array([any(f in resid for f in t) for t in m.term_features_])
    out = {"rows": b}
    for view, X in Xb.items():
        c = m.eval_terms(X)
        p, share, (n90, n90m) = assess(m.classes_, c, m.intercept_, rmask)
        assert (p == np.asarray(m.predict(X), dtype=str)).all()
        out.update({view: p, f"share_{view}": share, f"k90_{view}": n90, f"k90m_{view}": n90m})
    rn, rg = roughness(m, Xf)
    out.update(n_terms=len(m.term_features_), terms=np.array(m.term_names_, dtype=str), rough_native=rn, rough_grid=rg,
               violations=violations(m, lay), info=json.dumps(info))
    tmp = mp.with_suffix(".partial")
    joblib.dump(m, tmp, compress=3)
    os.replace(tmp, mp)
    save_npz(fp, **out)
    log(tag, "fold", k, f"{time.time() - t0:.0f}s terms {len(m.term_features_)} clean", f1(y[b], out["clean"], D.classes),
        "noise03", f1(y[b], out["noise03"], D.classes))
    del m, Xf, Xb
    gc.collect()


def collect(D, tag):
    n = len(D.y)
    res = {v: np.empty(n, dtype=object) for v in ("clean", "noise03")}
    arr = {f"{q}_{v}": np.full(n, np.nan) for q in ("share", "k90", "k90m") for v in res}
    per = {q: [] for q in ("n_terms", "terms", "rough_native", "rough_grid", "violations", "info")}
    for k in range(len(D.F)):
        with np.load(WORK / f"fold_{tag}_{k}.npz", allow_pickle=False) as z:
            for v in res:
                res[v][z["rows"]] = z[v]
            for q in arr:
                arr[q][z["rows"]] = z[q]
            for q in per:
                if q in z.files:
                    per[q].append(z[q])
    assert all(v is not None for v in res["clean"])
    return res, arr, per


def summarise(D, tag):
    path = WORK / f"cfg_{tag}.json"
    y, days, classes = D.y, D.days, D.classes
    res, arr, per = collect(D, tag)
    c, n = res["clean"], res["noise03"]
    pc = f1_score(y, c, labels=classes, average=None, zero_division=0)
    o = {"config": tag, "cv_macro_f1": f1(y, c, classes), "accuracy": round(100 * float((c == y).mean()), 2),
         "noise03_macro_f1": f1(y, n, classes), "noise03_accuracy": round(100 * float((n == y).mean()), 2),
         "mean_residual_share": round(float(arr["share_clean"].mean()), 4),
         "mean_residual_share_noise03": round(float(arr["share_noise03"].mean()), 4),
         "n_terms": round(float(np.mean([int(v) for v in per["n_terms"]])), 1),
         "n_terms_by_fold": [int(v) for v in per["n_terms"]],
         "median_terms_90pct": float(np.median(arr["k90_clean"])),
         "median_terms_90pct_margin": float(np.median(arr["k90m_clean"])),
         "per_class_f1": {k: round(100 * float(v), 2) for k, v in zip(classes, pc)}}
    o["noise03_drop"] = round(o["cv_macro_f1"] - o["noise03_macro_f1"], 2)
    if per["rough_native"]:
        o["roughness_native"] = float(np.mean([float(v) for v in per["rough_native"]]))
        o["roughness_grid"] = float(np.mean([float(v) for v in per["rough_grid"]]))
        V = np.stack(per["violations"])
        o["declared_curves_present"] = int((V >= 0).sum())
        o["declared_curves_non_monotonic"] = int((V == 1).sum())
        o["non_monotonic_by_pair"] = {f"{m[0]} | {m[1]} | {'+' if m[2] > 0 else '-'}": int((V[:, i] == 1).sum())
                                      for i, m in enumerate(MONO)}
        o["terms_by_fold"] = [[str(s) for s in t] for t in per["terms"]]
        o["selection"] = [json.loads(str(s)) for s in per["info"]]
    if tag != "base":
        base, _, _ = collect(D, "base")
        o["gain_vs_base"] = ev.paired(y, c, base["clean"], days, classes)
        o["gain_vs_base"]["per_fold_pp"] = [round(f1(y[b], c[b], classes) - f1(y[b], base["clean"][b], classes), 2)
                                            for _, b in D.F]
        o["drop_change_vs_base"] = r103.drop_interval(D, c, n, base["clean"], base["noise03"])
    jwrite(path, o)
    log(tag, "done: F1", o["cv_macro_f1"], "drop", o["noise03_drop"], "terms", o["n_terms"], "k90", o["median_terms_90pct"],
        "share", o["mean_residual_share"], "rough", o.get("roughness_native"), o.get("roughness_grid"),
        "nonmono", o.get("declared_curves_non_monotonic"), o.get("gain_vs_base", {}).get("diff_pp"))
    return o


def run_config(D, tag, sp, cand=None):
    if (WORK / f"cfg_{tag}.json").exists():
        return jread(WORK / f"cfg_{tag}.json")
    for k in range(len(D.F)):
        fit_fold(D, tag, sp, k, cand)
    return summarise(D, tag)


def stage_gate(D):
    o = run_config(D, "base", CONFIGS["base"])
    got = o["cv_macro_f1"]
    with np.load(RUNS / "103_measurement_repair/work/cfg_base.npz", allow_pickle=False) as z:
        agree = float((z["clean"].astype(object) == collect(D, "base")[0]["clean"]).mean())
    g = {"cv_macro_f1": got, "expected": BASE_F1, "agreement_run103_base": agree, "noise03_drop": o["noise03_drop"],
         "passed": bool(abs(got - BASE_F1) <= .02)}
    jwrite(WORK / "gate.json", g)
    log("gate", g)
    if not g["passed"]:
        raise SystemExit("GATE FAILED: baseline not reproduced")


def stage_acc(D):
    for tag, sp in CONFIGS.items():
        run_config(D, tag, sp)


# ---------------------------------------------------------------- G5

def stage_nam(D):
    import torch
    r104 = load("r104_105", RUNS / "104_head_comparison" / "run.py")
    y, classes = D.y, np.asarray(D.classes)
    k_ = len(classes)
    lut = {c: i for i, c in enumerate(D.classes)}
    lay = layout(D, False)
    from sklearn.model_selection import GroupShuffleSplit

    class Sparse(r104.NA2M):
        def __init__(self, mains, pairs, k, width=32):
            torch.nn.Module.__init__(self)
            self.register_buffer("midx", torch.tensor(mains, dtype=torch.long))
            self.register_buffer("pairs", torch.tensor(pairs, dtype=torch.long).reshape(-1, 2))
            self.mains = self._net(len(mains), 1, width, k)
            self.inter = self._net(len(pairs), 2, width, k)
            self.bias = torch.nn.Parameter(torch.zeros(k))

        def forward(self, x):
            out = self.bias + self._run(self.mains, x[:, self.midx].T[:, :, None])
            if len(self.pairs):
                out = out + self._run(self.inter, x[:, self.pairs].permute(1, 0, 2))
            return out

    def train(X, yi, w, mains, pairs, epochs, val=None):
        torch.manual_seed(42)
        Xt = torch.tensor(X, dtype=torch.float32, device="cuda")
        yt, wt = torch.tensor(yi, device="cuda"), torch.tensor(w, dtype=torch.float32, device="cuda")
        net = (r104.NA2M(X.shape[1], pairs, k_) if mains is None else Sparse(mains, pairs, k_)).to("cuda")
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 60 * int(np.ceil(len(X) / 512)))
        scores = []
        for _ in range(epochs):
            net.train()
            for idx in torch.randperm(len(Xt), device="cuda").split(512):
                loss = (torch.nn.functional.cross_entropy(net(Xt[idx]), yt[idx], reduction="none") * wt[idx]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
            if val:
                scores.append(f1_score(val[1], r104.predict(net, val[0]), labels=np.arange(k_), average="macro",
                                       zero_division=0))
        return net, scores

    def fit(a, Xf, mains, pairs):
        yi = np.array([lut[c] for c in y[a]])
        tr, va = next(GroupShuffleSplit(1, test_size=0.15, random_state=42).split(Xf, yi, D.days[a]))

        def scaler(F):
            mu, sd = F.mean(0), F.std(0)
            sd = np.where(sd > 1e-9, sd, 1.0)
            return lambda z: np.clip((z - mu) / sd, -10, 10)

        s = scaler(Xf[tr])
        _, sc = train(s(Xf[tr]), yi[tr], D.pilots.r094.weights(y[a][tr]), mains, pairs, 60, val=(s(Xf[va]), yi[va]))
        best = int(np.argmax(sc)) + 1
        s = scaler(Xf)
        net, _ = train(s(Xf), yi, D.pilots.r094.weights(y[a]), mains, pairs, best)
        return net, s, best

    @torch.no_grad()
    def terms(net, Z):
        """(n, terms, classes) contributions: mains first, then pairs."""
        net.eval()
        out = []
        for part in torch.tensor(Z, dtype=torch.float32, device="cuda").split(2048):
            midx = net.midx if hasattr(net, "midx") else torch.arange(part.shape[1], device="cuda")
            blocks = [(net.mains, part[:, midx].T[:, :, None])]
            if len(net.pairs):
                blocks.append((net.inter, part[:, net.pairs].permute(1, 0, 2)))
            res = []
            for p, z in blocks:
                for j in range(0, 6, 2):
                    z = torch.bmm(z, p[j]) + p[j + 1][:, None, :]
                    if j < 4:
                        z = torch.relu(z)
                res.append(z)
            out.append(torch.cat(res).permute(1, 0, 2).cpu().numpy())
        return np.concatenate(out), net.bias.detach().cpu().numpy()

    for k in range(len(D.F)):
        todo = [t for t in ("nam", "nam_g1", "nam_top20") if not (WORK / f"fold_{t}_{k}.npz").exists()]
        if not todo:
            continue
        t0 = time.time()
        a, b, Xf, Xb = matrices(D, k, lay)
        with np.load(RUNS / f"104_head_comparison/work/fold_{k}.npz", allow_pickle=False) as z:
            pairs = z["pairs"].tolist()
        full = joblib.load(MODELS / f"base_{k}.joblib")
        top = [tuple(int(f) for f in full.term_features_[i]) for i in rank_terms(full, Xf, 20)]
        del full
        net, s, ep = fit(a, Xf, None, pairs)
        netT, sT, epT = fit(a, Xf, [t[0] for t in top if len(t) == 1], [list(t) for t in top if len(t) == 2])
        Zf = s(Xf)
        cf, _ = terms(net, Zf)
        w = D.pilots.r094.weights(y[a])
        isos = []
        for name, cls, direction in MONO:
            f, ci = lay["names"].index(name), lut[cls]
            iso = IsotonicRegression(increasing=bool(direction > 0), out_of_bounds="clip")
            iso.fit(Zf[:, f], cf[:, f, ci], sample_weight=w)
            isos.append((f, ci, iso))
        for tag in todo:
            nt, sc, epochs = (netT, sT, epT) if tag == "nam_top20" else (net, s, ep)
            out = {"rows": b, "info": json.dumps({"epochs": epochs})}
            for view, X in Xb.items():
                Z = sc(X)
                c, bias = terms(nt, Z)
                if tag == "nam_g1":
                    for f, ci, iso in isos:
                        c[:, f, ci] = iso.predict(Z[:, f])
                if tag == "nam_top20":
                    feats = [(int(f),) for f in nt.midx.cpu()] + [tuple(p) for p in nt.pairs.cpu().tolist()]
                else:
                    feats = [(f,) for f in range(X.shape[1])] + [tuple(p) for p in pairs]
                rmask = np.array([any(f >= X.shape[1] - KD for f in t) for t in feats])
                p, share, (n90, n90m) = assess(classes, c, bias, rmask)
                out.update({view: p, f"share_{view}": share, f"k90_{view}": n90, f"k90m_{view}": n90m})
            out["n_terms"] = len(feats)
            save_npz(WORK / f"fold_{tag}_{k}.npz", **out)
            log(tag, "fold", k, f"{time.time() - t0:.0f}s epochs {epochs} clean", f1(y[b], out["clean"], D.classes),
                "noise03", f1(y[b], out["noise03"], D.classes))
        del net, netT
        torch.cuda.empty_cache()
    for tag in ("nam", "nam_g1", "nam_top20"):
        if not (WORK / f"cfg_{tag}.json").exists():
            summarise(D, tag)
    pred = collect(D, "nam")[0]["clean"]
    ref = np.empty(len(y), dtype=object)
    for k in range(len(D.F)):
        with np.load(RUNS / f"104_head_comparison/work/fold_{k}.npz", allow_pickle=False) as z:
            ref[z["rows"]] = z["nam"]
    jwrite(WORK / "nam_reference.json", {"agreement_with_run104_nam": float((pred == ref).mean()),
                                         "run104_macro_f1": f1(y, ref, D.classes),
                                         "here_macro_f1": f1(y, pred, D.classes)})
    log("nam reference", jread(WORK / "nam_reference.json"))


# ---------------------------------------------------------------- G8

def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return 0.0
    return float(np.corrcoef(a[m], b[m])[0, 1])


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return pearson(pd.Series(a[m]).rank().to_numpy(), pd.Series(b[m]).rank().to_numpy())


def stage_corr(D):
    cand = D.candidates()
    path = WORK / "g8_corr.json"
    if not path.exists():
        out = {}
        for j, name in enumerate(D.schema[:16]):
            e = D.est[:, j]
            r = {c: pearson(e, v[0]) for c, v in cand.items()}
            top = sorted(r, key=lambda c: -abs(r[c]))[:5]
            best = top[0]
            out[name] = {"best": best, "best_r": round(r[best], 4), "qualifies": bool(abs(r[best]) >= .9),
                         "estimate_vs_recorded_r": round(pearson(e, D.rec[:, j]), 4),
                         "top5": [{"candidate": c, "r_estimate": round(r[c], 4),
                                   "spearman_estimate": round(spearman(e, cand[c][0]), 4),
                                   "r_recorded": round(pearson(D.rec[:, j], cand[c][0]), 4),
                                   "nan_rate": round(float(np.mean(~np.isfinite(cand[c][0]))), 4),
                                   "r_noise03_vs_clean": round(pearson(cand[c][0], cand[c][1]), 4)} for c in top]}
            log("g8", name, "best", best, out[name]["best_r"])
        jwrite(path, {"n_candidates": len(cand), "inputs": out})
    sw = swaps(D)
    log("g8 swaps", {D.schema[j]: v for j, v in sw.items()})
    if sw:
        run_config(D, "g8", spec(swap=True), cand)


def stage_saliency(D):
    path = WORK / "g8_saliency.json"
    if path.exists():
        return
    import torch
    from PIL import Image
    from scipy import ndimage as ndi
    from torchvision.models import Swin_T_Weights
    equiv = load("equiv_105", HERE / "equiv.py")
    v3 = equiv.v3
    prior = ev.prior
    models = ev.load_models()
    ensemble = models["ensemble"]
    for e in ensemble:
        e["network"].to("cuda").eval()
    net = prior.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    df = equiv.lib.load_train()
    where = pd.Series(np.arange(len(df)), index=df.ROI)
    pick = np.sort(np.random.default_rng(42).choice(len(D.roi), 500, replace=False))
    rows = df.iloc[where.loc[D.roi[pick]].to_numpy()]
    acc, check = [], []
    for s in range(0, 500, 8):
        block = rows.iloc[s:s + 8]
        images = [Image.fromarray(equiv.lib._open(p)) for p in block.archive_path]
        batch = torch.stack([prior.prepare(im, transform) for im in images]).cuda().requires_grad_(True)
        grid = net(batch)  # (B, 14, 14, C)
        dims = torch.tensor(np.log1p([im.size for im in images]), dtype=torch.float32, device="cuda")
        pooled = grid.mean((1, 2))
        leaf = pooled.detach().requires_grad_(True)

        def outputs(p):
            inp = torch.cat((p, dims), 1)
            return torch.stack([e["network"](inp) for e in ensemble]).mean(0)  # standardised outputs

        out = outputs(leaf)
        cam = torch.zeros((len(block), *grid.shape[1:3]), device="cuda")
        gxi = torch.zeros((len(block), 224, 224), device="cuda")
        n_out = out.shape[1]
        assert n_out == 16
        for j in range(n_out):
            gp, = torch.autograd.grad(out[:, j].sum(), leaf, retain_graph=True)
            c = torch.relu(torch.einsum("bhwc,bc->bhw", grid.detach(), gp))
            cam += c / c.sum((1, 2), keepdim=True).clamp_min(1e-12) / n_out
            gi, = torch.autograd.grad(pooled, batch, grad_outputs=gp, retain_graph=True)
            g = (gi * batch.detach()).abs().sum(1)
            gxi += g / g.sum((1, 2), keepdim=True).clamp_min(1e-12) / n_out
        up = torch.nn.functional.interpolate(cam[:, None], size=(224, 224), mode="bilinear", align_corners=False)[:, 0]
        up, gx = up.detach().cpu().numpy(), gxi.cpu().numpy()
        if s == 0:
            ref = prior.encode(images, net, transform)
            check.append(float(np.abs(np.column_stack((pooled.detach().cpu().numpy(), dims.cpu().numpy())) - ref).max()))
        for i, (roi, p) in enumerate(zip(block.ROI, block.archive_path)):
            gray = equiv.lib._open(p)
            g = v3.geometry(gray)
            if g is None or cam[i].sum() <= 0:
                acc.append({"ROI": roi, "valid": False})
                continue
            h, w = gray.shape
            side = int(np.ceil(max(w, h) * 1.12))
            canvas = Image.new("L", (side, side), 0)
            canvas.paste(Image.fromarray(g["solid"].astype(np.uint8) * 255), ((side - w) // 2, (side - h) // 2))
            mask = np.asarray(canvas.resize((232, 232), Image.BILINEAR).crop((4, 4, 228, 228))) >= 128
            wide = ndi.binary_dilation(mask, iterations=16)
            r = {"ROI": roi, "valid": bool(mask.any()), "area": float(mask.mean()), "area_dil": float(wide.mean())}
            for name, sal in (("cam", up[i]), ("gxi", gx[i])):
                tot = max(float(sal.sum()), 1e-12)
                r[name] = float(sal[mask].sum()) / tot
                r[name + "_dil"] = float(sal[wide].sum()) / tot
            acc.append(r)
        if s % 80 == 0:
            log("saliency", s + len(block), "/ 500")
    t = pd.DataFrame(acc)
    t.to_csv(WORK / "g8_saliency.csv", index=False)
    t = t[t.valid.astype(bool)]
    out = {"n": 500, "n_valid": int(len(t)), "estimator_input_check_max_abs_diff_vs_frozen_encode": check[0],
           "mask_area_share_mean": round(float(t.area.mean()), 4), "mask_area_share_dilated_mean": round(float(t.area_dil.mean()), 4)}
    for name in ("cam", "gxi"):
        for sfx, area in (("", "area"), ("_dil", "area_dil")):
            v = t[name + sfx]
            out[name + sfx] = {"inside_mean": round(float(v.mean()), 4), "inside_median": round(float(v.median()), 4),
                               "ratio_to_area_median": round(float((v / t[area].clip(lower=1e-6)).median()), 3),
                               "share_of_crops_above_chance": round(float((v > t[area]).mean()), 4)}
    jwrite(path, out)
    log("saliency done", out)


# ---------------------------------------------------------------- G6, G7, G9

def named_inputs(D, k):
    lay = layout(D, False)
    a, b, Xf, Xb = matrices(D, k, lay)
    return a, b, Xf[:, :46], Xb["clean"][:, :46], lay["names"][:46]


def card(Xf, t, names):
    """Points card for a binary target. Returns (conditions, points, threshold)."""
    q = np.quantile(Xf, [.1, .25, .5, .75, .9], axis=0)
    conds, seen, cols = [], set(), []
    for j in range(Xf.shape[1]):
        for v in q[:, j]:
            col = Xf[:, j] > v
            key = (j, float(v))
            if key in seen or not 0 < col.mean() < 1:
                continue
            seen.add(key)
            conds.append((j, float(v)))
            cols.append(col)
    B = np.column_stack(cols).astype(np.float64)
    best = None
    for C in np.logspace(-5, 0, 31):
        m = LogisticRegression(l1_ratio=1.0, solver="liblinear", class_weight="balanced", C=C, random_state=42,
                               max_iter=1000).fit(B, t)
        nz = int((m.coef_[0] != 0).sum())
        if nz > 8:
            break
        if nz and (best is None or nz > best[0]):
            best = (nz, m.coef_[0].copy())
    coef = best[1]
    pts = np.round(5 * coef / np.abs(coef).max()).astype(int)
    use = np.flatnonzero(pts)
    score = B[:, use] @ pts[use]
    cuts = np.unique(score)
    thr = max(cuts, key=lambda c: f1_score(t, score >= c, zero_division=0))
    return [conds[i] for i in use], pts[use], int(thr)


def apply_card(X, conds, pts):
    return sum(p * (X[:, j] > v) for (j, v), p in zip(conds, pts))


CARD_CLASSES = [CURV, CSPP, "Leptocylindrus_spp", "Thalassiosira_gravida", "Tenuicylindrus_belgicus"]


def stage_desc(D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    equiv = load("equiv_105", HERE / "equiv.py")
    df = equiv.lib.load_train().set_index("ROI")
    image = lambda i: equiv.lib._open(df.archive_path[D.roi[i]])  # noqa: E731
    y, classes = D.y, D.classes
    base = jread(WORK / "cfg_base.json")

    if not (WORK / "g6.json").exists():
        pred = {c: np.zeros(len(y), bool) for c in CARD_CLASSES}
        for k in range(len(D.F)):
            a, b, Xf, Xb, names = named_inputs(D, k)
            for c in CARD_CLASSES:
                conds, pts, thr = card(Xf, y[a] == c, names)
                pred[c][b] = apply_card(Xb, conds, pts) >= thr
            log("g6 fold", k)
        lay = layout(D, False)
        lc, _ = D.matrix((), "clean")
        lc = np.where(np.isnan(lc), np.nanmedian(lc, axis=0), lc)
        Xall, names = np.column_stack((D.rec[:, :23], lc)), lay["names"][:46]
        out, rows = {}, []
        for c in CARD_CLASSES:
            conds, pts, thr = card(Xall, y == c, names)
            v = round(100 * float(f1_score(y == c, pred[c], zero_division=0)), 2)
            out[c] = {"scorecard_f1_cv": v, "full_model_f1_cv": base["per_class_f1"][c],
                      "gap_pp": round(v - base["per_class_f1"][c], 2), "threshold": thr,
                      "conditions": [{"measurement": names[j], "above": float(f"{t:.4g}"), "points": int(p)}
                                     for (j, t), p in zip(conds, pts)]}
        jwrite(WORK / "g6.json", out)
        fig, axs = plt.subplots(len(out), 1, figsize=(8.5, 2.7 * len(out)))
        for ax, (c, o) in zip(axs, out.items()):
            ax.axis("off")
            cells = [[f"{r['measurement']} > {r['above']}", f"{r['points']:+d}"] for r in
                     sorted(o["conditions"], key=lambda r: -r["points"])]
            t = ax.table(cellText=cells, colLabels=["condition", "points"], colWidths=[.8, .2], loc="center", cellLoc="left")
            t.auto_set_font_size(False)
            t.set_fontsize(8)
            ax.set_title(f"{c}: call it if total >= {o['threshold']}   (CV F1 {o['scorecard_f1_cv']} "
                         f"vs full model {o['full_model_f1_cv']})", fontsize=9)
        fig.tight_layout()
        fig.savefig(HERE / "work" / "g6_scorecard.png", dpi=160)
        plt.close(fig)
        log("g6 done", {c: (o["scorecard_f1_cv"], o["full_model_f1_cv"]) for c, o in out.items()})

    if not (WORK / "g7.json").exists():
        nn = np.zeros((len(y), 5), int)
        for k in range(len(D.F)):
            a, b, Xf, Xb, _ = named_inputs(D, k)
            # neighbours are compared on the same representation as queries: run 094 estimates + direct + library
            lc, _n = D.matrix((), "clean")
            med = np.nanmedian(lc[a], axis=0)
            Fa = np.column_stack((D.est[a], np.where(np.isnan(lc), med, lc)[a]))
            mid = np.median(Fa, axis=0)
            iqr = np.subtract(*np.quantile(Fa, [.75, .25], axis=0))
            iqr = np.where(iqr > 1e-12, iqr, 1.0)
            z = lambda M: torch.tensor(np.clip((M - mid) / iqr, -10, 10), dtype=torch.float32, device="cuda")  # noqa: E731
            A, Q = z(Fa), z(Xb)
            for s in range(0, len(b), 512):
                idx = torch.cdist(Q[s:s + 512], A).topk(5, largest=False).indices.cpu().numpy()
                nn[b[s:s + 512]] = a[idx]
        same = y[nn] == y[:, None]
        out = {}
        for name, v in (("top1_same_label", same[:, 0]), ("top5_any_same_label", same.any(1)),
                        ("top5_same_label_share", same.mean(1))):
            per = {c: float(v[y == c].mean()) for c in classes}
            out[name] = {"overall_pct": round(100 * float(v.mean()), 2),
                         "class_mean_pct": round(100 * float(np.mean(list(per.values()))), 2),
                         "per_class_pct": {c: round(100 * p, 2) for c, p in per.items()}}
        res = collect(D, "base")[0]["clean"]
        out["top1_same_as_model_prediction_pct"] = round(100 * float((y[nn[:, 0]] == res).mean()), 2)
        jwrite(WORK / "g7.json", out)
        save_npz(WORK / "g7_neighbours.npz", roi=D.roi, neighbours=nn)
        pick = np.random.default_rng(42).choice(len(y), 6, replace=False)
        fig, axs = plt.subplots(6, 2, figsize=(7, 15))
        for row, i in zip(axs, pick):
            for ax, j, t in ((row[0], i, "query"), (row[1], nn[i, 0], "nearest")):
                ax.imshow(image(j), cmap="gray", vmin=0, vmax=255)
                ax.axis("off")
                ax.set_title(f"{t}: {y[j][:30]}\n{D.days[j]}", fontsize=7)
        fig.tight_layout()
        fig.savefig(WORK / "g7_examples.png", dpi=110)
        plt.close(fig)
        log("g7 done", {k: v["overall_pct"] for k, v in out.items() if isinstance(v, dict)})

    if not (WORK / "g9.json").exists():
        models = ev.load_models()
        b = models["bundle"]
        lc, _ = D.matrix((), "clean")
        L = np.where(np.isnan(lc), b["library_fill_median"], lc)
        R = b["pca"].transform(D.d["x"] - b["ridge"].predict(np.column_stack((D.est, L))))
        series = {f"est:{n}": D.est[:, j] for j, n in enumerate(D.schema[:16])}
        series.update({f"rec:{n}": D.rec[:, j] for j, n in enumerate(D.schema[:16])})
        series.update({n: v[0] for n, v in D.candidates().items()})
        series.update({"log_crop_width": D.d["x"][:, -2].astype(float), "log_crop_height": D.d["x"][:, -1].astype(float)})
        out = {"explained_residual_variance_ratio": np.round(b["pca"].explained_variance_ratio_, 4).tolist()}
        for p in range(KD):
            rows = [{"measurement": n, "pearson": round(pearson(R[:, p], v), 3), "spearman": round(spearman(R[:, p], v), 3)}
                    for n, v in series.items()]
            rows.sort(key=lambda r: -max(abs(r["pearson"]), abs(r["spearman"])))
            order = np.argsort(R[:, p], kind="stable")
            info = {"top_correlations": rows[:15]}
            for side, idx in (("high", order[::-1][:25]), ("low", order[:25])):
                info[side + "_class_counts"] = pd.Series(y[idx]).value_counts().to_dict()
                med = {n: float(np.nanmedian(series[n][idx])) for n in ("log_crop_width", "log_crop_height")}
                info[side + "_median_log_crop"] = med
                fig, axs = plt.subplots(5, 5, figsize=(11, 11))
                for ax, i in zip(axs.ravel(), idx):
                    ax.imshow(image(i), cmap="gray", vmin=0, vmax=255)
                    ax.axis("off")
                    ax.set_title(f"{y[i][:22]} {R[i, p]:.2f}", fontsize=7)
                fig.suptitle(f"residual_{p}: 25 {side}est scores")
                fig.tight_layout()
                fig.savefig(WORK / f"g9_pc{p}_{side}.png", dpi=80)
                plt.close(fig)
            out[f"residual_{p}"] = info
            log("g9 pc", p, [(r["measurement"], r["pearson"]) for r in rows[:4]])
        jwrite(WORK / "g9.json", out)


# ---------------------------------------------------------------- combination

def verdicts(D):
    r = {t: jread(WORK / f"cfg_{t}.json") for t in CONFIGS}
    b = r["base"]
    gain = lambda o: o["gain_vs_base"]["diff_pp"]  # noqa: E731
    v = {}
    g1 = r["g1"]
    v["G1"] = {"kept": bool(gain(g1) >= -.3 and g1["declared_curves_non_monotonic"] < b["declared_curves_non_monotonic"]),
               "gain": gain(g1), "non_monotonic": [b["declared_curves_non_monotonic"], g1["declared_curves_non_monotonic"]]}
    tags = [f"{p}{k}" for k in KS for p in ("top", "l1_")]
    within = [t for t in tags if gain(r[t]) >= -.5]
    pick = None
    if within:
        kmin = min(int(r[t]["n_terms"]) for t in within)
        pick = max((t for t in within if int(r[t]["n_terms"]) == kmin), key=lambda t: r[t]["cv_macro_f1"])
    v["G2"] = {"kept": bool(pick and r[pick]["n_terms"] <= .7 * b["n_terms"]), "config": pick,
               "within_0.5": within, "full_terms": b["n_terms"]}
    rows = {}
    for t in S:
        o = r[t]
        dn = 1 - o["roughness_native"] / b["roughness_native"]
        dg = 1 - o["roughness_grid"] / b["roughness_grid"]
        rows[t] = {"gain": gain(o), "roughness_native_cut": round(dn, 3), "roughness_grid_cut": round(dg, 3),
                   "passes": bool(gain(o) >= -.3 and dn >= .3 and dg >= .3)}
    ok = [t for t in S if rows[t]["passes"]]
    v["G3"] = {"kept": bool(ok), "config": min(ok, key=lambda t: r[t]["roughness_native"]) if ok else None, "settings": rows}
    v["G4"] = {"kept": bool(gain(r["g4"]) >= -.3), "gain": gain(r["g4"])}
    sw = swaps(D)
    if sw:
        o = jread(WORK / "cfg_g8.json")
        v["G8"] = {"kept": bool(gain(o) >= -.3), "gain": gain(o), "replaced": len(sw),
                   "swaps": {D.schema[j]: {"measurement": c, "sign": s, "estimated_input_removed_only": not rep}
                             for j, (c, s, rep) in sw.items()}}
    else:
        v["G8"] = {"kept": False, "replaced": 0, "swaps": {}}
    nams = {t: jread(WORK / f"cfg_{t}.json") for t in ("nam", "nam_g1", "nam_top20")}
    v["G5"] = {"kept": False, "head_switch_rule_met": [t for t, o in nams.items() if gain(o) >= 1.0],
               "gains": {t: gain(o) for t, o in nams.items()}}
    return v


def stage_combine(D):
    v = verdicts(D)
    kept = [g for g in ("G1", "G2", "G3", "G4", "G8") if v[g]["kept"]]
    log("kept", kept, "G5 head rule met", v["G5"]["head_switch_rule_met"])
    if v["G5"]["head_switch_rule_met"]:
        raise SystemExit("A NAM met the head rule: combination with a NAM head needs a manual stage")
    out = {"verdicts": v, "kept": kept}
    if not kept:
        out.update(combination=None, adopted=False, reason="no item passed its keep rule")
        jwrite(WORK / "combine.json", out)
        return
    cand = D.candidates() if "G8" in kept else None
    params = dict(S[v["G3"]["config"]]) if "G3" in kept else {}
    mono, swap, allowed = "G1" in kept, "G8" in kept, "G4" in kept
    if len(kept) == 1:
        tag = {"G1": "g1", "G2": v["G2"]["config"], "G3": v["G3"]["config"], "G4": "g4", "G8": "g8"}[kept[0]]
    elif "G2" in kept:
        kind, K = ("rank" if v["G2"]["config"].startswith("top") else "l1"), int(re.sub(r"^(top|l1_)", "", v["G2"]["config"]))
        parent = "base"
        if params or swap or allowed:
            parent = "combo_full"
            run_config(D, parent, spec(params, allowed, swap), cand)
        tag = "combo"
        run_config(D, tag, spec(params, False, swap, (kind, K), mono, parent), cand)
    else:
        tag = "combo"
        if params or swap or allowed:
            run_config(D, tag, spec(params, allowed, swap, mono=mono), cand)
        else:
            run_config(D, tag, CONFIGS["g1"])
    o, b = jread(WORK / f"cfg_{tag}.json"), jread(WORK / "cfg_base.json")
    nsw = v["G8"]["replaced"] if swap else 0
    better = {"fewer_terms": bool(o["n_terms"] < b["n_terms"]),
              "smoother": bool(o["roughness_native"] <= .7 * b["roughness_native"]
                               and o["roughness_grid"] <= .7 * b["roughness_grid"]),
              "fewer_non_monotonic_declared_curves": bool(o["declared_curves_non_monotonic"] < b["declared_curves_non_monotonic"]),
              "fewer_estimated_inputs": bool(nsw > 0), "estimated_inputs": 16 - nsw}
    rule = {"within_0.5": bool(o["cv_macro_f1"] >= b["cv_macro_f1"] - .5),
            "noise_drop_not_worse": bool(o["noise03_drop"] <= b["noise03_drop"]),
            "more_readable": bool(any(better[k] for k in ("fewer_terms", "smoother", "fewer_non_monotonic_declared_curves",
                                                          "fewer_estimated_inputs"))),
            "readability": better}
    out.update(combination=tag, spec={"params": params, "mono": mono, "swap": swap, "allowed_pairs": allowed,
                                      "select": v["G2"]["config"] if "G2" in kept else None},
               rule=rule, adopted=bool(rule["within_0.5"] and rule["noise_drop_not_worse"] and rule["more_readable"]))
    jwrite(WORK / "combine.json", out)
    log("combination", tag, o["cv_macro_f1"], o["noise03_drop"], rule, "adopted", out["adopted"])


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    stage = sys.argv[1]
    if stage == "report":
        load("report_105", HERE / "report.py").main(sys.modules[__name__])
    else:
        D = Data()
        {"gate": stage_gate, "acc": stage_acc, "nam": stage_nam, "corr": stage_corr, "saliency": stage_saliency,
         "desc": stage_desc, "combine": stage_combine}[stage](D)
