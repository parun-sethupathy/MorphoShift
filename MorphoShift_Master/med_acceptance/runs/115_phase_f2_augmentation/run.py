"""Run 115: Phase F step 2, F2 augmentation on the 42 training days. See AMENDMENT.md (6 December 2026).

  run.py view NAME     library (v1) and Swin features of one view for all 27,385 training crops (resumable per chunk)
  run.py gate          estimator timing, baseline harness, 91.52 gate, baseline image-only head, full-pipeline noise03 baseline
  run.py f2            F2 estimators, 5-fold F2 glass-box and twin fits
  run.py score         every model on every view, metrics.json
  run.py report        REPORT.md
Only run 094 training crops are loaded. Earlier runs are imported read-only (-B). Every pickle/joblib/npz loaded here was written
by this run or is a project cache from earlier runs of this project (trusted, local).
"""
import gc
import importlib.util
import json
import os
import shutil
import sys
import time
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = RUNS.parents[2]
R105 = RUNS / "105_glass_box_ablation"
WORK = HERE / "work"
MODELS = WORK / "models"
G8_INPUTS = ("equiv_clean.npz", "equiv_noise03.npz", "g8_corr.json")
EVAL_VIEWS = ("clean", "noise03h", "noise03f", "defocus", "motion")
TRAIN_ROWS = ("clean", "noise_tr", "blur_tr")
BASE_F1, BASE_DROP = 91.52, 1.46
sys.path.insert(0, str(HERE))
import viewlib  # noqa: E402


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


_D = {}


def setup():
    """Heavy objects (Data, candidates, layout), built once per process."""
    if _D:
        return _D
    WORK.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    r105 = load("r105_115", R105 / "run.py")
    r105.HERE, r105.WORK, r105.MODELS = HERE, WORK, MODELS
    import hashlib
    for n in G8_INPUTS:
        src, dst = R105 / "work" / n, WORK / n
        if not dst.exists():
            shutil.copyfile(src, dst)
        assert hashlib.sha256(src.read_bytes()).hexdigest() == hashlib.sha256(dst.read_bytes()).hexdigest(), n
    D = r105.Data()
    cand = D.candidates()
    lay = r105.layout(D, True)
    assert len(lay["swap"]) == 1
    (j, (qc, _, replace)), = lay["swap"].items()
    assert replace and D.schema[j] == "FeretDiameter"
    _D.update(r105=r105, D=D, cand=cand, lay=lay, qc=qc, j=j, log=r105.log)
    return _D


def log(*a):
    setup()["log"](*a)


def jwrite(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def save_npz(path, **kw):
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez(tmp, **kw)
    os.replace(tmp, path)


# ------------------------------------------------------------------ views

def image_paths(D):
    m = pd.read_csv(RUNS / "004_image_manifest.csv")[["ROI", "archive_path"]].set_index("ROI").archive_path
    roi = np.asarray(D.d["roi"], dtype=str)
    return roi, m.loc[roi].to_numpy()


def stage_view(name):
    from multiprocessing import Pool
    S = setup()
    D = S["D"]
    roi, paths = image_paths(D)
    libf, xf = WORK / f"lib_{name}.npz", WORK / f"x_{name}.npz"
    t0 = time.time()
    if name in viewlib.NEW_VIEWS and not libf.exists():
        folder = WORK / f"chunks_{name}"
        folder.mkdir(exist_ok=True)
        with Pool(4) as pool:
            for c, s in enumerate(range(0, len(roi), 1000)):
                cp = folder / f"chunk_{c:03d}.npz"
                if cp.exists():
                    continue
                res = pool.map(viewlib.work, [(r, p, name) for r, p in zip(roi[s:s + 1000], paths[s:s + 1000])], chunksize=16)
                errs = [r[1] for r in res if r[1]]
                save_npz(cp, V1=np.asarray([r[0] for r in res], np.float32), errors=np.array(errs, dtype=str))
                log("view", name, "library chunk", c, f"{time.time() - t0:.0f}s errors={len(errs)}")
        parts = [np.load(folder / f"chunk_{c:03d}.npz") for c in range((len(roi) + 999) // 1000)]
        save_npz(libf, roi=roi, names=np.array(viewlib.lib.ALLN, dtype=str), V1=np.concatenate([p["V1"] for p in parts]),
                 errors=np.concatenate([p["errors"].astype(str) for p in parts]))
        log("view", name, "library done", f"{time.time() - t0:.0f}s")
    if not xf.exists():
        import torch
        from PIL import Image
        from torchvision.models import Swin_T_Weights
        sys.path.insert(0, str(RUNS / "023_grid_swin"))
        sys.path.insert(0, str(RUNS / "031_capture_stress"))
        from extract import encoder
        from stress import prepare
        net = encoder().features[:6].eval()
        tf = Swin_T_Weights.IMAGENET1K_V1.transforms()
        out, t1 = [], time.time()
        with torch.inference_mode():
            for s in range(0, len(roi), 64):
                imgs = [Image.fromarray(viewlib.perturb(viewlib.lib._open(p), r, name))
                        for r, p in zip(roi[s:s + 64], paths[s:s + 64])]
                b = torch.stack([prepare(im, tf) for im in imgs]).cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    g = net(b)
                sw = g.float().mean((1, 2)).cpu().numpy().astype(np.float16)
                dims = np.log1p([im.size for im in imgs]).astype(np.float16)
                out.append(np.column_stack((sw, dims)).astype(np.float32))
                if (s // 64) % 50 == 0:
                    log("view", name, "encode", s, f"{time.time() - t1:.0f}s")
        save_npz(xf, roi=roi, x=np.concatenate(out))
        log("view", name, "encode done", f"{time.time() - t1:.0f}s")


def stage_encode_check():
    """Does this run's encoder reproduce the run 008 clean features (200 training crops)?"""
    import torch
    from PIL import Image
    from torchvision.models import Swin_T_Weights
    S = setup()
    D = S["D"]
    sys.path.insert(0, str(RUNS / "023_grid_swin"))
    sys.path.insert(0, str(RUNS / "031_capture_stress"))
    from extract import encoder
    from stress import prepare
    roi, paths = image_paths(D)
    idx = np.sort(np.random.default_rng(115).choice(len(roi), 200, replace=False))
    net = encoder().features[:6].eval()
    tf = Swin_T_Weights.IMAGENET1K_V1.transforms()
    out = []
    with torch.inference_mode():
        for s in range(0, 200, 50):
            imgs = [Image.fromarray(viewlib.lib._open(paths[i])) for i in idx[s:s + 50]]
            b = torch.stack([prepare(im, tf) for im in imgs]).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                g = net(b)
            out.append(np.column_stack((g.float().mean((1, 2)).cpu().numpy().astype(np.float16),
                                        np.log1p([im.size for im in imgs]).astype(np.float16))).astype(np.float32))
    mine, ref = np.concatenate(out), D.d["x"][idx]
    r = {"max_abs_diff": float(np.abs(mine - ref).max()), "mean_abs_diff": float(np.abs(mine - ref).mean()),
         "ref_mean_abs": float(np.abs(ref).mean())}
    log("encode check vs run 008 features", r)
    return r


# ------------------------------------------------------------------ estimators (run 094 outer folds)

def outer_folds(D):
    return D.pilots.r094.folds(D.d)


def net_of(model):
    import torch
    n = torch.nn.Sequential(torch.nn.Linear(386, 256), torch.nn.GELU(), torch.nn.Linear(256, 128), torch.nn.GELU(),
                            torch.nn.Linear(128, 16))
    return n


def save_est(path, m):
    sd = {k: v.cpu().numpy() for k, v in m["network"].state_dict().items()}
    save_npz(path, center=m["center"], scale=m["scale"], minimum=m["minimum"], maximum=m["maximum"],
             **{"w_" + k.replace(".", "_"): v for k, v in sd.items()}, keys=np.array(list(sd), dtype=str))


def load_est(path):
    import torch
    z = np.load(path, allow_pickle=False)
    net = net_of(None)
    net.load_state_dict({str(k): torch.from_numpy(z["w_" + str(k).replace(".", "_")]) for k in z["keys"]})
    return {"network": net.cuda().eval(), "center": z["center"], "scale": z["scale"], "minimum": z["minimum"], "maximum": z["maximum"]}


def view_x(D, v):
    if v in ("clean", "noise03h"):
        return D.d["x"]
    z = np.load(WORK / f"x_{v}.npz")
    pos = pd.Series(np.arange(len(z["roi"])), index=z["roi"].astype(str)).loc[np.asarray(D.d["roi"], dtype=str)].to_numpy()
    return z["x"][pos]


def est_models(arm, TV):
    """Estimators for run 094 outer fold k and seed s, fitted on the rows of views TV of the fitting days."""
    S = setup()
    D, r094 = S["D"], S["D"].pilots.r094
    F = outer_folds(D)
    times = {}
    for k, (a, b, _) in enumerate(F):
        for seed in r094.SEEDS:
            p = WORK / "est" / f"{arm}_{k}_{seed}.npz"
            if p.exists():
                continue
            (WORK / "est").mkdir(exist_ok=True)
            x = np.concatenate([view_x(D, v)[a] for v in TV])
            y = np.tile(D.d["rec"][a, :16], (len(TV), 1))
            t = time.time()
            m = r094.fit_projection(x, y, seed, "wide", r094.DEVICE, 40)
            times[f"{k}_{seed}"] = round(time.time() - t, 1)
            save_est(p, m)
            log("estimator", arm, "outer fold", k, "seed", seed, "rows", len(x), f"{times[f'{k}_{seed}']}s")
    return times


def est_predict(arm, views):
    """est16[view]: (n,16) out-of-fold estimates, mean of the 3 seeds, held-out outer-fold rows only."""
    S = setup()
    D, r094 = S["D"], S["D"].pilots.r094
    F = outer_folds(D)
    out = {}
    for v in views:
        p = WORK / f"estimate_{arm}_{v}.npz"
        if p.exists():
            out[v] = np.load(p)["e"]
            continue
        x = view_x(D, v)
        e = np.full((len(x), 16), np.nan)
        for k, (a, b, _) in enumerate(F):
            e[b] = np.mean([r094.project(load_est(WORK / "est" / f"{arm}_{k}_{s}.npz"), x[b], r094.DEVICE) for s in r094.SEEDS], axis=0)
        assert np.isfinite(e).all()
        save_npz(p, e=e)
        out[v] = e
    return out


# ------------------------------------------------------------------ glass-box fold fits (run 105 matrices logic, stacked rows)

def library_view(v):
    S = setup()
    D, cand, qc = S["D"], S["cand"], S["qc"]
    if v in ("clean", "noise03h", "noise03f"):
        L = D.matrix((), "clean")[0] if v == "clean" else D.matrix((), "noise03")[0]
        return L, (cand[qc][0] if v == "clean" else cand[qc][1])
    z = np.load(WORK / f"lib_{v}.npz")
    pos = pd.Series(np.arange(len(z["roi"])), index=z["roi"].astype(str)).loc[np.asarray(D.d["roi"], dtype=str)].to_numpy()
    names = [str(s) for s in z["names"]]
    V = z["V1"][pos].astype(np.float64)
    L = np.column_stack([V[:, names.index(n)] for n in D.lnames])
    return np.where(np.isfinite(L), L, np.nan), np.where(np.isfinite(V[:, names.index(qc)]), V[:, names.index(qc)], np.nan)


def make_views(arm, views):
    """{view: dict(x, est, L, Q)}. For arm 'base' the clean estimates are run 094's cached ones (gate exactness)."""
    S = setup()
    D = S["D"]
    est_views = [v for v in views if v not in ("clean", "noise03h")]
    E = est_predict(arm, est_views) if est_views else {}
    out = {}
    for v in views:
        if v == "clean" or v == "noise03h":
            e = D.est[:, :16] if arm == "base" else est_predict(arm, ["clean"])["clean"]
        else:
            e = E[v]
        L, Q = library_view(v)
        out[v] = dict(x=view_x(D, v), est=e, L=L, Q=Q)
    return out


def build_fit(V, TV, k):
    S = setup()
    D, lay, j, r105 = S["D"], S["lay"], S["j"], S["r105"]
    a, _ = D.F[k]
    rec, keep = D.rec, lay["keep"]
    med = np.nanmedian(np.concatenate([V[v]["L"][a] for v in TV]), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    fill = float(np.nanmedian(np.concatenate([V[v]["Q"][a] for v in TV])))

    def rows(v, idx):
        fit23, est23 = rec[idx, :23].copy(), np.column_stack((V[v]["est"][idx], rec[idx, 16:23]))
        Lk = np.where(np.isnan(V[v]["L"][idx]), med, V[v]["L"][idx])
        q = np.where(np.isfinite(V[v]["Q"][idx]), V[v]["Q"][idx], fill)
        fit23[:, j], est23[:, j] = q, q
        return fit23, est23, Lk
    parts = [rows(v, a) for v in TV]
    Nf = np.vstack([np.column_stack((e[:, keep], L)) for _, e, L in parts])
    xs = np.vstack([V[v]["x"][a] for v in TV])
    reg = Ridge(alpha=1.0).fit(Nf, xs)
    resid = xs - reg.predict(Nf)
    pca = PCA(r105.KD, random_state=42).fit(resid)
    Xf = np.column_stack((np.vstack([np.column_stack((f[:, keep], L)) for f, _, L in parts]), pca.transform(resid)))
    ctx = dict(med=med, fill=fill, reg=reg, pca=pca)
    return Xf, np.tile(D.y[a], len(TV)), np.tile(D.pilots.r094.weights(D.y[a]), len(TV)), ctx


def build_assess(V, v, k, ctx):
    S = setup()
    D, lay, j = S["D"], S["lay"], S["j"]
    _, b = D.F[k]
    keep = lay["keep"]
    est23 = np.column_stack((V[v]["est"][b], D.rec[b, 16:23]))
    q = np.where(np.isfinite(V[v]["Q"][b]), V[v]["Q"][b], ctx["fill"])
    est23[:, j] = q
    L = np.where(np.isnan(V[v]["L"][b]), ctx["med"], V[v]["L"][b])
    N = np.column_stack((est23[:, keep], L))
    return np.column_stack((N, ctx["pca"].transform(V[v]["x"][b] - ctx["reg"].predict(N))))


def check_against_run105(V, k):
    """Baseline case must be array-identical to run 105 `matrices`."""
    S = setup()
    D, lay, cand, r105 = S["D"], S["lay"], S["cand"], S["r105"]
    _, _, Xf0, Xb0 = r105.matrices(D, k, lay, cand)
    Xf, _, _, ctx = build_fit(V, ("clean",), k)
    ok = np.array_equal(Xf, Xf0) and np.array_equal(build_assess(V, "clean", k, ctx), Xb0["clean"]) \
        and np.array_equal(build_assess(V, "noise03h", k, ctx), Xb0["noise03"])
    assert ok, f"fold {k}: matrices differ from run 105"
    return True


def fit_glass(tag, V, TV, check=False):
    S = setup()
    D, lay, r105 = S["D"], S["lay"], S["r105"]
    names, g = lay["names"], lay["group"]
    n = len(names)
    for k in range(len(D.F)):
        mp = MODELS / f"{tag}_{k}.joblib"
        if mp.exists():
            continue
        t0 = time.time()
        if check:
            check_against_run105(V, k)
        Xf, y, w, ctx = build_fit(V, TV, k)
        params = {"feature_names": names, "interactions": 3,
                  "exclude": [(i, j) for i, j in combinations(range(n), 2) if {g[names[i]], g[names[j]]} not in r105.ALLOWED]}
        m = clone(D.d["ref_ebm"]).set_params(**params)
        m.fit(Xf, y, sample_weight=w)
        assert all({g[names[t[0]]], g[names[t[1]]]} in r105.ALLOWED for t in m.term_features_ if len(t) == 2)
        r105.monotonize(m, lay)
        r105.check_binning(m, Xf)
        tmp = mp.with_suffix(".partial")
        joblib.dump({"model": m, **ctx, "TV": list(TV)}, tmp, compress=3)
        os.replace(tmp, mp)
        log("glass", tag, "fold", k, f"{time.time() - t0:.0f}s rows {len(y)} terms {len(m.term_features_)}")
        del m, Xf
        gc.collect()


def predict_glass(tag, V, views):
    """work/pred_{tag}_{view}.npz: out-of-fold probabilities, residual share, declared-curve violations, terms."""
    S = setup()
    D, lay, r105 = S["D"], S["lay"], S["r105"]
    n = len(D.y)
    todo = [v for v in views if not (WORK / f"pred_{tag}_{v}.npz").exists()]
    if not todo:
        return
    P = {v: np.full((n, 15), np.nan, np.float32) for v in todo}
    Sh = {v: np.full(n, np.nan) for v in todo}
    info = []
    for k in range(len(D.F)):
        B = joblib.load(MODELS / f"{tag}_{k}.joblib")  # written by this run
        m = B["model"]
        assert list(m.classes_) == list(D.classes)
        resid = set(range(len(lay["names"]) - r105.KD, len(lay["names"])))
        rmask = np.array([any(f in resid for f in t) for t in m.term_features_])
        _, b = D.F[k]
        for v in todo:
            X = build_assess(V, v, k, B)
            c = m.eval_terms(X)
            logits = m.intercept_ + c.sum(axis=1)
            z = np.exp(logits - logits.max(1, keepdims=True))
            P[v][b] = (z / z.sum(1, keepdims=True)).astype(np.float32)
            a_ = np.abs(c).sum(axis=2)
            Sh[v][b] = a_[:, rmask].sum(1) / np.maximum(a_.sum(1), 1e-12)
            if v == "clean":
                assert (np.asarray(D.classes)[logits.argmax(1)] == np.asarray(m.predict(X), dtype=str)).all()
        info.append({"n_terms": len(m.term_features_), "violations": r105.violations(m, lay).tolist(),
                     "terms": list(m.term_names_)})
    for v in todo:
        save_npz(WORK / f"pred_{tag}_{v}.npz", proba=P[v], share=Sh[v])
    jwrite(WORK / f"info_{tag}.json", info)


# ------------------------------------------------------------------ image-only (run 092 recipe)

def fit_twin(tag, TV):
    S = setup()
    D = S["D"]
    for k in range(len(D.F)):
        mp = MODELS / f"{tag}_{k}.joblib"
        if mp.exists():
            continue
        a, _ = D.F[k]
        t0 = time.time()
        x = np.concatenate([view_x(D, v)[a] for v in TV])
        y = np.tile(D.y[a], len(TV))
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42)).fit(x, y)
        tmp = mp.with_suffix(".partial")
        joblib.dump(m, tmp, compress=3)
        os.replace(tmp, mp)
        log("twin", tag, "fold", k, f"{time.time() - t0:.0f}s rows {len(y)} iters {m[-1].n_iter_}")


def predict_twin(tag, views):
    S = setup()
    D = S["D"]
    n = len(D.y)
    todo = [v for v in views if not (WORK / f"pred_{tag}_{v}.npz").exists()]
    if not todo:
        return
    P = {v: np.full((n, 15), np.nan, np.float32) for v in todo}
    for k in range(len(D.F)):
        m = joblib.load(MODELS / f"{tag}_{k}.joblib")  # written by this run
        assert list(m.classes_) == list(D.classes)
        _, b = D.F[k]
        for v in todo:
            P[v][b] = m.predict_proba(view_x(D, v)[b]).astype(np.float32)
    for v in todo:
        save_npz(WORK / f"pred_{tag}_{v}.npz", proba=P[v])


# ------------------------------------------------------------------ metrics

def macro_from_conf(C):
    tp = np.diagonal(C, axis1=-2, axis2=-1).astype(float)
    fp, fn = C.sum(-2) - tp, C.sum(-1) - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean(-1)


class Scorer:
    def __init__(self):
        D = setup()["D"]
        self.D, self.classes = D, list(D.classes)
        self.yi = pd.Series(np.arange(15), index=self.classes).loc[D.y].to_numpy()
        self.days = np.unique(D.days)
        self.di = pd.Series(np.arange(len(self.days)), index=self.days).loc[D.days].to_numpy()
        rng = np.random.default_rng(114)
        self.W = rng.multinomial(len(self.days), np.ones(len(self.days)) / len(self.days), size=2000).astype(float)
        self.cache = {}

    def conf(self, pred):
        C = np.zeros((len(self.days), 15, 15))
        np.add.at(C, (self.di, self.yi, pred), 1)
        return C

    def point(self, proba):
        pred = proba.argmax(1)
        y = self.yi
        C = self.conf(pred)
        f1c = macro_from_conf(C.sum(0)) * 100
        perclass = (macro_from_conf(C.sum(0)[None]) if False else None)
        tot = C.sum(0)
        tp = np.diag(tot)
        pcf1 = 2 * tp / np.maximum(2 * tp + (tot.sum(0) - tp) + (tot.sum(1) - tp), 1)
        recall = tp / np.maximum(tot.sum(1), 1)
        conf_ = proba.max(1)
        bins = np.minimum((conf_ * 15).astype(int), 14)
        correct = (pred == y).astype(float)
        ece = sum(abs(correct[bins == i].mean() - conf_[bins == i].mean()) * (bins == i).mean() for i in range(15) if (bins == i).any())
        hist_p, hist_t = np.bincount(pred, minlength=15), np.bincount(y, minlength=15)
        return {"macro_f1": round(float(f1c), 2), "accuracy": round(100 * float(correct.mean()), 2),
                "balanced_accuracy": round(100 * float(recall.mean()), 2), "ece_15": round(float(ece), 4),
                "bray_curtis": round(float(np.abs(hist_p - hist_t).sum() / (hist_p + hist_t).sum()), 4),
                "per_class_f1": {c: round(100 * float(v), 2) for c, v in zip(self.classes, pcf1)}}, C

    def draws(self, C):
        key = id(C)
        if key not in self.cache:
            self.cache[key] = (C, macro_from_conf(np.tensordot(self.W, C, axes=(1, 0))) * 100)
        return self.cache[key][1]


def interval(x):
    return [round(float(np.percentile(x, 2.5)), 2), round(float(np.percentile(x, 97.5)), 2)]


# ------------------------------------------------------------------ stages

def quick_f1(sc, proba):
    return sc.point(proba)[0]["macro_f1"]


def load_pred(tag, v):
    z = np.load(WORK / f"pred_{tag}_{v}.npz")
    return z["proba"], (z["share"] if "share" in z.files else None)


def stage_gate():
    S = setup()
    D = S["D"]
    g = {"stage": "gate", "date": time.strftime("%Y-%m-%d %H:%M"), "encode_check_vs_run008": stage_encode_check()}
    g["estimator_refit_seconds"] = est_models("base", ("clean",))
    log("estimator refit times", g["estimator_refit_seconds"])
    E = est_predict("base", ["clean", "noise03f"])
    d = np.abs(E["clean"] - D.est[:, :16])
    g["baseline_estimates_refit_vs_run094_cached_clean"] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean())}
    log("refit clean estimates vs cached", g["baseline_estimates_refit_vs_run094_cached_clean"])
    V = make_views("base", ["clean", "noise03h", "noise03f"])
    fit_glass("base", V, ("clean",), check=True)
    predict_glass("base", V, ["clean", "noise03h", "noise03f"])
    fit_twin("imgbase", ("clean",))
    predict_twin("imgbase", ["clean", "noise03f"])
    sc = Scorer()
    f = {"v2_clean": quick_f1(sc, load_pred("base", "clean")[0]), "v2_noise03_harness": quick_f1(sc, load_pred("base", "noise03h")[0]),
         "v2_noise03_full": quick_f1(sc, load_pred("base", "noise03f")[0]),
         "img_clean": quick_f1(sc, load_pred("imgbase", "clean")[0]), "img_noise03_full": quick_f1(sc, load_pred("imgbase", "noise03f")[0])}
    g["macro_f1"] = f
    g["v2_harness_noise03_drop"] = round(f["v2_clean"] - f["v2_noise03_harness"], 2)
    g["v2_full_pipeline_noise03_drop"] = round(f["v2_clean"] - f["v2_noise03_full"], 2)
    g["img_full_pipeline_noise03_drop"] = round(f["img_clean"] - f["img_noise03_full"], 2)
    g["passed"] = bool(abs(f["v2_clean"] - BASE_F1) <= 0.02 and abs(g["v2_harness_noise03_drop"] - BASE_DROP) <= 0.02)
    jwrite(WORK.parent / "gate.json", g)
    log("GATE", json.dumps(g))
    if not g["passed"]:
        log("GATE FAILED: stop, F2 is not scored")
        sys.exit(3)


def stage_f2():
    gate = json.loads((HERE / "gate.json").read_text())
    assert gate["passed"], "gate did not pass"
    S = setup()
    log("f2: estimator refit")
    t = est_models("f2", TRAIN_ROWS)
    log("f2 estimator fit seconds", t)
    V = make_views("f2", list(EVAL_VIEWS) + ["noise_tr", "blur_tr"])
    fit_glass("f2", V, TRAIN_ROWS)
    predict_glass("f2", V, EVAL_VIEWS)
    fit_twin("imgf2", TRAIN_ROWS)
    predict_twin("imgf2", ["clean", "noise03f", "defocus", "motion"])
    log("f2 fits and predictions done")


GLASS = ("v2base", "f2")
TAGS = {"v2base": "base", "f2": "f2", "img_base": "imgbase", "img_f2": "imgf2"}
VIEWS = {"v2base": EVAL_VIEWS, "f2": EVAL_VIEWS, "img_base": ("clean", "noise03f", "defocus", "motion"),
         "img_f2": ("clean", "noise03f", "defocus", "motion")}


def stage_score():
    S = setup()
    D = S["D"]
    gate = json.loads((HERE / "gate.json").read_text())
    Vb = make_views("base", list(EVAL_VIEWS))
    predict_glass("base", Vb, EVAL_VIEWS)
    predict_twin("imgbase", VIEWS["img_base"])
    sc = Scorer()
    M, CF, DR = {}, {}, {}
    for name, tag in TAGS.items():
        M[name] = {}
        for v in VIEWS[name]:
            proba, share = load_pred(tag, v)
            assert np.isfinite(proba).all()
            pt, C = sc.point(proba)
            CF[(name, v)], DR[(name, v)] = C, sc.draws(C)
            pt["macro_f1_interval"] = interval(DR[(name, v)])
            if share is not None:
                pt["mean_residual_share"] = round(float(share.mean()), 4)
            M[name][v] = pt
        for v in VIEWS[name]:
            if v != "clean":
                dd = DR[(name, "clean")] - DR[(name, v)]
                M[name][v]["drop"] = round(M[name]["clean"]["macro_f1"] - M[name][v]["macro_f1"], 2)
                M[name][v]["drop_interval"] = interval(dd)
        if name in GLASS:
            info = json.loads((WORK / f"info_{tag}.json").read_text())
            M[name]["structure"] = {"terms_by_fold": [i["n_terms"] for i in info],
                                    "declared_non_monotonic": int(sum((np.array(i["violations"]) == 1).sum() for i in info)),
                                    "declared_present": int(sum((np.array(i["violations"]) >= 0).sum() for i in info))}

    def diff(a, b, va, vb=None):
        vb = vb or va
        x = DR[(a, va)] - DR[(b, vb)]
        return {"diff_pp": round(M[a][va]["macro_f1"] - M[b][vb]["macro_f1"], 2), "interval": interval(x)}
    C = {"f2_minus_v2base": {v: diff("f2", "v2base", v) for v in EVAL_VIEWS},
         "img_f2_minus_img_base": {v: diff("img_f2", "img_base", v) for v in VIEWS["img_f2"]},
         "f2_minus_img_f2": {v: diff("f2", "img_f2", v) for v in VIEWS["img_f2"]},
         "v2base_minus_img_base": {v: diff("v2base", "img_base", v) for v in VIEWS["img_f2"]}}
    fair = {}
    for v in VIEWS["img_f2"]:
        x = (DR[("f2", v)] - DR[("v2base", v)]) - (DR[("img_f2", v)] - DR[("img_base", v)])
        pt = (M["f2"][v]["macro_f1"] - M["v2base"][v]["macro_f1"]) - (M["img_f2"][v]["macro_f1"] - M["img_base"][v]["macro_f1"])
        fair[v] = {"glass_box_gain_minus_twin_gain_pp": round(pt, 2), "interval": interval(x)}
    C["fairness_readout"] = fair
    dc = {}
    for nm, vv in (("harness_noise03", "noise03h"), ("full_noise03", "noise03f"), ("defocus", "defocus"), ("motion", "motion")):
        x = (DR[("f2", "clean")] - DR[("f2", vv)]) - (DR[("v2base", "clean")] - DR[("v2base", vv)])
        dc[nm] = {"f2_drop": M["f2"][vv]["drop"], "v2_drop": M["v2base"][vv]["drop"],
                  "drop_change_pp": round(M["f2"][vv]["drop"] - M["v2base"][vv]["drop"], 2), "interval": interval(x)}
    C["drop_change_f2_vs_v2"] = dc
    f, b = M["f2"], M["v2base"]
    g = C["f2_minus_v2base"]["clean"]
    s = f["structure"]
    base_h, base_f = b["noise03h"]["drop"], b["noise03f"]["drop"]
    A = {"1_clean_within_0.5_of_baseline_or_above": {"diff_pp": g["diff_pp"], "interval": g["interval"], "pass": bool(g["diff_pp"] >= -0.5)},
         "2a_harness_noise03_drop_not_larger": {"f2": f["noise03h"]["drop"], "baseline": base_h, "limit_1.46": BASE_DROP,
                                                "pass": bool(f["noise03h"]["drop"] <= BASE_DROP + 1e-9)},
         "2b_full_pipeline_noise03_drop_not_larger": {"f2": f["noise03f"]["drop"], "baseline": base_f,
                                                      "pass": bool(f["noise03f"]["drop"] <= base_f + 1e-9)},
         "3a_terms_at_most_53_every_fold": {"terms_by_fold": s["terms_by_fold"], "pass": bool(max(s["terms_by_fold"]) <= 53)},
         "3b_zero_non_monotonic_declared_curves": {"count": s["declared_non_monotonic"], "of": s["declared_present"],
                                                   "pass": bool(s["declared_non_monotonic"] == 0)},
         "3c_mean_residual_share_at_most_0.0655": {"f2": f["clean"]["mean_residual_share"], "baseline": b["clean"]["mean_residual_share"],
                                                   "pass": bool(f["clean"]["mean_residual_share"] <= 0.0655 + 1e-12)}}
    A["all_pass"] = bool(all(v["pass"] for v in A.values() if isinstance(v, dict)))
    A["switch_threshold_plus_1.0_lower_bound_above_0"] = bool(g["diff_pp"] >= 1.0 and g["interval"][0] > 0)
    A["verdict"] = ("F2 passes the adoption rule (replacement candidate for SYKE)" if A["all_pass"] else "no F2 model")
    out = {"run": "115_phase_f2_augmentation", "date": time.strftime("%Y-%m-%d"), "gate": gate, "models": M, "comparisons": C,
           "adoption": A, "configurations_tried": {"f2_glass_box": 1, "f2_twin": 1, "baseline_v2": 1, "baseline_image_only": 1},
           "interval_method": "paired day-clustered bootstrap, 2000 draws, seed 114, per-day confusion matrices",
           "n_crops": int(len(D.y)), "n_days": int(len(sc.days))}
    jwrite(HERE / "metrics.json", out)
    log("score done; verdict:", A["verdict"], "clean f2", f["clean"]["macro_f1"], "v2", b["clean"]["macro_f1"])


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "view":
        stage_view(sys.argv[2])
    else:
        {"gate": stage_gate, "f2": stage_f2, "score": stage_score}[st]()
