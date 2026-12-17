"""Run 107: NA2M tuning under nested day-grouped CV on the 42 training days. See AMENDMENT.md (6 December 2026).

  run.py gate        config 0, seed 42, outer folds; stops unless pooled CV macro-F1 is 91.85 +/- 0.05
  run.py pairs20     EBM with 20 interactions on each outer fold's fitting rows
  run.py inner       25 configs x 3 inner folds x 5 outer folds (one file per outer fold and config)
  run.py outer       nam_nested and nam104_ens5 (5-seed ensembles)
  run.py nonnested   optimistic reference, only if time allows
  run.py report      metrics.json and REPORT.md

Every stage resumes from saved files in work/. Only run 094 training crops are fitted or scored.
Earlier run folders are imported read-only (run with -I -B).
"""

import gc
import importlib.util
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
WORK = HERE / "work"
R104 = RUNS / "104_head_comparison"
R105 = RUNS / "105_glass_box_ablation"
KD = 4
SEEDS = (42, 43, 44, 45, 46)
EBM_F1, EBM_DROP, NAM104_F1 = 91.44, 1.62, 91.85
SESSION_START = datetime(2026, 12, 6, 5, 25).timestamp()
INNER_CAP_S = 5 * 3600
NONNESTED_END_S = 7 * 3600


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r104 = load("r104_107", R104 / "run.py")  # NA2M, predict, fold_matrices (nothing that logs)
r103 = r104.r103
ev = r103.ev
f1 = r103.f1


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(HERE / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_npz(path, **kw):
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def jread(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- configurations

SPACE = [("width", [32, 64, 128]), ("depth", [2, 3]), ("dropout", [0.0, 0.1, 0.2]), ("term_dropout", [0.0, 0.05, 0.1]),
         ("weight_decay", [1e-4, 1e-3, 1e-2]), ("lr", [1e-3, 3e-3]), ("penalty", [0.0, 1e-4, 1e-3]),
         ("batch", [512, 1024]), ("smoothing", [0.0, 0.05]), ("pairs", [10, 20]), ("jitter", [0.0, 0.1, 0.2])]
CONFIG0 = {"width": 32, "depth": 2, "dropout": 0.0, "term_dropout": 0.0, "weight_decay": 1e-4, "lr": 3e-3,
           "penalty": 0.0, "batch": 512, "smoothing": 0.0, "pairs": 10, "jitter": 0.0, "epochs": 60}


def configs():
    rng = np.random.default_rng(42)
    out = [CONFIG0]
    while len(out) < 25:
        c = {name: values[int(rng.integers(len(values)))] for name, values in SPACE}
        c["epochs"] = 100
        if c not in out:
            out.append(c)
    path = WORK / "configs.json"
    if path.exists():
        assert jread(path) == out
    else:
        ev.write_json(path, out)
        log("configs written")
    return out


# ---------------------------------------------------------------- data

class Data(r103.Data):
    def __init__(self):
        super().__init__()
        self.lib, self.lib_names = self.matrix((), "clean")
        self.lib_noise, _ = self.matrix((), "noise03")
        n = len(self.d["schema"])
        self.lib_cols = list(range(n, n + len(self.lib_names)))
        self.n_features = n + len(self.lib_names) + KD


def matrices(D, a, b):
    """Fitting matrix and {clean, noise03} assessment matrices for fitting rows a, assessed rows b.
    Run 104 fold_matrices with run 105's noise03 view."""
    d = D.d
    med = np.nanmedian(D.lib[a], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Lk = np.where(np.isnan(D.lib), med, D.lib)
    Ln = np.where(np.isnan(D.lib_noise), med, D.lib_noise)
    Nf = np.column_stack((D.est[a], Lk[a]))
    reg = Ridge(alpha=1.0).fit(Nf, d["x"][a])
    pca = PCA(KD, random_state=42).fit(d["x"][a] - reg.predict(Nf))
    Xf = np.column_stack((d["rec"][a], Lk[a], pca.transform(d["x"][a] - reg.predict(Nf))))
    Xb = {}
    for view, L in (("clean", Lk), ("noise03", Ln)):
        N = np.column_stack((D.est[b], L[b]))
        Xb[view] = np.column_stack((N, pca.transform(d["x"][b] - reg.predict(N))))
    assert Xf.shape[1] == D.n_features == Xb["clean"].shape[1]
    return Xf, Xb


def pairs_for(k, n):
    path = R104 / f"work/fold_{k}.npz" if n == 10 else WORK / f"pairs20_{k}.npz"
    with np.load(path, allow_pickle=False) as z:
        p = z["pairs"].tolist()
    assert len(p) == n
    return p


# ---------------------------------------------------------------- model

class Net(r104.NA2M):
    """Run 104 NA2M with variable depth, dropout and term dropout. At config 0 the initialisation and every random
    draw match run 104."""

    def __init__(self, n_features, pairs, classes, c):
        torch.nn.Module.__init__(self)
        self.drop, self.term_drop = c["dropout"], c["term_dropout"]
        self.register_buffer("pairs", torch.tensor(pairs, dtype=torch.long).reshape(-1, 2))
        self.mains = self._layers(n_features, 1, c["width"], c["depth"], classes)
        self.inter = self._layers(len(pairs), 2, c["width"], c["depth"], classes)
        self.bias = torch.nn.Parameter(torch.zeros(classes))

    @staticmethod
    def _layers(terms, inputs, width, depth, classes):
        p = torch.nn.ParameterList()
        sizes = [inputs] + [width] * depth + [classes]
        for layer, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
            last = layer == depth
            w = torch.empty(terms, i, o).uniform_(-1, 1) / i ** 0.5
            if last:
                w *= 0.1
            b = torch.zeros(terms, o) if last else torch.empty(terms, o).uniform_(-1, 1)
            p.append(torch.nn.Parameter(w))
            p.append(torch.nn.Parameter(b))
        return p

    def _terms(self, p, z):  # (terms, batch, inputs) -> (terms, batch, classes)
        for j in range(0, len(p), 2):
            z = torch.bmm(z, p[j]) + p[j + 1][:, None, :]
            if j < len(p) - 2:
                z = torch.relu(z)
                if self.drop and self.training:
                    z = torch.nn.functional.dropout(z, self.drop)
        return z

    def blocks(self, x):
        return (self._terms(self.mains, x.T[:, :, None]),
                self._terms(self.inter, x[:, self.pairs].permute(1, 0, 2)))

    def forward(self, x, penalty=False):
        blocks = self.blocks(x)
        pen = None
        if penalty:
            pen = sum((t ** 2).sum() for t in blocks) / sum(t.numel() for t in blocks)
        if self.term_drop and self.training:
            blocks = [t * (torch.rand(t.shape[0], t.shape[1], 1, device=t.device) >= self.term_drop)
                      / (1 - self.term_drop) for t in blocks]
        out = self.bias + blocks[0].sum(0) + blocks[1].sum(0)
        return (out, pen) if penalty else out


def train(D, X, yi, w, pairs, c, seed, epochs, val=None):
    torch.manual_seed(seed)
    k = len(D.classes)
    Xt = torch.tensor(X, dtype=torch.float32, device="cuda")
    yt = torch.tensor(yi, device="cuda")
    wt = torch.tensor(w, dtype=torch.float32, device="cuda")
    net = Net(X.shape[1], pairs, k, c).to("cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["epochs"] * int(np.ceil(len(X) / c["batch"])))
    cols = torch.tensor(D.lib_cols, device="cuda")
    scores = []
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(Xt), device="cuda").split(c["batch"]):
            xb = Xt[idx]
            if c["jitter"]:
                xb[:, cols] += c["jitter"] * torch.randn(len(xb), len(cols), device="cuda")
            if c["penalty"]:
                logits, pen = net(xb, penalty=True)
            else:
                logits, pen = net(xb), 0.0
            loss = (torch.nn.functional.cross_entropy(logits, yt[idx], reduction="none",
                                                      label_smoothing=c["smoothing"]) * wt[idx]).mean()
            loss = loss + c["penalty"] * pen
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        if val:
            scores.append(f1_score(val[1], r104.predict(net, val[0]), labels=np.arange(k), average="macro",
                                   zero_division=0))
    return net, scores


def fit(D, a, Xf, pairs, c, seed):
    """Run 104 nam_fold: pick the epoch on a 15% day holdout, refit on all fitting rows. Returns net, scaler, epoch."""
    lut = {v: i for i, v in enumerate(D.classes)}
    yi = np.array([lut[v] for v in D.y[a]])
    tr, va = next(GroupShuffleSplit(1, test_size=0.15, random_state=42).split(Xf, yi, D.days[a]))

    def scaler(F):
        mu, sd = F.mean(0), F.std(0)
        sd = np.where(sd > 1e-9, sd, 1.0)
        return lambda z: np.clip((z - mu) / sd, -10, 10)

    s = scaler(Xf[tr])
    weights = D.pilots.r094.weights
    _, scores = train(D, s(Xf[tr]), yi[tr], weights(D.y[a][tr]), pairs, c, seed, c["epochs"], val=(s(Xf[va]), yi[va]))
    best = int(np.argmax(scores)) + 1
    s = scaler(Xf)
    net, _ = train(D, s(Xf), yi, weights(D.y[a]), pairs, c, seed, best)
    return net, s, best


@torch.no_grad()
def contributions(net, Z):
    """(n, terms, classes) contributions, mains first then pairs, and the bias."""
    net.eval()
    out = [torch.cat(net.blocks(part)).permute(1, 0, 2).cpu().numpy()
           for part in torch.tensor(Z, dtype=torch.float32, device="cuda").split(2048)]
    return np.concatenate(out), net.bias.cpu().numpy()


def ensemble_fold(D, k, c, seeds):
    """Outer fold k: seed-averaged additive model, assessed clean and noise03."""
    a, b = D.F[k]
    Xf, Xb = matrices(D, a, b)
    pairs = pairs_for(k, c["pairs"])
    total = {v: 0.0 for v in Xb}
    bias = 0.0
    epochs, single = [], []
    classes = np.asarray(D.classes).astype(str)
    for seed in seeds:
        net, s, ep = fit(D, a, Xf, pairs, c, seed)
        epochs.append(ep)
        for view, X in Xb.items():
            cc, bb = contributions(net, s(X))
            total[view] = total[view] + cc / len(seeds)
            if view == "clean":
                bias = bias + bb / len(seeds)
                single.append(f1(D.y[b], classes[(bb + cc.sum(1)).argmax(1)], D.classes))
        del net
    feats = [(i,) for i in range(D.n_features)] + [tuple(p) for p in pairs]
    rmask = np.array([any(i >= D.n_features - KD for i in t) for t in feats])
    out = {"rows": b, "epochs": np.array(epochs), "single_seed_f1": np.array(single), "n_terms": len(feats)}
    for view, cc in total.items():
        assert cc.shape[1] == len(feats)
        absc = np.abs(cc).sum(axis=2)
        out[view] = classes[(bias + cc.sum(axis=1)).argmax(1)]
        out[f"share_{view}"] = absc[:, rmask].sum(1) / np.maximum(absc.sum(1), 1e-12)
    torch.cuda.empty_cache()
    return out


def ensemble_file(D, k, cfgs, idx, seeds=SEEDS):
    path = WORK / f"ens{len(seeds)}_cfg{idx:02d}_fold{k}.npz"
    if not path.exists():
        t0 = time.time()
        out = ensemble_fold(D, k, cfgs[idx], seeds)
        out["seconds"] = time.time() - t0
        save_npz(path, **out)
        log("outer fold", k, "config", idx, f"{len(seeds)} seeds {out['seconds']:.0f}s epochs", out["epochs"].tolist(),
            "clean", f1(D.y[out["rows"]], out["clean"], D.classes),
            "noise03", f1(D.y[out["rows"]], out["noise03"], D.classes),
            "single-seed clean", out["single_seed_f1"].tolist())
    return path


def pool(D, paths):
    n = len(D.y)
    res = {v: np.empty(n, dtype=object) for v in ("clean", "noise03")}
    share = {v: np.full(n, np.nan) for v in res}
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            for v in res:
                res[v][z["rows"]] = z[v]
                share[v][z["rows"]] = z[f"share_{v}"]
    assert all(v is not None for v in res["clean"]) and np.isfinite(share["clean"]).all()
    return res, share


# ---------------------------------------------------------------- stages

def stage_gate(D):
    cfgs = configs()
    for k, (a, b) in enumerate(D.F):
        a4, b4, Xf4, Xb4, _ = r104.fold_matrices(D, D.lib, D.lib_names, k)
        Xf, Xb = matrices(D, a, b)
        assert np.array_equal(a, a4) and np.array_equal(b, b4)
        assert np.allclose(Xf, Xf4, rtol=0, atol=1e-9) and np.allclose(Xb["clean"], Xb4, rtol=0, atol=1e-9)
        ensemble_file(D, k, cfgs, 0, seeds=(42,))
    res, _ = pool(D, [WORK / f"ens1_cfg00_fold{k}.npz" for k in range(len(D.F))])
    ref = np.empty(len(D.y), dtype=object)
    for k in range(len(D.F)):
        with np.load(R104 / f"work/fold_{k}.npz", allow_pickle=False) as z:
            ref[z["rows"]] = z["nam"]
    got = f1(D.y, res["clean"], D.classes)
    g = {"cv_macro_f1": got, "expected": NAM104_F1, "tolerance": 0.05,
         "agreement_with_run104_predictions": float((res["clean"] == ref).mean()),
         "noise03_macro_f1": f1(D.y, res["noise03"], D.classes),
         "noise03_drop": round(got - f1(D.y, res["noise03"], D.classes), 2),
         "passed": bool(abs(got - NAM104_F1) <= 0.05 + 1e-9)}
    ev.write_json(WORK / "gate.json", g)
    log("gate", g)
    if not g["passed"]:
        raise SystemExit("GATE FAILED: run 104 NA2M not reproduced")


def stage_pairs20(D):
    for k, (a, b) in enumerate(D.F):
        path = WORK / f"pairs20_{k}.npz"
        if path.exists():
            continue
        t0 = time.time()
        Xf, Xb = matrices(D, a, b)
        names = list(D.d["schema"]) + D.lib_names + [f"residual_{i}" for i in range(KD)]
        m = clone(D.d["ref_ebm"]).set_params(feature_names=names, interactions=20)
        m.fit(Xf, D.y[a], sample_weight=D.pilots.r094.weights(D.y[a]))
        pairs = [list(map(int, t)) for t in m.term_features_ if len(t) == 2]
        assert len(pairs) == 20
        save_npz(path, pairs=np.array(pairs),
                 names=np.array([m.term_names_[i] for i, t in enumerate(m.term_features_) if len(t) == 2], dtype=str))
        log("pairs20 fold", k, f"{time.time() - t0:.0f}s EBM-20 clean", f1(D.y[b], np.asarray(m.predict(Xb['clean']), dtype=str), D.classes))
        del m, Xf, Xb
        gc.collect()


def inner_path(k, i):
    return WORK / f"inner_fold{k}_cfg{i:02d}.json"


def active():
    path = WORK / "cut.json"
    return jread(path)["active"] if path.exists() else list(range(25))


def stage_inner(D):
    cfgs = configs()
    for k, (a, _) in enumerate(D.F):
        todo = [i for i in active() if not inner_path(k, i).exists()]
        if todo:
            splits = list(GroupKFold(3).split(a, D.y[a], D.days[a]))
            folds = []
            for tr, va in splits:
                ai, bi = a[tr], a[va]
                assert not set(D.days[ai]) & set(D.days[bi])
                Xf, Xb = matrices(D, ai, bi)
                folds.append((ai, bi, Xf, Xb["clean"]))
        for i in todo:
            if i not in active():
                continue
            c = cfgs[i]
            scores, epochs, secs = [], [], []
            for ai, bi, Xf, Xv in folds:
                t0 = time.time()
                net, s, ep = fit(D, ai, Xf, pairs_for(k, c["pairs"]), c, 42)
                p = np.asarray(D.classes)[r104.predict(net, s(Xv))].astype(str)
                scores.append(100 * float(f1_score(D.y[bi], p, labels=D.classes, average="macro", zero_division=0)))
                epochs.append(ep)
                secs.append(round(time.time() - t0, 1))
                del net
            ev.write_json(inner_path(k, i), {"outer_fold": k, "config": i, "params": c, "inner_f1": scores,
                                             "mean_inner_f1": float(np.mean(scores)), "epochs": epochs, "seconds": secs})
            log("inner outer-fold", k, "config", i, "mean", round(float(np.mean(scores)), 2),
                "folds", [round(v, 2) for v in scores], "epochs", epochs, "seconds", secs)
            torch.cuda.empty_cache()
        if k == 0 and not (WORK / "cut.json").exists():
            fold0 = sum(sum(jread(inner_path(0, i))["seconds"]) for i in range(25))
            projected = 5 * fold0
            cut = projected > INNER_CAP_S
            ev.write_json(WORK / "cut.json", {"fold0_fit_seconds": fold0, "projected_inner_seconds": projected,
                                              "cut": bool(cut), "active": list(range(13)) if cut else list(range(25))})
            log("inner projection", f"{projected / 3600:.2f} h", "cut to configs 0-12" if cut else "no cut")


def chosen_configs(D):
    act = active()
    out = []
    for k in range(len(D.F)):
        means = [jread(inner_path(k, i))["mean_inner_f1"] for i in act]
        out.append(act[int(np.argmax(means))])
    return out


def stage_outer(D):
    cfgs = configs()
    chosen = chosen_configs(D)
    log("chosen config per outer fold", chosen)
    for k in range(len(D.F)):
        ensemble_file(D, k, cfgs, chosen[k])
    for k in range(len(D.F)):
        ensemble_file(D, k, cfgs, 0)


def stage_nonnested(D):
    cfgs = configs()
    act = active()
    path = WORK / "nonnested.json"
    if path.exists():
        return
    sec = {i: np.mean([np.sum(jread(inner_path(k, i))["seconds"]) / 3 for k in range(len(D.F))]) for i in act}
    # an outer fit sees 1.5x the rows of an inner fit
    need = 1.5 * 5 * (sum(sec.values()) + 5 * max(sec.values()))
    elapsed = time.time() - SESSION_START
    if elapsed + need > NONNESTED_END_S and not any(WORK.glob("ens1_cfg01_fold*.npz")):
        ev.write_json(path, {"run": False, "elapsed_s": elapsed, "projected_s": need})
        log("nonnested skipped: elapsed", f"{elapsed / 3600:.2f} h projected", f"{need / 3600:.2f} h")
        return
    log("nonnested: projected", f"{need / 3600:.2f} h")
    scores = {}
    for i in act:
        paths = [ensemble_file(D, k, cfgs, i, seeds=(42,)) for k in range(len(D.F))]
        res, _ = pool(D, paths)
        scores[i] = {"clean": f1(D.y, res["clean"], D.classes), "noise03": f1(D.y, res["noise03"], D.classes),
                     "per_fold": [f1(D.y[b], res["clean"][b], D.classes) for _, b in D.F]}
        log("nonnested config", i, scores[i])
    best = max(act, key=lambda i: scores[i]["clean"])
    for k in range(len(D.F)):
        ensemble_file(D, k, cfgs, best)
    ev.write_json(path, {"run": True, "best": best, "single_seed_outer": {str(i): v for i, v in scores.items()}})


def summarise(D, res, share, base):
    y, days, classes = D.y, D.days, D.classes
    c, n = res["clean"], res["noise03"]
    per = f1_score(y, c, labels=classes, average=None, zero_division=0)
    pern = f1_score(y, n, labels=classes, average=None, zero_division=0)
    o = {"cv_macro_f1": f1(y, c, classes), "accuracy": round(100 * float((c == y).mean()), 2),
         "noise03_macro_f1": f1(y, n, classes), "noise03_accuracy": round(100 * float((n == y).mean()), 2),
         "mean_residual_share": round(float(share["clean"].mean()), 4),
         "mean_residual_share_noise03": round(float(share["noise03"].mean()), 4),
         "per_class_f1": {k: round(100 * float(v), 2) for k, v in zip(classes, per)},
         "per_class_f1_noise03": {k: round(100 * float(v), 2) for k, v in zip(classes, pern)},
         "fold_macro_f1": [f1(y[b], c[b], classes) for _, b in D.F]}
    o["noise03_drop"] = round(o["cv_macro_f1"] - o["noise03_macro_f1"], 2)
    o["gain_vs_ebm3"] = ev.paired(y, c, base["clean"], days, classes)
    o["gain_vs_ebm3"]["per_fold_pp"] = [round(f1(y[b], c[b], classes) - f1(y[b], base["clean"][b], classes), 2)
                                        for _, b in D.F]
    o["noise03_gain_vs_ebm3"] = ev.paired(y, n, base["noise03"], days, classes)
    o["drop_change_vs_ebm3"] = r103.drop_interval(D, c, n, base["clean"], base["noise03"])
    return o


def stage_report(D):
    cfgs = configs()
    y, classes = D.y, D.classes
    base, base_share = pool(D, [R105 / f"work/fold_base_{k}.npz" for k in range(len(D.F))])
    b = {"cv_macro_f1": f1(y, base["clean"], classes), "accuracy": round(100 * float((base["clean"] == y).mean()), 2),
         "noise03_macro_f1": f1(y, base["noise03"], classes),
         "mean_residual_share": round(float(base_share["clean"].mean()), 4),
         "fold_macro_f1": [f1(y[bb], base["clean"][bb], classes) for _, bb in D.F],
         "per_class_f1": {k: round(100 * float(v), 2) for k, v in
                          zip(classes, f1_score(y, base["clean"], labels=classes, average=None, zero_division=0))}}
    b["noise03_drop"] = round(b["cv_macro_f1"] - b["noise03_macro_f1"], 2)
    assert abs(b["cv_macro_f1"] - EBM_F1) <= 0.005 and abs(b["noise03_drop"] - EBM_DROP) <= 0.005, b
    act = active()
    chosen = chosen_configs(D)
    inner = {str(k): {str(i): jread(inner_path(k, i)) for i in act} for k in range(len(D.F))}
    nn = jread(WORK / "nonnested.json") if (WORK / "nonnested.json").exists() else {"run": False}

    def model(indices):
        paths = [WORK / f"ens5_cfg{i:02d}_fold{k}.npz" for k, i in enumerate(indices)]
        res, share = pool(D, paths)
        o = summarise(D, res, share, base)
        terms, epochs, single = [], [], []
        for p in paths:
            with np.load(p, allow_pickle=False) as z:
                terms.append(int(z["n_terms"]))
                epochs.append(z["epochs"].tolist())
                single.append(z["single_seed_f1"].tolist())
        o.update(configs_by_fold=list(indices), n_terms_by_fold=terms,
                 mains=D.n_features, pairs_by_fold=[t - D.n_features for t in terms],
                 epochs_by_fold_and_seed=epochs, single_seed_fold_f1=single)
        return o, res

    models, preds = {}, {}
    models["nam_nested"], preds["nam_nested"] = model(chosen)
    models["nam104_ens5"], preds["nam104_ens5"] = model([0] * 5)
    if nn["run"]:
        models["nam_best_nonnested"], preds["nam_best_nonnested"] = model([nn["best"]] * 5)
        models["nam_best_nonnested"]["label"] = "OPTIMISTIC: config selected on the folds it reports"
    nested, ens = preds["nam_nested"], preds["nam104_ens5"]
    tuning = ev.paired(y, nested["clean"], ens["clean"], D.days, classes)
    tuning["per_fold_pp"] = [round(f1(y[bb], nested["clean"][bb], classes) - f1(y[bb], ens["clean"][bb], classes), 2)
                             for _, bb in D.F]
    o = models["nam_nested"]
    gain_ok = o["gain_vs_ebm3"]["diff_pp"] >= 1.0
    noise_ok = o["noise03_drop"] <= b["noise03_drop"]
    verdict = {"gain_pp": o["gain_vs_ebm3"]["diff_pp"], "gain_ge_1.0": bool(gain_ok), "noise03_drop": o["noise03_drop"],
               "ebm3_noise03_drop": b["noise03_drop"], "noise_drop_not_worse": bool(noise_ok),
               "switch_supported": bool(gain_ok and noise_ok)}
    selection = []
    for k, i in enumerate(chosen):
        r = inner[str(k)]
        row = {"outer_fold": k, "chosen": i, "params": cfgs[i], "chosen_mean_inner_f1": round(r[str(i)]["mean_inner_f1"], 2),
               "config0_mean_inner_f1": round(r["0"]["mean_inner_f1"], 2),
               "outer_f1_nam_nested": o["fold_macro_f1"][k],
               "outer_f1_nam104_ens5": models["nam104_ens5"]["fold_macro_f1"][k]}
        row["inner_gain_over_config0"] = round(row["chosen_mean_inner_f1"] - row["config0_mean_inner_f1"], 2)
        row["outer_gain_over_config0"] = round(row["outer_f1_nam_nested"] - row["outer_f1_nam104_ens5"], 2)
        selection.append(row)
    cut = jread(WORK / "cut.json")
    secs = [s for k in inner.values() for r in k.values() for s in r["seconds"]]
    metrics = {"run": "107_nam_tuning", "status": "exploratory, training days only", "amendment": "AMENDMENT.md",
               "gate": jread(WORK / "gate.json"), "ebm3": b, "models": models, "nested_vs_ens5": tuning,
               "verdict": verdict, "selection": selection, "configs": cfgs, "active_configs": act, "budget_cut": cut,
               "nonnested": nn, "inner": inner,
               "inner_fit_seconds": {"n": len(secs), "total": round(sum(secs)), "mean": round(float(np.mean(secs)), 1),
                                     "max": max(secs)},
               "development_scored": False, "reserved_accessed": False}
    ev.write_json(HERE / "metrics.json", metrics)

    def iv(g):
        return f"{g['diff_pp']:+.2f} [{g['lo_pp']:+.2f}, {g['hi_pp']:+.2f}]"

    label = {"nam_nested": "nam_nested (tuned, nested, 5 seeds)", "nam104_ens5": "nam104_ens5 (run 104 config, 5 seeds)",
             "nam_best_nonnested": "nam_best_nonnested (OPTIMISTIC)"}
    lines = ["# Run 107: neural additive model tuning under nested cross-validation (training days only)", "",
             "Exploratory. Search space, selection and rule were declared in `AMENDMENT.md` before any number. 27,385 "
             "crops, 42 days, outer `GroupKFold(5)`, inner `GroupKFold(3)`. Intervals: day-clustered bootstrap, 2,000 "
             "draws, seed 42.", "",
             f"**Gate:** config 0, one seed, gave {metrics['gate']['cv_macro_f1']} (run 104: {NAM104_F1}), "
             f"{100 * metrics['gate']['agreement_with_run104_predictions']:.2f}% of predictions identical to run 104. "
             f"noise03 drop {metrics['gate']['noise03_drop']}.", "",
             "## Verdict", "",
             f"nam_nested gains {iv(o['gain_vs_ebm3'])} over EBM-3 (needs >= +1.0: **{'yes' if gain_ok else 'no'}**); "
             f"noise03 drop {o['noise03_drop']} against EBM-3's {b['noise03_drop']} (must not be larger: "
             f"**{'met' if noise_ok else 'not met'}**). **A head switch is "
             f"{'supported by the rule' if verdict['switch_supported'] else 'not supported'}.** "
             "Nothing was frozen or refitted on all 42 days.", "",
             f"Tuning effect beyond ensembling (nam_nested minus nam104_ens5): {iv(tuning)}.", "",
             "## Models", "",
             "| Model | CV macro-F1 | Accuracy | Δ vs EBM-3 [95%] | Folds Δ | noise03 F1 | noise03 drop | Drop change [95%] | Terms | Residual share |",
             "|---|---|---|---|---|---|---|---|---|---|",
             f"| EBM-3 (run 105) | {b['cv_macro_f1']} | {b['accuracy']} | — | — | {b['noise03_macro_f1']} | "
             f"{b['noise03_drop']} | — | 53 | {100 * b['mean_residual_share']:.1f}% |"]
    for t, m in models.items():
        terms = sorted(set(m["n_terms_by_fold"]))
        lines.append(f"| {label[t]} | {m['cv_macro_f1']} | {m['accuracy']} | {iv(m['gain_vs_ebm3'])} | "
                     f"{', '.join(f'{v:+.2f}' for v in m['gain_vs_ebm3']['per_fold_pp'])} | {m['noise03_macro_f1']} | "
                     f"{m['noise03_drop']} | {iv(m['drop_change_vs_ebm3'])} | "
                     f"{' / '.join(f'{x} ({D.n_features}+{x - D.n_features})' for x in terms)} | "
                     f"{100 * m['mean_residual_share']:.1f}% |")
    lines += ["", "Terms are listed as total (mains + pairs).", "", "## Chosen configuration per outer fold", "",
              "| Fold | Config | " + " | ".join(n for n, _ in SPACE) + " |",
              "|---|---|" + "---|" * len(SPACE)]
    for r in selection:
        lines.append(f"| {r['outer_fold']} | {r['chosen']} | " + " | ".join(str(r["params"][n]) for n, _ in SPACE) + " |")
    lines += ["", "## Selection optimism: inner against outer", "",
              "Inner scores are means of 3 single-seed inner folds; outer scores are the 5-seed ensemble on the held-out "
              "fold. Levels differ because the days differ; compare the two gain columns.", "",
              "| Fold | Inner chosen | Inner config 0 | Inner gain | Outer nested | Outer config 0 (ens5) | Outer gain |",
              "|---|---|---|---|---|---|---|"]
    for r in selection:
        lines.append(f"| {r['outer_fold']} | {r['chosen_mean_inner_f1']} | {r['config0_mean_inner_f1']} | "
                     f"{r['inner_gain_over_config0']:+.2f} | {r['outer_f1_nam_nested']} | {r['outer_f1_nam104_ens5']} | "
                     f"{r['outer_gain_over_config0']:+.2f} |")
    lines.append(f"| mean | | | {np.mean([r['inner_gain_over_config0'] for r in selection]):+.2f} | | | "
                 f"{np.mean([r['outer_gain_over_config0'] for r in selection]):+.2f} |")
    if nn["run"]:
        s = nn["single_seed_outer"]
        lines += ["", "## All configurations on the outer folds (one seed; optimistic reference only)", "",
                  f"Best pooled: config {nn['best']}.", "", "| Config | CV macro-F1 | noise03 F1 | noise03 drop | Mean inner F1 |",
                  "|---|---|---|---|---|"]
        for i in sorted(s, key=lambda i: -s[i]["clean"]):
            mi = np.mean([inner[str(k)][i]["mean_inner_f1"] for k in range(len(D.F))])
            lines.append(f"| {i} | {s[i]['clean']} | {s[i]['noise03']} | {s[i]['clean'] - s[i]['noise03']:.2f} | {mi:.2f} |")
    else:
        lines += ["", "nam_best_nonnested was not run (time budget)."]
    lines += ["", "## Per-class F1 (clean / noise03)", "",
              "| Class | EBM-3 clean | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for cl in classes:
        lines.append(f"| {cl} | {b['per_class_f1'][cl]} | " +
                     " | ".join(f"{m['per_class_f1'][cl]} / {m['per_class_f1_noise03'][cl]}" for m in models.values()) + " |")
    lines += ["", "## Budget", "",
              f"{len(secs)} inner fits, {sum(secs) / 3600:.2f} h of fit time, mean {np.mean(secs):.1f} s, max {max(secs):.1f} s. "
              + (f"The projection after outer fold 0 ({cut['projected_inner_seconds'] / 3600:.2f} h) exceeded 5 h: only "
                 "configs 0-12 are used." if cut["cut"] else
                 f"Projection after outer fold 0: {cut['projected_inner_seconds'] / 3600:.2f} h, so all 25 configs ran."),
              "", "## Limits", "",
              "- Inner folds reuse the outer fold's interaction pairs (mild leak of pair choice into selection only).",
              "- The 42 training days have been reused by many earlier runs, including the one that suggested trying the "
              "NAM. Nesting removes the optimism of this search, not that of the project's history.",
              "- noise03 perturbs the measurement library only; Swin features and the 16 estimates stay clean.",
              "- A NAM is additive and each term can be plotted like an EBM term, but its shape functions are small neural "
              "nets (here an average of five), not binned lookup tables. The inputs still include Swin-T estimates and "
              "four residual components, so this is a statement about the head only.",
              "- Residual share uses uncentred term contributions, as in run 105; it is not directly comparable with the "
              "EBM's centred terms.", ""]
    (HERE / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    log("report written", verdict, "nested vs ens5", tuning["diff_pp"])


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    D = Data()
    {"gate": stage_gate, "pairs20": stage_pairs20, "inner": stage_inner, "outer": stage_outer,
     "nonnested": stage_nonnested, "report": stage_report}[sys.argv[1]](D)
