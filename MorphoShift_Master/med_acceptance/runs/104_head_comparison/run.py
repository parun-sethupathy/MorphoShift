"""Run 104: EBM-3 vs EBM-10 vs a pairwise neural additive model on the 42 training days. See AMENDMENT.md."""

import gc
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
WORK = HERE / "work"
R103 = RUNS / "103_measurement_repair"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r103 = load("r103", R103 / "run.py")
ev = r103.ev
KD = r103.KD


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(HERE / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fold_matrices(D, L, lnames, k):
    a, b = D.F[k]
    d = D.d
    med = np.nanmedian(L[a], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Lk = np.where(np.isnan(L), med, L)
    Nf, Nb = np.column_stack((D.est[a], Lk[a])), np.column_stack((D.est[b], Lk[b]))
    reg = Ridge(alpha=1.0).fit(Nf, d["x"][a])
    pca = PCA(KD, random_state=42).fit(d["x"][a] - reg.predict(Nf))
    Xf = np.column_stack((d["rec"][a], Lk[a], pca.transform(d["x"][a] - reg.predict(Nf))))
    Xb = np.column_stack((Nb, pca.transform(d["x"][b] - reg.predict(Nb))))
    names = list(d["schema"]) + lnames + [f"residual_{i}" for i in range(KD)]
    return a, b, Xf, Xb, names


class NA2M(torch.nn.Module):
    """Additive logits: one small net per feature and per listed pair; each term is evaluated by its own weights."""

    def __init__(self, n_features, pairs, classes, width=32):
        super().__init__()
        self.register_buffer("pairs", torch.tensor(pairs, dtype=torch.long).reshape(-1, 2))
        self.mains = self._net(n_features, 1, width, classes)
        self.inter = self._net(len(pairs), 2, width, classes)
        self.bias = torch.nn.Parameter(torch.zeros(classes))

    @staticmethod
    def _net(terms, inputs, width, classes):
        p = torch.nn.ParameterList()
        for i, o in ((inputs, width), (width, width), (width, classes)):
            w = torch.empty(terms, i, o).uniform_(-1, 1) / i ** 0.5
            if o == classes:
                w *= 0.1
            b = torch.empty(terms, o).uniform_(-1, 1) if o != classes else torch.zeros(terms, o)
            p.append(torch.nn.Parameter(w))
            p.append(torch.nn.Parameter(b))
        return p

    @staticmethod
    def _run(p, z):  # z: (terms, batch, inputs)
        for j in range(0, 6, 2):
            z = torch.bmm(z, p[j]) + p[j + 1][:, None, :]
            if j < 4:
                z = torch.relu(z)
        return z.sum(0)

    def forward(self, x):
        out = self.bias + self._run(self.mains, x.T[:, :, None])
        if len(self.pairs):
            out = out + self._run(self.inter, x[:, self.pairs].permute(1, 0, 2))
        return out


def train_nam(X, yi, w, pairs, k, epochs, val=None, classes=None):
    torch.manual_seed(42)
    dev = "cuda"
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    yt = torch.tensor(yi, device=dev)
    wt = torch.tensor(w, dtype=torch.float32, device=dev)
    net = NA2M(X.shape[1], pairs, k).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 60 * int(np.ceil(len(X) / 512)))  # 60-epoch schedule in both fits
    scores = []
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(Xt), device=dev).split(512):
            loss = (torch.nn.functional.cross_entropy(net(Xt[idx]), yt[idx], reduction="none") * wt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        if val:
            scores.append(f1_score(val[1], predict(net, val[0]), labels=np.arange(k), average="macro", zero_division=0))
    return net, scores


@torch.no_grad()
def predict(net, X):
    net.eval()
    Xt = torch.tensor(X, dtype=torch.float32, device="cuda")
    return torch.cat([net(c).argmax(1) for c in Xt.split(2048)]).cpu().numpy()


def nam_fold(D, a, Xf, Xb, pairs):
    classes = np.asarray(D.classes)
    k = len(classes)
    lut = {c: i for i, c in enumerate(D.classes)}
    yi = np.array([lut[c] for c in D.y[a]])
    tr, va = next(GroupShuffleSplit(1, test_size=0.15, random_state=42).split(Xf, yi, D.days[a]))

    def scale(fit, *others):
        mu, sd = fit.mean(0), fit.std(0)
        sd = np.where(sd > 1e-9, sd, 1.0)
        return [np.clip((z - mu) / sd, -10, 10) for z in (fit, *others)]

    Xtr, Xva = scale(Xf[tr], Xf[va])
    _, scores = train_nam(Xtr, yi[tr], D.pilots.r094.weights(D.y[a][tr]), pairs, k, 60, val=(Xva, yi[va]))
    best = int(np.argmax(scores)) + 1
    Xall, Xas = scale(Xf, Xb)
    net, _ = train_nam(Xall, yi, D.pilots.r094.weights(D.y[a]), pairs, k, best)
    return classes[predict(net, Xas)].astype(str), best, float(max(scores))


def main():
    WORK.mkdir(exist_ok=True)
    m103 = json.loads((R103 / "metrics.json").read_text())
    v = m103["verdict"]
    passed = v["W1_passed"]
    fams = tuple(v["selected_families"]) if passed else ()
    base_tag = v["v2_config"] if passed else "base"
    D = r103.Data()
    L, lnames = D.matrix(fams, "clean")
    y, days, classes = D.y, D.days, D.classes
    log("feature set", "LIB-R4 v2 " + ",".join(fams) if passed else "LIB-R4", "columns", len(lnames))
    for k in range(len(D.F)):
        path = WORK / f"fold_{k}.npz"
        if path.exists():
            continue
        a, b, Xf, Xb, names = fold_matrices(D, L, lnames, k)
        t0 = time.time()
        m = clone(D.d["ref_ebm"]).set_params(feature_names=names, interactions=10)
        m.fit(Xf, y[a], sample_weight=D.pilots.r094.weights(y[a]))
        p10 = np.asarray(m.predict(Xb), dtype=str)
        pairs = [list(map(int, t)) for t in m.term_features_ if len(t) == 2]
        assert max(len(t) for t in m.term_features_) <= 2
        t10 = time.time() - t0
        log("fold", k, "EBM-10", f"{t10:.0f}s", r103.f1(y[b], p10, classes), "pairs", [m.term_names_[i] for i, t in
            enumerate(m.term_features_) if len(t) == 2])
        del m
        gc.collect()
        t0 = time.time()
        pn, epochs, vf = nam_fold(D, a, Xf, Xb, pairs)
        log("fold", k, "NA2M", f"{time.time() - t0:.0f}s", r103.f1(y[b], pn, classes), "epochs", epochs, "inner F1", round(100 * vf, 2))
        tmp = path.with_name(path.stem + ".partial.npz")
        np.savez(tmp, rows=b, ebm10=p10, nam=pn, pairs=np.array(pairs), epochs=epochs)
        os.replace(tmp, path)
        torch.cuda.empty_cache()
    pred = {"ebm3": r103.read(base_tag)["clean"], "ebm10": np.empty(len(y), dtype=object), "nam": np.empty(len(y), dtype=object)}
    for k in range(len(D.F)):
        with np.load(WORK / f"fold_{k}.npz", allow_pickle=False) as z:
            for t in ("ebm10", "nam"):
                pred[t][z["rows"]] = z[t]
    res = {}
    for t, p in pred.items():
        per = f1_score(y, p, labels=classes, average=None, zero_division=0)
        res[t] = {"cv_macro_f1": r103.f1(y, p, classes), "accuracy": round(100 * float((p == y).mean()), 2),
                  "per_class_f1": {c: round(100 * float(s), 2) for c, s in zip(classes, per)}}
        if t != "ebm3":
            res[t]["gain_vs_ebm3"] = ev.paired(y, p, pred["ebm3"], days, classes)
            res[t]["per_fold_pp"] = [round(r103.f1(y[b], p[b], classes) - r103.f1(y[b], pred["ebm3"][b], classes), 2)
                                     for _, b in D.F]
    rivals = [t for t in ("ebm10", "nam") if res[t]["gain_vs_ebm3"]["diff_pp"] >= 1.0]
    chosen = max(rivals, key=lambda t: res[t]["gain_vs_ebm3"]["diff_pp"]) if rivals else "ebm3"
    metrics = {"run": "104_head_comparison", "status": "exploratory, training days only", "amendment": "AMENDMENT.md",
               "feature_set": {"name": "LIB-R4 v2" if passed else "LIB-R4", "families": list(fams), "columns": lnames},
               "heads": res, "chosen_head": chosen, "switch": chosen != "ebm3",
               "development_scored": False, "reserved_accessed": False}
    ev.write_json(HERE / "metrics.json", metrics)
    label = {"ebm3": "EBM, 3 interactions (current)", "ebm10": "EBM, 10 interactions", "nam": "NA2M (10 pairs, PyTorch)"}
    lines = ["# Run 104: head comparison (training days only)", "",
             f"Feature set: {metrics['feature_set']['name']}. `GroupKFold(5)` over 42 days, 27,385 crops. Declared in "
             "`AMENDMENT.md` before any number.", "",
             "| Head | CV macro-F1 | Accuracy | Δ vs EBM-3 [95%] | Positive folds |", "|---|---|---|---|---|"]
    for t, o in res.items():
        g = o.get("gain_vs_ebm3")
        d = f"{g['diff_pp']:+.2f} [{g['lo_pp']:+.2f}, {g['hi_pp']:+.2f}]" if g else "—"
        pf = f"{sum(s > 0 for s in o['per_fold_pp'])}/5" if g else "—"
        lines.append(f"| {label[t]} | {o['cv_macro_f1']} | {o['accuracy']} | {d} | {pf} |")
    lines += ["", f"**Verdict:** {'switch to ' + label[chosen] if chosen != 'ebm3' else 'keep EBM with 3 interactions'} "
              "(rule: a rival must gain at least +1.0 macro-F1 with at most 2-way terms).", ""]
    (HERE / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    log("done", {t: o["cv_macro_f1"] for t, o in res.items()}, "chosen", chosen)


if __name__ == "__main__":
    main()
