"""Run 134: estimate-leakage control on training folds (see AMENDMENT.md, commit 2450ba0).

Development data only: the 27,385 training crops of run 094. No split manifest, no sealed row, no recorded IFCB values.
Reference = 16 traits measured from pixels (run 121). Head = run 094's sparse logistic head, unchanged.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
CS = (0.1, 1.0, 10.0)
SPLITS = {"seed42": RUNS / "094_concept_information/cache/estimates.npz",
          "repeat_seed44_random": RUNS / "094_concept_information/seed44_random/cache/estimates.npz"}
ARMS = ("M", "E", "M+D", "M+Dshuf")
B, BOOT_SEED = 2000, 42


def lock(p):
    s = str(p).replace("\\", "/").lower()
    if "reserved" in s or "097_" in s or "split_manifest" in s:
        raise SystemExit(f"LOCK: refused path {p}")
    return p


def weights(labels):
    w = pd.Series(labels).map(pd.Series(labels).value_counts()).to_numpy(float) ** -1
    return w / w.mean()


def macro(y, p, classes):
    return f1_score(y, p, labels=classes, average="macro", zero_division=0)


def logistic(c):
    return make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=1.0, solver="saga", C=c, max_iter=2000, tol=1e-3, random_state=42))


def fit_logistic(Xf, yf, inner, classes):  # run 094 fit_logistic, unchanged logic
    scores = {}
    for c in CS:
        s = []
        for ia, ib in inner:
            m = logistic(c)
            m.fit(Xf[ia], yf[ia], logisticregression__sample_weight=weights(yf[ia]))
            s.append(macro(yf[ib], m.predict(Xf[ib]), classes))
        scores[c] = float(np.mean(s))
    best = max(CS, key=lambda c: (scores[c], -c))
    m = logistic(best)
    m.fit(Xf, yf, logisticregression__sample_weight=weights(yf))
    return m, {"C_scores": scores, "C": best}


def load():
    est = {k: dict(np.load(lock(p), allow_pickle=False)) for k, p in SPLITS.items()}
    roi = est["seed42"]["roi"].astype(str)
    assert (est["repeat_seed44_random"]["roi"].astype(str) == roi).all()
    meta = pd.read_csv(lock(RUNS / "094_concept_information/predictions.csv"), usecols=["ROI", "day_group", "class"])
    assert len(meta) == 27385 and (meta.ROI.to_numpy() == roi).all()
    mz = np.load(lock(RUNS / "121_sprint_protocol/work/measured_inputs.npz"), allow_pickle=False)
    schema = json.loads((RUNS / "042_adaptive_cbm/config.json").read_text())["schema"][:16]
    assert list(mz["names"]) == schema
    pos = {r: i for i, r in enumerate(mz["roi"].astype(str))}
    rows = np.array([pos[r] for r in roi])
    assert set(mz["role"][rows].astype(str)) == {"train"}
    M = mz["x"][rows].astype(np.float64)
    assert np.isfinite(M).all()
    return dict(roi=roi, day=meta.day_group.to_numpy(), label=meta["class"].to_numpy(), M=M), est


def folds(d, E):
    n = len(d["roi"]); res = []
    seen = np.zeros(n, int)
    for k in range(3):
        a = np.flatnonzero(np.isfinite(E[f"fit{k}"]).all(1)); b = np.setdiff1d(np.arange(n), a)
        assert not (set(d["day"][a]) & set(d["day"][b])), "outer day overlap"
        seen[b] += 1
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=43).split(d["M"][a], d["label"][a], d["day"][a]))
        res.append((a, b, inner))
    assert (seen == 1).all(), "assessed sets do not partition the rows"  # reproduction check (AMENDMENT 3)
    return res


def arm_inputs(d, E, k, a, b, arm):
    Ma, Mb = d["M"][a], d["M"][b]
    Ea, Eb = E[f"fit{k}"][a], E["assess"][b]
    if arm == "M":
        return Ma, Mb
    if arm == "E":
        return Ea, Eb
    sc = StandardScaler().fit(Ma)
    g = Ridge(alpha=1.0).fit(sc.transform(Ma), Ea)
    Da, Db = Ea - g.predict(sc.transform(Ma)), Eb - g.predict(sc.transform(Mb))
    if arm == "M+Dshuf":
        rng = np.random.default_rng(42)
        Da, Db = Da[rng.permutation(len(Da))], Db[rng.permutation(len(Db))]
    return np.column_stack((Ma, Da)), np.column_stack((Mb, Db))


def job(split, k, arm, d, E, F, classes):
    a, b, inner = F[k]
    Xa, Xb = arm_inputs(d, E, k, a, b, arm)
    m, info = fit_logistic(Xa, d["label"][a], inner, classes)
    return split, k, arm, b, m.predict(Xb), info


def boot(day, y, p1, p0, classes):
    days = np.unique(day); idx = {dd: np.flatnonzero(day == dd) for dd in days}
    rng = np.random.default_rng(BOOT_SEED); out = []
    for _ in range(B):
        r = np.concatenate([idx[dd] for dd in rng.choice(days, len(days), replace=True)])
        out.append(100 * (macro(y[r], p1[r], classes) - macro(y[r], p0[r], classes)))
    return [round(float(np.percentile(out, 2.5)), 2), round(float(np.percentile(out, 97.5)), 2)]


def main():
    d, est = load()
    classes = sorted(set(d["label"]))
    assert len(classes) == 15
    F = {s: folds(d, est[s]) for s in SPLITS}
    tasks = [(s, k, arm) for s in SPLITS for k in range(3) for arm in ARMS]
    res = Parallel(n_jobs=6, verbose=5)(delayed(job)(s, k, arm, d, est[s], F[s], classes) for s, k, arm in tasks)
    pred = {s: {arm: np.empty(len(d["roi"]), dtype=object) for arm in ARMS} for s in SPLITS}
    info = {}
    for s, k, arm, b, p, inf in res:
        pred[s][arm][b] = p; info[f"{s}/{k}/{arm}"] = inf
    y = d["label"]; out = {"labels": "pre-specified (AMENDMENT, commit 2450ba0)", "C": info}
    for s in SPLITS:
        f = {arm: round(100 * macro(y, pred[s][arm], classes), 2) for arm in ARMS}
        P = pred[s]
        L = round(f["M+D"] - f["M+Dshuf"], 2)
        out[s] = {"macro_f1": f,
                  "L_primary": {"value": L, "ci95": boot(d["day"], y, P["M+D"], P["M+Dshuf"], classes)},
                  "E_minus_M": {"value": round(f["E"] - f["M"], 2), "ci95": boot(d["day"], y, P["E"], P["M"], classes)},
                  "Dshuf_minus_M": {"value": round(f["M+Dshuf"] - f["M"], 2), "ci95": boot(d["day"], y, P["M+Dshuf"], P["M"], classes)}}
    ls = [out[s]["L_primary"] for s in SPLITS]
    if all(x["value"] >= 2.0 and x["ci95"][0] > 0 for x in ls):
        verdict = "material leakage signal"
    elif all(x["ci95"][0] > 0 for x in ls):
        verdict = "detectable, not material"
    else:
        verdict = "not detected"
    out["verdict"] = verdict
    (HERE / "metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    pd.DataFrame({"ROI": d["roi"], "day_group": d["day"], "class": y,
                  **{f"{s}_{arm}": pred[s][arm] for s in SPLITS for arm in ARMS}}).to_csv(HERE / "work_predictions.csv", index=False)
    print(json.dumps({s: {k: v for k, v in out[s].items()} for s in SPLITS} | {"verdict": verdict}, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
