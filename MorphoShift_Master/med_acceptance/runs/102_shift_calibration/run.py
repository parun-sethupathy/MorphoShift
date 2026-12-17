"""Run 102 (exploratory diagnostic): source-fitted calibration + EM prior re-estimation at SYKE Utö 2021 (run 099) and
WHOI 2014 (run 100). See AMENDMENT.md (4 December 2026). Needs work/library_{syke,whoi}.npz from libcache.py.

  run.py        gates, calibration on Med development, EM per site / per bin, BBSE diagnostic, scoring -> metrics.json

Target labels are used only in `score` and in the ORACLE class mask; nothing is fitted on them."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from scipy.special import log_softmax, softmax
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
sys.path.insert(0, str(RUNS / "101_residual_audit"))
import devdata as dd  # noqa: E402  (run 101 helper: Med development inputs, gated against saved predictions)

ev = dd.ev
MODELS = ("LIB_R4", "LIB_R0", "REF044", "IMG090", "IMG092")
SITES = {"syke": RUNS / "099_syke_confirmation", "whoi": RUNS / "100_whoi_crosssite"}
VARIANTS = ("TS", "BCTS", "VS")
DRAWS, SEED = 2000, 42


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(HERE / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def r(v, d=4):
    return round(float(v), d)


# ---------------------------------------------------------------- probabilities

def aligned(proba, pcls, classes):
    out = {}
    for k in MODELS:
        pos = [pcls[k].index(c) for c in classes]
        out[k] = proba[k][:, pos]
    return out


def site_inputs(site, models, schema, classes):
    run_dir = SITES[site]
    saved = pd.read_csv(run_dir / "predictions.csv", keep_default_na=False)
    parts = []
    for f in sorted((run_dir / "work" / "front").glob("front_*.npz")):
        with np.load(f, allow_pickle=False) as z:
            parts.append({k: z[k] for k in ("member", "x", "direct", "failed")})
    cat = {k: np.concatenate([p[k] for p in parts]) for k in ("member", "x", "direct", "failed")}
    pos = pd.Series(np.arange(len(cat["member"])), index=cat["member"].astype(str))
    assert pos.index.is_unique
    take = pos.loc[saved.member].to_numpy()
    assert not cat["failed"][take].any()
    fe = {"x": cat["x"][take], "direct": cat["direct"][take]}
    with np.load(HERE / "work" / f"library_{site}.npz", allow_pickle=False) as z:
        assert z["member"].astype(str).tolist() == saved.member.tolist()
        assert [str(c) for c in z["names"]] == list(models["bundle"]["library_columns"])
        assert not z["failed"].any()
        Lraw = z["X"]
    L = np.where(np.isnan(Lraw), models["bundle"]["library_fill_median"], Lraw)
    n = len(saved)
    pred, proba, _, _, pcls = ev.predict_all(fe, L, np.zeros((n, 16)), np.zeros(n, bool), models, schema)
    agree = {k: float((np.asarray(pred[k], dtype=object) == saved[k].to_numpy(dtype=object)).mean()) for k in MODELS}
    P = aligned(proba, pcls, classes)
    argmax_agree = {k: float((np.asarray(classes)[P[k].argmax(1)] == saved[k].to_numpy(dtype=object)).mean()) for k in MODELS}
    log(site, "argmax agreement with saved predictions", argmax_agree, "predict agreement", agree)
    if min(argmax_agree.values()) < 1.0 or min(agree.values()) < 1.0:
        raise SystemExit(f"{site}: recomputed predictions do not match saved ones")
    scored = list(json.loads((run_dir / "metrics.json").read_text())["classes_scored"])
    return saved, P, argmax_agree, scored


# ---------------------------------------------------------------- calibration

def unpack(theta, variant, k):
    if variant == "TS":
        return np.full(k, theta[0]), np.zeros(k)
    if variant == "BCTS":
        return np.full(k, theta[0]), theta[1:]
    return theta[:k], theta[k:]


def apply(Z, variant, theta):
    w, b = unpack(theta, variant, Z.shape[1])
    return softmax(Z * w + b, axis=1)


def fit(Z, yi, variant):
    n, k = Z.shape
    Y = np.eye(k)[yi]
    x0 = {"TS": np.ones(1), "BCTS": np.r_[1.0, np.zeros(k)], "VS": np.r_[np.ones(k), np.zeros(k)]}[variant]

    def f(theta):
        w, b = unpack(theta, variant, k)
        S = Z * w + b
        ls = log_softmax(S, axis=1)
        G = (np.exp(ls) - Y) / n
        gw, gb = (G * Z).sum(0), G.sum(0)
        g = {"TS": [gw.sum()], "BCTS": np.r_[gw.sum(), gb], "VS": np.r_[gw, gb]}[variant]
        return -(ls[np.arange(n), yi]).mean(), np.asarray(g, float)
    res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    return res.x


def nll(P, yi):
    return float(-np.log(np.clip(P[np.arange(len(yi)), yi], 1e-15, None)).mean())


def calibrate(Pdev, yi, days):
    Z = np.log(np.clip(Pdev, 1e-12, None))
    F = list(GroupKFold(5).split(Z, yi, days))
    oof = {}
    for v in VARIANTS:
        Q = np.zeros_like(Pdev)
        for a, b in F:
            Q[b] = apply(Z[b], v, fit(Z[a], yi[a], v))
        oof[v] = nll(Q, yi)
    best = min(oof, key=oof.get)
    theta = fit(Z, yi, best)
    return best, theta, {"raw_nll": r(nll(Pdev, yi), 5), "oof_nll": {k: r(v, 5) for k, v in oof.items()},
                         "chosen": best, "params": np.round(theta, 5).tolist()}


# ---------------------------------------------------------------- EM and BBSE

def em(P, pis, max_iter=1000, tol=1e-8):
    pit = pis.copy()
    for it in range(1, max_iter + 1):
        Q = P * (pit / pis)
        Q /= Q.sum(1, keepdims=True)
        new = Q.mean(0)
        done = np.abs(new - pit).max() < tol
        pit = new
        if done:
            break
    Q = P * (pit / pis)
    return Q / Q.sum(1, keepdims=True), pit, it


def bbse(Pdev_cal, ydev, Pt_cal, k):
    C = np.zeros((k, k))
    np.add.at(C, (Pdev_cal.argmax(1), ydev), 1)
    C /= len(ydev)
    q = np.bincount(Pt_cal.argmax(1), minlength=k) / len(Pt_cal)
    w, _ = nnls(C, q)
    pis = np.bincount(ydev, minlength=k) / len(ydev)
    pi = w * pis
    pi = pi / pi.sum() if pi.sum() > 0 else pi
    return q, pi, float(np.abs(C @ w - q).sum())


# ---------------------------------------------------------------- scoring with bin-clustered bootstrap

class Scorer:
    def __init__(self, yi, bins, scored_idx, k):
        self.yi, self.k, self.sc = yi, k, np.asarray(scored_idx)
        g = sorted(set(bins))
        self.g = pd.Series(np.arange(len(g)), index=g).loc[bins].to_numpy()
        self.G = len(g)
        W = np.random.default_rng(SEED).multinomial(self.G, np.full(self.G, 1 / self.G), size=DRAWS)
        self.W = np.vstack((np.ones((1, self.G)), W))  # row 0 = point estimate
        self.true_prop = self._per_bin_mean(np.eye(k)[yi])

    def _agg(self, idx, val, width):
        A = np.zeros((self.G, width))
        np.add.at(A, (self.g, idx), val)
        return self.W @ A

    def _per_bin_mean(self, M):
        S = np.zeros((self.G, M.shape[1]))
        np.add.at(S, self.g, M)
        return S / np.bincount(self.g, minlength=self.G)[:, None]

    def metrics(self, P):
        n, k, yi = len(P), self.k, self.yi
        top, conf = P.argmax(1), P.max(1)
        corr = (top == yi).astype(float)
        eb = np.minimum((conf * 15).astype(int), 14)
        N = self.W @ np.bincount(self.g, minlength=self.G)
        A, B = self._agg(eb, corr, 15), self._agg(eb, conf, 15)
        out = {"ece_15": np.abs(A - B).sum(1) / N, "accuracy": 100 * self._agg(np.zeros(n, int), corr, 1)[:, 0] / N}
        tc = self._agg(yi, np.ones(n), k)[:, self.sc]
        tp = self._agg(yi, corr, k)[:, self.sc]
        pc = self._agg(top, np.ones(n), k)[:, self.sc]
        with np.errstate(invalid="ignore", divide="ignore"):
            out["balanced_accuracy"] = 100 * np.nanmean(np.where(tc > 0, tp / tc, np.nan), axis=1)
            den = pc + tc
            out["macro_f1"] = 100 * np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0).mean(1)
        onehot = np.eye(k)[yi]
        out["brier"] = self._agg(np.zeros(n, int), ((P - onehot) ** 2).sum(1), 1)[:, 0] / N
        out["nll"] = self._agg(np.zeros(n, int), -np.log(np.clip(P[np.arange(n), yi], 1e-15, None)), 1)[:, 0] / N
        for name, est in (("bray_curtis_prob", self._per_bin_mean(P)), ("bray_curtis_cc", self._per_bin_mean(np.eye(k)[top]))):
            bc = .5 * np.abs(est - self.true_prop).sum(1)
            out[name] = 100 * (self.W @ bc) / self.W.sum(1)
        return out

    @staticmethod
    def summary(m, base=None):
        o = {}
        for key, v in m.items():
            o[key] = r(v[0], 4)
            if base is not None:
                d = v - base[key]
                lo, hi = np.quantile(d[1:], [.025, .975])
                o[f"{key}_diff"] = {"diff": r(d[0], 4), "lo": r(lo, 4), "hi": r(hi, 4)}
        return o


# ---------------------------------------------------------------- main

def main():
    t0 = time.time()
    models = ev.load_models()
    D = dd.development(models)
    classes = list(models["bundle"]["LIB_R4"].classes_)
    k = len(classes)
    cpos = pd.Series(np.arange(k), index=classes)
    ydev = cpos.loc[D["y"]].to_numpy()
    Pdev = aligned(D["proba"], D["pcls"], classes)
    pis = np.bincount(ydev, minlength=k) / len(ydev)
    assert (pis > 0).all()
    cfg = json.loads((ev.LEAD / "config.json").read_text())
    out = {"classes": classes, "dev_prior": np.round(pis, 5).tolist(), "dev_gate": D["agreement"],
           "calibration": {}, "sites": {}}
    cal = {}
    for m in MODELS:
        best, theta, info = calibrate(Pdev[m], ydev, D["days"])
        Pc = apply(np.log(np.clip(Pdev[m], 1e-12, None)), best, theta)
        info["dev_in_sample"] = {"ece_raw": ev.calibration(D["y"], Pdev[m], classes)["ece_15"],
                                 "ece_cal": ev.calibration(D["y"], Pc, classes)["ece_15"],
                                 "nll_cal": r(nll(Pc, ydev), 5),
                                 "argmax_changed_pct": r(100 * (Pc.argmax(1) != Pdev[m].argmax(1)).mean(), 3)}
        cal[m] = (best, theta, Pc)
        out["calibration"][m] = info
        log("calibration", m, info["chosen"], info["oof_nll"], info["dev_in_sample"])

    for site in SITES:
        saved, P, agree, scored = site_inputs(site, models, cfg["schema"], classes)
        yi = cpos.loc[saved.med_class].to_numpy()
        bins = saved["bin"].to_numpy()
        S = Scorer(yi, bins, [classes.index(c) for c in scored], k)
        present = np.zeros(k, bool)
        present[np.unique(yi)] = True
        true_prior = np.bincount(yi, minlength=k) / len(yi)
        site_out = {"n": len(yi), "bins": S.G, "scored_classes": scored, "argmax_agreement": agree,
                    "true_prior_for_scoring_only": {classes[i]: r(true_prior[i], 4) for i in np.flatnonzero(true_prior)},
                    "models": {}}
        for m in MODELS:
            best, theta, Pdc = cal[m]
            Pc = apply(np.log(np.clip(P[m], 1e-12, None)), best, theta)
            Pem, pi_em, iters = em(Pc, pis)
            Pbin = np.zeros_like(Pc)
            bin_iters = []
            for g in np.unique(S.g):
                ix = S.g == g
                Pbin[ix], _, it = em(Pc[ix], pis)
                bin_iters.append(it)
            Pr = Pc * present
            Pr /= Pr.sum(1, keepdims=True)
            pis_r = pis * present / (pis * present).sum()
            Por, _, _ = em(np.where(present, Pr, 0) + 0.0, np.where(present, pis_r, 1.0))
            Por *= present
            Por /= Por.sum(1, keepdims=True)
            q, pi_bbse, resid = bbse(Pdc, ydev, Pc, k)
            tv = .5 * np.abs(pi_bbse - pi_em).sum()
            diag = {"predicted_prior_q": {classes[i]: r(q[i]) for i in np.argsort(-q)},
                    "bbse_prior": {classes[i]: r(pi_bbse[i]) for i in np.argsort(-pi_bbse)},
                    "em_prior": {classes[i]: r(pi_em[i]) for i in np.argsort(-pi_em)},
                    "tv_bbse_vs_em": r(tv), "nnls_residual_l1": r(resid),
                    "label_shift_plausible": bool(tv <= .10 and resid <= .05),
                    "em_iterations_site": iters, "em_iterations_bin_max": int(max(bin_iters)),
                    "tv_em_prior_vs_true_prior_scoring_only": r(.5 * np.abs(pi_em - true_prior).sum()),
                    "tv_dev_prior_vs_true_prior_scoring_only": r(.5 * np.abs(pis - true_prior).sum())}
            conds = {"raw": P[m], "calibrated": Pc, "cal_em_site": Pem, "cal_em_bin": Pbin, "ORACLE_cal_em_present": Por}
            mets = {c: S.metrics(v) for c, v in conds.items()}
            res = {c: Scorer.summary(v, None if c == "raw" else mets["raw"]) for c, v in mets.items()}
            res["calibration_variant"] = best
            res["label_shift_diagnostic"] = diag
            res["argmax_changed_pct_vs_raw"] = {c: r(100 * (v.argmax(1) != P[m].argmax(1)).mean(), 2)
                                               for c, v in conds.items() if c != "raw"}
            site_out["models"][m] = res
            e = res["cal_em_site"]["ece_15_diff"]
            log(site, m, best, "ECE raw", res["raw"]["ece_15"], "cal", res["calibrated"]["ece_15"],
                "cal+EM", res["cal_em_site"]["ece_15"], e, "F1", res["raw"]["macro_f1"], "->",
                res["cal_em_site"]["macro_f1"], "BC", res["raw"]["bray_curtis_prob"], "->",
                res["cal_em_site"]["bray_curtis_prob"], "LS ok", diag["label_shift_plausible"])
        out["sites"][site] = site_out
    gains = {s: out["sites"][s]["models"]["LIB_R4"]["cal_em_site"]["ece_15_diff"] for s in SITES}
    out["kill_rule"] = {"primary": "LIB-R4, calibrated + EM per site vs raw, ECE; pass if hi < 0 at >= 1 site",
                        "per_site": gains, "W3_calibration_passes": bool(any(g["hi"] < 0 for g in gains.values())),
                        "secondary_calibration_only": {s: out["sites"][s]["models"]["LIB_R4"]["calibrated"]["ece_15_diff"]
                                                       for s in SITES}}
    out["bootstrap"] = {"draws": DRAWS, "seed": SEED, "group": "IFCB bin", "weights": "multinomial, as run 099 bootstrap_diff"}
    out["seconds"] = round(time.time() - t0)
    out["target_labels_used_for_fitting"] = False
    ev.write_json(HERE / "metrics.json", out)
    log("DONE kill rule", out["kill_rule"])


if __name__ == "__main__":
    main()
