"""Run 135: order of the per-class offsets and the per-day correction, on the 55-day pool. See AMENDMENT.md.

Reads only stored run 121 files (pool rows); never calls data.load_pool / S.inputs (which build the reserved ROI set).
Run: prelock/.venv/Scripts/python.exe -I -B run135.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from morphoshift import metrics, offsets, prior_shift  # noqa: E402
from morphoshift.families import INNER_SEED  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

R121 = ROOT / "med_acceptance" / "runs" / "121_sprint_protocol" / "work"
CACHE = R121 / "cache"
SEEDS = (42, 44)
LOG = HERE / "run.log"


def lock(p):
    s = str(p).lower().replace("\\", "/")
    assert not any(t in s for t in ("reserved", "097_", "split_manifest")), f"sealed-data lock: {p}"
    return p


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def npz(p):
    with np.load(lock(p), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def inner_splits(y, days, a):
    """Same split as morphoshift.families.inner_splits (needs only labels and days)."""
    sgk = StratifiedGroupKFold(3, shuffle=True, random_state=INNER_SEED)
    return list(sgk.split(np.zeros(len(a)), y[a], days[a]))


def inner_logp(seed, k, y, days, a, nclass):
    P = np.full((len(a), nclass), np.nan)
    for i, (ia, ib) in enumerate(inner_splits(y, days, a)):
        P[ib] = npz(CACHE / f"a8in_{seed}_{k}_{i}.npz")["proba"]
    assert np.isfinite(P).all()
    return offsets.logp_from_proba(P)


def fit_reverse(lp_in, yi, days_in, classes):
    """Arm B: offsets on base inner log-probabilities, then BCTS on the offset-adjusted ones, then alpha by inner macro-F1."""
    off, _, _ = offsets.coordinate_ascent(lp_in, yi, classes)
    z_in = lp_in + off
    T, b = prior_shift.bcts_fit(z_in, yi)
    pi_s = np.bincount(yi, minlength=len(classes)) / len(yi)
    p_in = prior_shift.bcts_apply(z_in, T, b)
    grid = []
    for alpha in sorted(prior_shift.ALPHAS):
        q = prior_shift.adapt_by_day(p_in, days_in, pi_s, alpha)[0]
        grid.append((offsets.macro_f1_idx(yi, q.argmax(1), len(classes)), alpha))
    best = max(grid, key=lambda g: (g[0], g[1]))
    return {"off": off, "T": T, "b": b, "pi_s": pi_s, "alpha": best[1], "grid": grid}


def predict_reverse(proba, days, f):
    z = offsets.logp_from_proba(proba) + f["off"]
    p = prior_shift.bcts_apply(z, f["T"], f["b"])
    q = prior_shift.adapt_by_day(p, days, f["pi_s"], f["alpha"])[0]
    return q.argmax(1), q


def ja(x):
    return "inf" if np.isinf(x) else float(x)


def main():
    LOG.write_text("", encoding="utf-8")
    out = {"seeds": {}}
    for seed in SEEDS:
        df = pd.read_csv(lock(R121 / f"oof_a10_{seed}.csv"), dtype=str, keep_default_na=False)
        meta0 = json.loads(str(npz(CACHE / f"a10_{seed}_0.npz")["meta"]))
        classes = list(meta0["offsets"].keys())
        y = df["class"].to_numpy(str)
        yi_all = np.array([classes.index(c) for c in y])
        days = df["day_group"].to_numpy(str)
        fold = df["fold"].astype(int).to_numpy()
        n, K = len(y), len(classes)
        predA, predB = np.empty(n, dtype=object), np.empty(n, dtype=object)
        probA, probB = np.zeros((n, K)), np.zeros((n, K))
        folds_meta = []
        for k in range(5):
            a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            assert not set(days[a]) & set(days[b]), "day overlap"
            ref = npz(CACHE / f"a8_{seed}_{k}.npz")
            a10 = npz(CACHE / f"a10_{seed}_{k}.npz")
            assert np.array_equal(ref["rows"], b) and np.array_equal(a10["rows"], b)
            lp_in = inner_logp(seed, k, yi_all, days, a, K)
            # arm A: frozen order, frozen code
            fA = prior_shift.fit_fold(lp_in, yi_all[a], days[a], classes)
            idx, prob, *_ = prior_shift.predict_batch(ref["proba_base"], days[b], fA["T"], fA["b"], fA["pi_s"], fA["alpha"], fA["offsets"])
            pa = np.array(classes)[idx]
            mism = int((pa != a10["pred"].astype(str)).sum())
            log(f"seed {seed} fold {k}: arm A alpha {ja(fA['alpha'])}, reproduction mismatches {mism} of {len(b)}")
            assert mism == 0, "reproduction check failed: stop (AMENDMENT gate)"
            predA[b], probA[b] = pa, prob
            # arm B: reverse order
            fB = fit_reverse(lp_in, yi_all[a], days[a], classes)
            ib, qb = predict_reverse(ref["proba_base"], days[b], fB)
            predB[b], probB[b] = np.array(classes)[ib], qb
            folds_meta.append({"fold": k, "alpha_A": ja(fA["alpha"]), "alpha_B": ja(fB["alpha"]), "T_A": fA["T"], "T_B": fB["T"],
                               "changed": int((predB[b] != pa).sum()), "n": int(len(b))})
            log(f"  arm B alpha {ja(fB['alpha'])}, T {fB['T']:.3f}; changed {folds_meta[-1]['changed']}")
        pA, pB = predA.astype(str), predB.astype(str)
        bs = metrics.paired_bootstrap(y, pA, pB, days, classes, n_boot=2000, seed=42)
        res = {"macro_f1_A": metrics.macro_f1(y, pA, classes), "macro_f1_B": metrics.macro_f1(y, pB, classes),
               "acc_A": metrics.accuracy(y, pA), "acc_B": metrics.accuracy(y, pB),
               "ece_A": metrics.ece(probA, yi_all), "ece_B": metrics.ece(probB, yi_all),
               "B_minus_A": bs, "crops_changed": int((pA != pB).sum()), "n": n, "folds": folds_meta}
        out["seeds"][str(seed)] = res
        log(f"seed {seed}: macro-F1 A {res['macro_f1_A']:.2f}, B {res['macro_f1_B']:.2f}; B-A {bs['diff_pp']:+.2f} "
            f"({bs['lo']:+.2f} to {bs['hi']:+.2f}); fixes {bs['fixes']}, breaks {bs['breaks']}; "
            f"acc {res['acc_A']:.2f} -> {res['acc_B']:.2f}; ECE {res['ece_A']:.4f} -> {res['ece_B']:.4f}")
        pd.DataFrame({"ROI": df.ROI, "day_group": days, "fold": fold, "class": y, "A_frozen": pA, "B_reverse": pB}).to_csv(
            HERE / f"work_predictions_{seed}.csv", index=False)
    p, s2 = out["seeds"]["42"]["B_minus_A"], out["seeds"]["44"]["B_minus_A"]["diff_pp"]
    if p["lo"] > 0 and s2 > 0:
        verdict = "reverse order better"
    elif p["hi"] < 0 and s2 < 0:
        verdict = "frozen order better"
    else:
        verdict = "order makes no detectable difference"
    out["verdict"] = verdict
    out["label"] = "post hoc sensitivity analysis on reused pool data; NAMED stays frozen"
    (HERE / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log("VERDICT:", verdict)


if __name__ == "__main__":
    main()
