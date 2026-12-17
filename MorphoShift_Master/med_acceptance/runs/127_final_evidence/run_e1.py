"""Run 127 E1: daily class-mix error on the 55-day Med pool (AMENDMENT.md section E1), and the like-for-like gap to an
image head carrying the same A10 layer.

  run_e1.py fit5    seed 42: fit the A10 layer on IMG092's inner out-of-fold probabilities per outer fold
                    -> work/e1_img_42_<k>.npz (C5a: IMG092 outer, C5b: IMG092+A6 outer)
  run_e1.py report  metrics_e1.json (all estimators, both seeds where files exist)

Run 121 caches are read only. Run with prelock/.venv/Scripts/python.exe -I -B run_e1.py <stage>.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from morphoshift import families, io, metrics, offsets, prior_shift  # noqa: E402

R121 = HERE.parent / "121_sprint_protocol"
_spec = importlib.util.spec_from_file_location("run121_a8_e1", R121 / "run_a8.py")
A8 = importlib.util.module_from_spec(_spec)  # read only: pool inputs and fold sets
_spec.loader.exec_module(A8)
S = A8.S
CACHE = R121 / "work" / "cache"
WORK = HERE / "work"
SEEDS = (42, 44)
N_BOOT, BOOT_SEED, MARGIN = 2000, 42, 0.02


def log(*a):
    io.log(*a, file=HERE / "run_log_e1.txt")


def load(name):
    with np.load(CACHE / name, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def img_layer_path(k):
    return WORK / f"e1_img_42_{k}.npz"


def stage_fit5():
    WORK.mkdir(exist_ok=True)
    D = S.inputs()
    fold = S.fold_sets(42)
    classes = np.array(D.classes)
    for k in range(5):
        path = img_layer_path(k)
        if path.exists():
            continue
        t0 = time.time()
        a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        P = np.full((len(a), len(classes)), np.nan)
        for i, (_, ib) in enumerate(families.inner_splits(D, a)):
            with np.load(CACHE / f"a5in_IMG092_42_{k}_{i}.npz", allow_pickle=False) as z:
                assert z["proba"].shape == (len(ib), len(classes))
                P[ib] = z["proba"]
        assert np.isfinite(P).all()
        fit = prior_shift.fit_fold(offsets.logp_from_proba(P), D.y[a], D.days[a], D.classes)
        out = {}
        for tag, name, field in (("a", f"a5_IMG092_42_{k}.npz", "proba_base"), ("b", f"a6_IMG092_42_{k}.npz", "proba")):
            ref = load(name)
            assert np.array_equal(np.sort(ref["rows"]), b)
            idx, _, names, pi, _ = prior_shift.predict_batch(ref[field], D.days[ref["rows"]], fit["T"], fit["b"],
                                                             fit["pi_s"], fit["alpha"], fit["offsets"])
            out[f"rows_{tag}"], out[f"pred_{tag}"] = ref["rows"], classes[idx].astype(str)
            out[f"day_names_{tag}"], out[f"day_pi_{tag}"] = names.astype(str), pi
        alpha = "inf" if np.isinf(fit["alpha"]) else float(fit["alpha"])
        meta = {"fold": k, "T": fit["T"], "alpha": alpha, "seconds": time.time() - t0}
        tmp = path.with_name(path.stem + ".partial.npz")
        np.savez_compressed(tmp, meta=json.dumps(meta), **out)
        tmp.replace(path)
        log(f"E1 image layer fold {k}: T {fit['T']:.4f}, alpha {alpha} ({meta['seconds']:.0f}s)")


# ------------------------------------------------------------------ estimators

def composition(labels, days, names, classes):
    """(n_days, n_classes) class proportions of `labels` per day in `names` order."""
    ci = {c: j for j, c in enumerate(classes)}
    out = np.zeros((len(names), len(classes)))
    di = {d: j for j, d in enumerate(names)}
    for d, v in zip(days, labels):
        out[di[d], ci[v]] += 1
    return out / out.sum(1, keepdims=True)


def gather(seed, D, names):
    """Per-day class-mix estimates {estimator: (n_days, n_classes)} for one seed, plus pooled predictions."""
    classes = list(D.classes)
    n = len(D.y)
    preds = {key: np.empty(n, dtype=object) for key in ("C1", "C2", "C4", "C5a", "C5b")}
    day_est = {key: {} for key in ("C3", "C3b", "C5a_em", "C5b_em", "C6")}
    have5 = seed == 42
    for k in range(5):
        a8, a10, img = load(f"a8_{seed}_{k}.npz"), load(f"a10_{seed}_{k}.npz"), load(f"a6_IMG092_{seed}_{k}.npz")
        rows = a8["rows"]
        assert np.array_equal(rows, a10["rows"]) and np.array_equal(np.sort(rows), np.sort(img["rows"]))
        preds["C1"][rows], preds["C2"][rows] = a8["pred"].astype(str), a10["pred"].astype(str)
        preds["C4"][img["rows"]] = img["pred"].astype(str)
        meta = json.loads(str(a10["meta"]))
        pi_s = np.array(meta["pi_s"])
        for d, pi in zip(a10["day_names"].astype(str), a10["day_pi"]):
            day_est["C3"][d] = pi
            day_est["C6"][d] = pi_s
        p = prior_shift.bcts_apply(offsets.logp_from_proba(a8["proba_base"]), meta["T"], np.array(meta["b"]))
        _, nm, pis, _ = prior_shift.adapt_by_day(p, D.days[rows], pi_s, 0.0)
        for d, pi in zip(nm.astype(str), pis):
            day_est["C3b"][d] = pi
        if have5:
            e = dict(np.load(img_layer_path(k), allow_pickle=False))
            for tag in ("a", "b"):
                preds[f"C5{tag}"][e[f"rows_{tag}"]] = e[f"pred_{tag}"]
                for d, pi in zip(e[f"day_names_{tag}"], e[f"day_pi_{tag}"]):
                    day_est[f"C5{tag}_em"][str(d)] = pi
    est = {}
    for key, p in preds.items():
        if key.startswith("C5") and not have5:
            continue
        assert all(v is not None for v in p)
        est[key] = composition(p.astype(str), D.days, names, classes)
    for key, dd in day_est.items():
        if key.startswith("C5") and not have5:
            continue
        assert set(dd) == set(names)
        est[key] = np.array([dd[d] for d in names])
    return est, preds


def boot_mean_diff(x, seed=BOOT_SEED):
    """Day bootstrap of the mean of per-day differences x; percentile 95% interval."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def describe(est, truth, classes):
    out = {}
    for key, q in est.items():
        l1 = np.abs(q - truth).sum(1)
        mae = np.abs(q - truth).mean(0)
        r = [float(np.corrcoef(q[:, j], truth[:, j])[0, 1]) if q[:, j].std() > 0 and truth[:, j].std() > 0 else None
             for j in range(len(classes))]
        rv = [v for v in r if v is not None]
        out[key] = {"mean_L1": float(l1.mean()), "median_L1": float(np.median(l1)), "max_L1": float(l1.max()),
                    "per_class_mae": dict(zip(classes, mae.round(5).tolist())),
                    "per_class_pearson": dict(zip(classes, r)), "median_pearson": float(np.median(rv)),
                    "_l1": l1}
    return out


PAIRS = (("C2", "C4", "primary"), ("C2", "C1", "secondary"), ("C3", "C2", "secondary"), ("C3b", "C2", "secondary"),
         ("C2", "C5a", "secondary"), ("C2", "C5b", "secondary"), ("C3b", "C4", "extra"), ("C6", "C2", "extra"))


def stage_report():
    D = S.inputs()
    classes = list(D.classes)
    names = np.unique(D.days)
    assert len(names) == 55
    truth = composition(D.y.astype(str), D.days, names, classes)
    res = {"label": "measurement only; no model changes", "n_days": 55, "n_crops": int(len(D.y)), "seeds": {}}
    for seed in SEEDS:
        est, preds = gather(seed, D, names)
        desc = describe(est, truth, classes)
        comps = []
        for new, ref, kind in PAIRS:
            if new not in desc or ref not in desc:
                continue
            m, lo, hi = boot_mean_diff(desc[new]["_l1"] - desc[ref]["_l1"])
            row = {"new": new, "ref": ref, "kind": kind, "mean_L1_diff": m, "ci95": [lo, hi],
                   "days_new_better": int((desc[new]["_l1"] < desc[ref]["_l1"]).sum())}
            if kind == "primary":
                row["within_margin_0.02"] = bool(hi < MARGIN)
            comps.append(row)
        f1 = {}
        for key in ("C1", "C2", "C4", "C5a", "C5b"):
            if key in preds and not (key.startswith("C5") and seed != 42):
                p = preds[key].astype(str)
                f1[key] = {"macro_f1": metrics.macro_f1(D.y, p, classes),
                           "accuracy": 100 * float((p == D.y.astype(str)).mean())}
        gaps = []
        if seed == 42:
            img092 = np.empty(len(D.y), dtype=object)
            for k in range(5):
                z = load(f"a5_IMG092_42_{k}.npz")
                img092[z["rows"]] = np.array(classes)[z["proba_base"].argmax(1)]
            img092 = img092.astype(str)
            f1["IMG092"] = {"macro_f1": metrics.macro_f1(D.y, img092, classes),
                            "accuracy": 100 * float((img092 == D.y.astype(str)).mean())}
            for ref, new in (("IMG092", "C5a"), ("C4", "C5b"), ("C2", "C5a"), ("C2", "C5b"), ("C2", "C4")):
                pr = img092 if ref == "IMG092" else preds[ref].astype(str)
                bt = metrics.paired_bootstrap(D.y, pr, preds[new].astype(str), D.days, classes, n_boot=N_BOOT, seed=BOOT_SEED)
                gaps.append({"ref": ref, "new": new, "diff": bt["diff_pp"], "ci95": [bt["lo"], bt["hi"]],
                             "fixes": bt["fixes"], "breaks": bt["breaks"]})
        for v in desc.values():
            v.pop("_l1")
        res["seeds"][str(seed)] = {"estimators": desc, "comparisons": comps, "macro_f1": f1, "f1_comparisons": gaps}
    io.write_json(HERE / "metrics_e1.json", res)
    for seed, r in res["seeds"].items():
        print(f"seed {seed}")
        for key, v in r["estimators"].items():
            print(f"  {key:7s} mean L1 {v['mean_L1']:.4f}  median r {v['median_pearson']:.3f}")
        for c in r["comparisons"]:
            print(f"  {c['new']}-{c['ref']} {c['mean_L1_diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] better on {c['days_new_better']}/55 ({c['kind']})")
        for key, v in r["macro_f1"].items():
            print(f"  F1 {key}: {v['macro_f1']:.2f} acc {v['accuracy']:.2f}")
        for g in r["f1_comparisons"]:
            print(f"  F1 {g['new']}-{g['ref']}: {g['diff']}  {g['ci95']}")


if __name__ == "__main__":
    {"fit5": stage_fit5, "report": stage_report}[sys.argv[1]]()
