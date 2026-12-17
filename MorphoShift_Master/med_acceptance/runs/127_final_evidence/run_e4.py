"""Run 127 E4: forward-in-time split (pool reused). Protocol: AMENDMENT.md section E4.

  run_e4.py split    day ordering, blocks, class counts -> work/e4/split.json
  run_e4.py v3       concept estimators, 3 inner fits and the outer fit (A8 path), offsets -> work/e4/v3.npz
  run_e4.py v32      the A10 layer on v3's inner out-of-fold log-probabilities -> work/e4/v32.npz
  run_e4.py img      IMG092, IMG092+A6, and both with the A10 layer -> work/e4/img.npz
  run_e4.py rf       R1, random forest on FeaturesV2 -> work/e4/rf.npz
  run_e4.py report   metrics_e4.json and REPORT_E4.md
  run_e4.py v3fit <in0|in1|in2|outer>   one EBM fit (started by `v3`)

Run with: prelock/.venv/Scripts/python.exe -I -B run_e4.py <stage>. Every stage resumes from work/e4/. Run 121 files are
read only: its helpers that write caches (`get_estimates`, `inner_logp`, `save_a5`) are not called.
"""

import json
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from morphoshift import arms, data, families, io, metrics, models, offsets, prior_shift  # noqa: E402

R121 = data.RUNS / "121_sprint_protocol"
WORK = HERE / "work" / "e4"
LOGFILE = WORK / "log.txt"
N_TRAIN_DAYS = 33
MIN_TEST = 10
RF_SEED = 42
# ROIname and roi_number identify the crop; IFCB_category and Class_vector are the label (the E2 list).
DROP = ("ROIname", "IFCB_category", "Class_vector", "roi_number")
FITS = ("in0", "in1", "in2", "outer")
MAX_PROCS = 2

_A8 = None


def log(*a):
    WORK.mkdir(parents=True, exist_ok=True)
    io.log(*a, file=LOGFILE)


def save_npz(path, **kw):
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, **kw)
    tmp.replace(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if "meta" in d:
        d["meta"] = json.loads(str(d["meta"]))
    return d


# ------------------------------------------------------------------ split

def day_key(name):
    station, date = name.split("|")
    if len(date) != 8 or not date.isdigit():
        raise ValueError("no YYYYMMDD date in day name " + name)
    return date, station


def split_days(day_names, n_train=N_TRAIN_DAYS):
    """(train days, test days), ordered by date, ties by station. The first `n_train` days train; a date found on both
    sides of the cut moves to the test block as a whole."""
    days = sorted(set(map(str, day_names)), key=day_key)
    test_dates = {day_key(d)[0] for d in days[n_train:]}
    train = [d for d in days[:n_train] if day_key(d)[0] not in test_dates]
    return train, [d for d in days if d not in set(train)]


# ------------------------------------------------------------------ run 121, read only

def a8():
    """Run 121 run_a8 (and through it run_a5, run_a6 and run.py), loaded read only. Its log is redirected here."""
    global _A8
    if _A8 is None:
        _A8 = models.load_module("run121_a8_e4", R121 / "run_a8.py")
        _A8.log = log
    return _A8


def r105():
    WORK.mkdir(parents=True, exist_ok=True)
    r = models.load_run105(WORK, WORK)
    models.copy_g8_inputs(WORK)
    return r


def blocks(D):
    s = io.read_json(WORK / "split.json")
    train, test = split_days(D.days)
    assert train == s["train_days"] and test == s["test_days"], "split.json does not match the split function"
    a, b = np.flatnonzero(np.isin(D.days, train)), np.flatnonzero(np.isin(D.days, test))
    assert len(a) + len(b) == len(D.days)
    arms.assert_fold_isolation(a, b, D.days, D.roi)
    return a, b


def stage_split():
    pool, reserved = data.load_pool()
    days, y = pool.day_group.to_numpy(str), pool["class"].to_numpy(str)
    train, test = split_days(days)
    in_train = np.isin(days, train)
    classes = sorted(set(y))
    counts = {c: {"train": int(((y == c) & in_train).sum()), "test": int(((y == c) & ~in_train).sum())} for c in classes}
    station = lambda ds: dict(sorted(Counter(day_key(d)[1] for d in ds).items()))  # noqa: E731
    g8_days = set(days[pool.role.to_numpy(str) == "train"])  # run 105's G8 table was computed on run 094 training days

    class D:
        pass
    D.y, D.days = y, days
    a = np.flatnonzero(in_train)
    inner = [{"fit_crops": int(len(ia)), "assess_crops": int(len(ib)), "fit_days": int(len(set(days[a[ia]]))),
              "fit_classes": int(len(set(y[a[ia]])))} for ia, ib in families.inner_splits(D, a)]
    moved = [d for d in sorted(set(days), key=day_key)[:N_TRAIN_DAYS] if d not in train]
    out = {"n_train_days": len(train), "n_test_days": len(test), "moved_by_same_date_rule": moved,
           "last_train_date": day_key(train[-1])[0], "cut_date_first_test": day_key(test[0])[0],
           "train_days": train, "test_days": test, "station_mix": {"train": station(train), "test": station(test)},
           "n_crops": {"train": int(in_train.sum()), "test": int((~in_train).sum())}, "class_counts": counts,
           "scored_classes": [c for c in classes if counts[c]["test"] >= MIN_TEST],
           "excluded_classes": [c for c in classes if counts[c]["test"] < MIN_TEST],
           "g8_days": {"total": len(g8_days), "in_test_block": len(g8_days & set(test))}, "inner_splits": inner}
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(WORK / "split.json", out)
    log("split", {k: out[k] for k in ("n_train_days", "n_test_days", "cut_date_first_test", "n_crops", "excluded_classes")})


# ------------------------------------------------------------------ v3 (A8 path)

def estimates(D, a, b):
    """The lines of run 121 `get_estimates`, with the cache under work/e4/."""
    path = WORK / "est.npz"
    if not path.exists():
        t0 = time.time()
        fp = arms.torch_fit_predict(D.x, D.rec[:, :16])
        assess, fit = arms.estimate_fold(D.x, D.rec[:, :16], D.days, D.y, a, b, fp)
        save_npz(path, a=a, b=b, assess=assess, fit=fit)
        log(f"concept estimates: {time.time() - t0:.0f}s")
    z = load_npz(path)
    assert np.array_equal(z["a"], a) and np.array_equal(z["b"], b)
    return {"assess": z["assess"], "fit": z["fit"]}


def fit_path(name):
    return WORK / f"a8_{name}.npz"


def stage_v3fit(name):
    A8 = a8()
    path = fit_path(name)
    if path.exists():
        return
    r = r105()
    D = A8.S.inputs()
    D8 = A8.R6.load_views(D)
    a, b = blocks(D)
    E = estimates(D, a, b)
    t0 = time.time()
    if name == "outer":
        res = A8.fit(D8, a, b, E, r, noise_proba=True)
        c = res["clean"]
        assert np.array_equal(c["rows"], b)
        meta = {"n_terms": res["n_terms"], "n_pairs": res["n_pairs"], "pairs": res["pairs"], "violations": res["violations"],
                "seconds": time.time() - t0, "kd": A8.KD, "ebm_params": A8.EBM}
        save_npz(path, rows=b, proba=c["proba"], share=c["share"], base_pred=c["pred"].astype(str), meta=json.dumps(meta))
    else:
        i = int(name[2:])
        ia, ib = families.inner_splits(D8, a)[i]
        ra, rb = a[ia], a[ib]
        arms.assert_fold_isolation(ra, rb, D8.days)
        res = A8.fit(D8, ra, rb, {"fit": E["fit"][ia], "assess": E["fit"][ib]}, r)
        assert np.array_equal(res["clean"]["rows"], rb)
        save_npz(path, rows=rb, proba=res["clean"]["proba"])
    log(f"EBM fit {name}: {time.time() - t0:.0f}s")


def inner_logp(D, a):
    """Pooled inner out-of-fold log-probabilities of v3, rows aligned with `a`."""
    P = np.full((len(a), len(D.classes)), np.nan)
    for i, (_, ib) in enumerate(families.inner_splits(D, a)):
        z = load_npz(fit_path(f"in{i}"))
        assert np.array_equal(z["rows"], a[ib])
        P[ib] = z["proba"]
    assert np.isfinite(P).all()
    return offsets.logp_from_proba(P)


def run_fits():
    todo = [n for n in FITS if not fit_path(n).exists()]
    running = {}
    while todo or running:
        while todo and len(running) < MAX_PROCS:
            n = todo.pop(0)
            out = open(WORK / f"fit_{n}_stdout.log", "w", encoding="utf-8")
            running[n] = (subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "v3fit", n],
                                           stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL), out)
            log("EBM fit started", n)
        time.sleep(10)
        for n, (p, out) in list(running.items()):
            if p.poll() is None:
                continue
            out.close()
            del running[n]
            if p.returncode != 0 or not fit_path(n).exists():
                for q, _ in running.values():
                    q.kill()
                raise SystemExit(f"EBM fit {n} failed (exit {p.returncode}); see work/e4/fit_{n}_stdout.log")


def stage_v3():
    if (WORK / "v3.npz").exists():
        return
    A8 = a8()
    r105()
    D = A8.S.inputs()
    a, b = blocks(D)
    estimates(D, a, b)
    run_fits()
    off, before, after = offsets.coordinate_ascent(inner_logp(D, a), D.y[a], D.classes)
    z = load_npz(fit_path("outer"))
    classes = np.array(D.classes)
    pred = classes[offsets.apply(offsets.logp_from_proba(z["proba"]), off)]
    meta = {**z["meta"], "inner_before": before, "inner_after": after, "offsets": dict(zip(D.classes, off.tolist()))}
    save_npz(WORK / "v3.npz", rows=b, roi=D.roi[b], pred=pred.astype(str), proba_base=z["proba"], offsets=off,
             share=z["share"], meta=json.dumps(meta))
    log(f"v3: inner macro-F1 {before:.4f} -> {after:.4f}; test macro-F1 {metrics.macro_f1(D.y[b], pred, D.classes):.4f}")


# ------------------------------------------------------------------ v3.2 (A10 layer)

def layer(lp_in, D, a, b, proba):
    """`prior_shift.fit_fold` on the training block, then `predict_batch` per test day."""
    fit = prior_shift.fit_fold(lp_in, D.y[a], D.days[a], D.classes)
    idx, prob, names, pi, iters = prior_shift.predict_batch(proba, D.days[b], fit["T"], fit["b"], fit["pi_s"],
                                                            fit["alpha"], fit["offsets"])
    jalpha = lambda v: "inf" if np.isinf(v) else float(v)  # noqa: E731
    meta = {"T": fit["T"], "b": fit["b"].tolist(), "pi_s": fit["pi_s"].tolist(), "alpha": jalpha(fit["alpha"]),
            "offsets": dict(zip(D.classes, fit["offsets"].tolist())), "nll_before": fit["nll_before"], "nll_after": fit["nll_after"],
            "grid": [{"alpha": jalpha(g["alpha"]), "inner_before": g["inner_before"], "inner_after": g["inner_after"]}
                     for g in fit["grid"]], "max_em_iterations": int(iters.max())}
    return {"pred": np.array(D.classes)[idx].astype(str), "proba": prob.astype(np.float32), "day_names": names.astype(str),
            "day_pi": pi}, meta


def stage_v32():
    if (WORK / "v32.npz").exists():
        return
    D = a8().S.inputs()
    a, b = blocks(D)
    z = load_npz(WORK / "v3.npz")
    assert np.array_equal(z["rows"], b)
    out, meta = layer(inner_logp(D, a), D, a, b, z["proba_base"])
    save_npz(WORK / "v32.npz", rows=b, roi=D.roi[b], meta=json.dumps(meta), **out)
    log(f"v3.2: T {meta['T']:.3f}, alpha {meta['alpha']}; test macro-F1 {metrics.macro_f1(D.y[b], out['pred'], D.classes):.4f}")


# ------------------------------------------------------------------ image heads

def stage_img():
    if (WORK / "img.npz").exists():
        return
    t0 = time.time()
    A8 = a8()
    D = A8.S.inputs()
    D8 = A8.R6.load_views(D)
    a, b = blocks(D)
    plain = arms.run_image_fold("IMG092", D, a, b)
    a6 = arms.run_image_fold("IMG092", D8, a, b)
    P = np.full((len(a), len(D.classes)), np.nan)
    for ia, ib in families.inner_splits(D, a):  # run 121 run_a5.inner_logp, image-head branch
        arms.assert_fold_isolation(a[ia], a[ib], D.days)
        res = arms.run_image_fold("IMG092", D, a[ia], a[ib])
        assert np.array_equal(res["clean"]["rows"], a[ib])
        P[ib] = res["clean"]["proba"]
    assert np.isfinite(P).all()
    lp_in = offsets.logp_from_proba(P)
    out = {"rows": b, "roi": D.roi[b], "inner_proba": P.astype(np.float32),
           "IMG092_pred": plain["clean"]["pred"].astype(str), "IMG092_proba": plain["clean"]["proba"],
           "IMG092_A6_pred": a6["clean"]["pred"].astype(str), "IMG092_A6_proba": a6["clean"]["proba"]}
    meta = {"aug_views": {"IMG092": plain["aug_views"], "IMG092+A6": a6["aug_views"]}}
    for tag, res in (("C5a", plain), ("C5b", a6)):
        got, lm = layer(lp_in, D, a, b, res["clean"]["proba"])
        out.update({f"{tag}_{k}": v for k, v in got.items()})
        meta["layer"] = lm  # the same fitted layer for both
    save_npz(WORK / "img.npz", meta=json.dumps(meta), **out)
    log(f"image heads: {time.time() - t0:.0f}s; test macro-F1 " + ", ".join(
        f"{n} {metrics.macro_f1(D.y[b], out[n + '_pred'], D.classes):.4f}" for n in ("IMG092", "IMG092_A6", "C5a", "C5b")))


# ------------------------------------------------------------------ R1

def join_features(chunks, rois, labels):
    """Feature rows of `rois`, in that order, keyed by ROIname (runs 020 and 097). Rows of other ROIs are discarded as
    each chunk is read. Returns (matrix with NaN for non-finite values, column names)."""
    want = set(rois)
    tab = pd.concat([c[c.ROIname.isin(want)] for c in chunks], ignore_index=True)
    if tab.ROIname.duplicated().any() or len(tab) != len(want):
        raise ValueError("missing or duplicate ROI in the feature table")
    tab = tab.set_index("ROIname").loc[list(rois)]
    if (tab.IFCB_category.to_numpy(str) != np.asarray(labels, str)).any():
        raise ValueError("feature table class differs from the pool class")
    names = [c for c in tab.columns if c not in DROP]
    X = tab[names].apply(pd.to_numeric, errors="raise").to_numpy(np.float64)
    return np.where(np.isfinite(X), X, np.nan), names


def stage_rf():
    from sklearn.ensemble import RandomForestClassifier
    if (WORK / "rf.npz").exists():
        return
    t0 = time.time()
    D = a8().S.inputs()
    a, b = blocks(D)
    with zipfile.ZipFile(data.DATA_ROOT / "FeaturesV2.zip") as z, z.open("FeaturesV2.csv") as f:
        X, names = join_features(pd.read_csv(f, chunksize=20000), D.roi, D.y)
    med = np.nanmedian(X[a], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    n_missing = int((~np.isfinite(X[b])).sum())
    X = np.where(np.isfinite(X), X, med)
    m = RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=4, random_state=RF_SEED).fit(X[a], D.y[a])
    assert list(m.classes_) == D.classes
    proba = m.predict_proba(X[b])
    pred = np.array(D.classes)[proba.argmax(1)]
    meta = {"n_features": len(names), "feature_names": names, "random_state": RF_SEED, "n_missing_test_values": n_missing,
            "seconds": time.time() - t0}
    save_npz(WORK / "rf.npz", rows=b, roi=D.roi[b], pred=pred.astype(str), proba=proba.astype(np.float32), meta=json.dumps(meta))
    log(f"R1: {len(names)} features, test macro-F1 {metrics.macro_f1(D.y[b], pred, D.classes):.4f} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ report

def class_mix(Q, truth, classes):
    """E1 metrics for estimated daily class proportions `Q` (days x classes) against `truth`."""
    l1 = np.abs(Q - truth).sum(1)
    r = [float(np.corrcoef(Q[:, j], truth[:, j])[0, 1]) if np.ptp(Q[:, j]) > 0 and np.ptp(truth[:, j]) > 0 else None  # ptp: std of a constant column is not 0
         for j in range(len(classes))]
    defined = [v for v in r if v is not None]
    return {"mean_l1": float(l1.mean()), "median_l1": float(np.median(l1)), "per_day_l1": l1.tolist(),
            "per_class_mae": dict(zip(classes, np.abs(Q - truth).mean(0).tolist())), "per_class_pearson": dict(zip(classes, r)),
            "median_pearson": float(np.median(defined)) if defined else None, "n_classes_with_pearson": len(defined)}


def proportions(values, days, order, classes):
    return np.array([[(values[days == d] == c).mean() for c in classes] for d in order])


LABEL = "pool reused"
MODEL_NAMES = ("v3", "v3.2", "IMG092", "IMG092+A6", "IMG092 + A10 layer", "IMG092+A6 + A10 layer", "R1")
COMPARISONS = (("v3.2", "v3"), ("v3.2", "IMG092+A6"), ("v3.2", "R1"))


def leakage_audit(split):
    g = split["g8_days"]
    row = lambda c, fitted, verdict, note: {"component": c, "fitted_on_test_block_days": fitted, "verdict": verdict, "note": note}  # noqa: E731
    return [
        row("Image feature backbone (`arms.head_x`, estimator input `x`): Swin-T", "no", "clean",
            "torchvision ImageNet-1K weights, frozen; external data. The two size inputs are log1p of the crop's own width and height."),
        row("A6 views (`x8.npz`, `x8_aug.npz`): mean over 8 dihedral views", "no", "clean",
            "The same frozen backbone, one crop at a time; nothing fitted."),
        row("Run 044 noisy training views (IMG092)", "no", "clean",
            "Per-crop noise seeded by ROI, encoded by the frozen backbone. Only views of training-block crops enter a fit. Which "
            "crops have a view was a random sample drawn from days on both sides, without fitting."),
        row("Run 044 noise03 views and run 103 noise03 library", "no", "clean", "Not scored in E4; no fit reads them."),
        row("Measurement library (`library.npz`, `library_dev.npz`)", "no", "clean",
            "Per-crop pixel measurements. Fill values are medians of the fitting rows."),
        row("Library family pruning (topology, protrusion, qc), swap column, run 105 monotone list and allowed pairs",
            "design choice", "**leak (selection)**",
            "Fixed in earlier runs from work on days that include test-block days."),
        row("Run 105 G8 swap table (`g8_corr.json`, copied into work/e4/)", "yes", "**leak (label-free)**",
            f"Correlations computed on run 105's {g['total']} training days, {g['in_test_block']} of them in the test block. It "
            "decides that one estimated input (FeretDiameter) is replaced by a library measurement. No labels enter."),
        row("Concept estimators", "no", "clean", "Refitted on the training block, with inner cross-fitting inside it."),
        row("Recorded concept values, direct inputs, symmetry cues", "no", "clean", "Per-crop values."),
        row("Run 105 residual (Ridge + PCA, 4 components)", "no", "clean", "Refitted on the fitting rows inside the fold code."),
        row("EBM head, A5 offsets", "no", "clean",
            "Fitted on the training block; offsets from its inner out-of-fold probabilities. `ref_ebm` is cloned (settings only)."),
        row("EBM and estimator settings (run 022 base, A4, residual size 4), concept schema, choice of A6/A5/A10 and R1 inputs",
            "design choice", "**leak (selection)**",
            "Chosen by cross-validation or earlier runs over days that include test-block days. This is the 'pool reused' label."),
        row("A10 layer (temperature, bias, alpha, offsets, source prior)", "no", "clean",
            "Fitted on training-block inner out-of-fold probabilities. EM reads each test day's unlabelled crops (transductive)."),
        row("Image heads (scaler and logistic regression)", "no", "clean", "Fitted on the training block."),
        row("FeaturesV2 (R1)", "no", "clean",
            "Per-crop features shipped with the dataset. Missing values are filled with training-block medians."),
    ]


def stage_report():
    D = a8().S.inputs()
    a, b = blocks(D)
    split = io.read_json(WORK / "split.json")
    classes, scored = D.classes, split["scored_classes"]
    assert scored == classes, "paired_bootstrap averages over all classes; a subset needs its own bootstrap"
    z = {n: load_npz(WORK / f"{n}.npz") for n in ("v3", "v32", "img", "rf")}
    assert all(np.array_equal(v["rows"], b) and v["roi"].astype(str).tolist() == D.roi[b].tolist() for v in z.values())
    img = z["img"]
    pred = {"v3": z["v3"]["pred"], "v3.2": z["v32"]["pred"], "IMG092": img["IMG092_pred"], "IMG092+A6": img["IMG092_A6_pred"],
            "IMG092 + A10 layer": img["C5a_pred"], "IMG092+A6 + A10 layer": img["C5b_pred"], "R1": z["rf"]["pred"]}
    pred = {k: v.astype(str) for k, v in pred.items()}
    y, days = D.y[b], D.days[b]
    scores = {k: {"macro_f1": metrics.macro_f1(y, p, scored), "accuracy": metrics.accuracy(y, p),
                  "per_class_f1": dict(zip(classes, metrics.per_class_f1(y, p, classes).tolist()))} for k, p in pred.items()}
    comparisons = [{"comparison": f"{new} - {ref}", **metrics.paired_bootstrap(y, pred[ref], pred[new], days, scored, 2000, 42)}
                   for new, ref in COMPARISONS]

    order = split["test_days"]
    truth = proportions(y, days, order, classes)
    mix = {f"{k}: counts": class_mix(proportions(p, days, order, classes), truth, classes) for k, p in pred.items()}
    for label, names, pi in (("v3.2: EM prior", z["v32"]["day_names"], z["v32"]["day_pi"]),
                             ("IMG092 + A10 layer: EM prior", img["C5a_day_names"], img["C5a_day_pi"]),
                             ("IMG092+A6 + A10 layer: EM prior", img["C5b_day_names"], img["C5b_day_pi"])):
        pos = {str(d): i for i, d in enumerate(names)}
        mix[label] = class_mix(pi[[pos[d] for d in order]], truth, classes)
    pi_s = np.bincount([classes.index(v) for v in D.y[a]], minlength=len(classes)) / len(a)
    mix["Training-block mix (null)"] = class_mix(np.tile(pi_s, (len(order), 1)), truth, classes)

    v3m, rfm = z["v3"]["meta"], z["rf"]["meta"]
    out = {"label": LABEL, "split": split, "bootstrap": {"n_boot": 2000, "seed": 42, "block": "day group", "n_blocks": len(order)},
           "n_test_crops": int(len(b)), "scores": scores, "comparisons": comparisons, "class_mix": mix,
           "v3": {k: v3m[k] for k in ("inner_before", "inner_after", "offsets", "n_terms", "n_pairs", "violations", "seconds", "kd",
                                      "ebm_params")} | {"residual_share_test": float(z["v3"]["share"].mean())},
           "v3.2_layer": z["v32"]["meta"], "image": img["meta"],
           "R1": {k: rfm[k] for k in ("n_features", "random_state", "n_missing_test_values")},
           "dropped_components": [], "leakage_audit": leakage_audit(split)}
    io.write_json(HERE / "metrics_e4.json", out)
    (HERE / "REPORT_E4.md").write_text(report_text(out, classes), encoding="utf-8")
    log("report written")


def report_text(m, classes):
    s = m["split"]
    n = s["n_train_days"], s["n_test_days"]
    mix_of = lambda d: ", ".join(f"{k} {v}" for k, v in d.items())  # noqa: E731
    L = ["# Run 127 E4: forward-in-time split (pool reused)", "",
         "**Pool reused.** Every design choice of v3 and v3.2 was made by cross-validation over these 55 days, so this is **not a "
         "held-out test**. It measures how the models extrapolate forward in time.", "",
         f"Models were refitted on the {n[0]} earliest day groups and scored on the {n[1]} latest ({m['n_test_crops']:,} crops, "
         "15 classes).", "",
         "## Scores on the test block", "", "| Model | Macro-F1 | Accuracy |", "|---|---|---|"]
    L += [f"| {k} | {m['scores'][k]['macro_f1']:.2f} | {m['scores'][k]['accuracy']:.2f} |" for k in MODEL_NAMES]
    L += ["", "The two rows with the A10 layer on the image head are measurements only. For `IMG092+A6 + A10 layer` the layer was "
          "fitted on inner probabilities without the 8-view averaging (the mismatch declared under E1).", "",
          "## Comparisons (macro-F1 points)", "",
          f"Paired day-block bootstrap over the {m['bootstrap']['n_blocks']} test days, {m['bootstrap']['n_boot']:,} resamples, "
          f"seed {m['bootstrap']['seed']}.", "", "| Comparison | Difference | 95% interval | Fixes | Breaks |", "|---|---|---|---|---|"]
    for c in m["comparisons"]:
        L.append(f"| {c['comparison']} | {c['diff_pp']:+.2f} | {c['lo']:.2f} to {c['hi']:.2f} | {c['fixes']:,} | {c['breaks']:,} |")
    L += ["", "## Per-class F1 on the test block", "", "| Class | Test crops | " + " | ".join(MODEL_NAMES) + " |",
          "|---|---|" + "---|" * len(MODEL_NAMES)]
    for c in classes:
        L.append(f"| {c} | {s['class_counts'][c]['test']:,} | " + " | ".join(f"{m['scores'][k]['per_class_f1'][c]:.2f}"
                                                                            for k in MODEL_NAMES) + " |")
    L += ["", "## Daily class-mix error on the test days (E1 metrics)", "",
          "L1 distance between the estimated and true class proportions of each day. Pearson r is across the test days, per class.",
          "", "| Estimator | Mean L1 | Median L1 | Median per-class r | Classes with r |", "|---|---|---|---|---|"]
    for k, v in m["class_mix"].items():
        r = "undefined" if v["median_pearson"] is None else f"{v['median_pearson']:.3f}"
        L.append(f"| {k} | {v['mean_l1']:.4f} | {v['median_l1']:.4f} | {r} | {v['n_classes_with_pearson']} |")
    shown = ("v3: counts", "v3.2: counts", "v3.2: EM prior", "IMG092+A6: counts", "R1: counts")
    L += ["", "Per-class mean absolute error of the daily proportion:", "", "| Class | " + " | ".join(shown) + " |",
          "|---|" + "---|" * len(shown)]
    for c in classes:
        L.append(f"| {c} | " + " | ".join(f"{m['class_mix'][k]['per_class_mae'][c]:.4f}" for k in shown) + " |")
    L += ["", "## Split", "",
          f"- Day groups ordered by date, ties by station name. First test date: **{s['cut_date_first_test']}**; last training date: "
          f"{s['last_train_date']}.",
          f"- Days: {n[0]} training, {n[1]} test. Crops: {s['n_crops']['train']:,} training, {s['n_crops']['test']:,} test.",
          f"- The amendment's cut is after {N_TRAIN_DAYS} days. Its same-date rule moved {len(s['moved_by_same_date_rule'])} day(s) "
          f"to the test block: {', '.join(s['moved_by_same_date_rule']) or 'none'}.",
          f"- Stations, training: {mix_of(s['station_mix']['train'])}.",
          f"- Stations, test: {mix_of(s['station_mix']['test'])}.",
          f"- Scored classes: {len(s['scored_classes'])} (at least {MIN_TEST} test crops). Excluded: "
          f"{', '.join(s['excluded_classes']) or 'none'}.", "",
          "| Class | Training crops | Test crops |", "|---|---|---|"]
    L += [f"| {c} | {s['class_counts'][c]['train']:,} | {s['class_counts'][c]['test']:,} |" for c in classes]
    v3, lay = m["v3"], m["v3.2_layer"]
    L += ["", "## What was refitted", "",
          "- **Dropped components: none.** v3 (A0+A4+A6+A5 through the A8 path), v3.2, IMG092, IMG092+A6, the A10 layer on the image "
          "head, and R1 were all refitted.",
          f"- v3: {v3['n_terms']} terms ({v3['n_pairs']} pairs), {v3['violations']} non-monotone declared curves, residual decision "
          f"share on the test block {100 * v3['residual_share_test']:.2f}%; inner macro-F1 {v3['inner_before']:.2f} before and "
          f"{v3['inner_after']:.2f} after the offsets.",
          f"- v3.2 layer: T {lay['T']:.3f}, alpha {lay['alpha']}.",
          f"- Image-head layer: T {m['image']['layer']['T']:.3f}, alpha {m['image']['layer']['alpha']}; "
          f"{m['image']['aug_views']['IMG092']:,} noisy training views.",
          f"- R1: {m['R1']['n_features']} FeaturesV2 columns ({', '.join(DROP)} dropped), 500 trees, `random_state` "
          f"{m['R1']['random_state']} (one seed; E4 has no fold seeds).", "",
          "## Leakage audit", "",
          "Was the component fitted or chosen on any test-block day?", "",
          "| Component | On test-block days | Verdict | Note |", "|---|---|---|---|"]
    L += [f"| {r['component']} | {r['fitted_on_test_block_days']} | {r['verdict']} | {r['note']} |" for r in m["leakage_audit"]]
    L += ["", "No component was fitted earlier on all 55 days, and no model weights from an earlier fit on this pool enter a model "
          "scored here. The leaks are choices made on days that include test-block days, so the scores may be higher than those of "
          "a design fixed before the test block.", "",
          "## Limits", "",
          "- Pool reused; one split, one fit per model. The interval covers test-day sampling only, not the choice of cut.",
          "- v3.2 is transductive within a day: a day's crops are classified as one batch.",
          "- Inner scores of v3 use the Addendum D approximation (fit-side estimates for inner assessment rows).",
          "- No multiplicity correction. No reserved crop was read."]
    return "\n".join(L) + "\n"


STAGES = {"split": stage_split, "v3": stage_v3, "v32": stage_v32, "img": stage_img, "rf": stage_rf, "report": stage_report}

if __name__ == "__main__":
    if sys.argv[1] == "v3fit":
        stage_v3fit(sys.argv[2])
    else:
        STAGES[sys.argv[1]]()
