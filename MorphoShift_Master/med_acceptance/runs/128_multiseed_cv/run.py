"""Run 128: split-seed variation of v3, v3.2, IMG092+A6 (with and without the A10 layer) and R1. Protocol: AMENDMENT.md.

  run.py folds                 seeds 43, 45, 46 by the random day split rule -> folds.json
  run.py all                   driver: estimates, EBM fits (at most 2 processes), per-fold models as soon as a fold's fits
                               exist, then the report. Resumes from work/.
  run.py fit <seed> <k> <name> one EBM fit, name in0 | in1 | in2 | outer (started by `all`)
  run.py post <seed> <k>       v3, v3.2, image heads and R1 for one outer fold (also run by `all`)
  run.py report                metrics.json and REPORT.md (seeds 42 and 44 read from runs 121 and 127)

Run with: prelock/.venv/Scripts/python.exe -I -B run.py <stage>. Runs 121 and 127 are read only: their cache-writing
helpers (`get_estimates`, `inner_logp`, `save_a5`) are not called; run 127 `run_e4.py` supplies `layer` and `join_features`.
"""

import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from morphoshift import arms, data, families, folds, io, metrics, models, offsets  # noqa: E402

R121 = data.RUNS / "121_sprint_protocol"
R127 = data.RUNS / "127_final_evidence"
WORK = HERE / "work"
LOGFILE = HERE / "run_log.txt"
NEW_SEEDS = (43, 45, 46)
OLD_SEEDS = (42, 44)
FITS = ("in0", "in1", "in2", "outer")
MAX_PROCS = 2
N_BOOT, BOOT_SEED = 2000, 42
HALF_WIDTH_42 = 0.87  # seed-42 bootstrap half-width of v3.2 - v3 (run 121 A10: -0.21 to 1.53), fixed in the amendment
MODELS = ("v3", "v3.2", "IMG092+A6", "IMG092+A6 + A10 layer", "R1")
GAPS = (("v3.2", "IMG092+A6"), ("v3", "IMG092+A6"), ("v3.2", "IMG092+A6 + A10 layer"), ("v3.2", "v3"), ("v3", "R1"),
        ("v3.2", "R1"))

_A8 = _E4 = _D = _D8 = None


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


# ------------------------------------------------------------------ runs 121 and 127, read only

def a8():
    global _A8
    if _A8 is None:
        _A8 = models.load_module("run121_a8_r128", R121 / "run_a8.py")
        _A8.log = log  # `A8.fit` logs through this name; nothing is appended to run 121 logs
    return _A8


def e4():
    global _E4
    if _E4 is None:
        _E4 = models.load_module("run127_e4_r128", R127 / "run_e4.py")
    return _E4


def r105():
    r = models.load_run105(WORK, WORK)
    models.copy_g8_inputs(WORK)
    return r


def inputs():
    global _D
    if _D is None:
        _D = a8().S.inputs()
    return _D


def views():
    global _D8
    if _D8 is None:
        _D8 = a8().R6.load_views(inputs())
    return _D8


# ------------------------------------------------------------------ folds

def partition(f, days):
    return frozenset(frozenset(np.unique(days[f == k]).tolist()) for k in np.unique(f))


def stage_folds():
    if (HERE / "folds.json").exists():
        return
    pool, reserved = data.load_pool()
    assert not set(pool.ROI) & reserved
    days, y = pool.day_group.to_numpy(str), pool["class"].to_numpy(str)
    old = io.read_json(R121 / "folds.json")
    seen = [partition(np.array([old["seeds"][str(s)]["fold_of"][r] for r in pool.ROI]), days) for s in OLD_SEEDS]
    out = {"rule": "random_day_split (run 121 Addendum A)", "split_sha256": data.SPLIT_SHA, "n_rois": len(pool),
           "n_days": int(pool.day_group.nunique()), "seeds": {}, "replaced": []}
    candidates = list(NEW_SEEDS) + list(range(47, 200))
    while len(out["seeds"]) < len(NEW_SEEDS):
        s = candidates.pop(0)
        f, draw = folds.random_day_folds(y, days, s)
        p = partition(f, days)
        if p in seen:
            out["replaced"].append(s)
            log(f"seed {s} repeats an earlier assignment; replaced by the next unused integer")
            continue
        seen.append(p)
        out["seeds"][str(s)] = {"draw": draw, "fold_of": dict(zip(pool.ROI, map(int, f))), "folds": folds.summarise(y, days, f)}
    io.write_json(HERE / "folds.json", out)
    log("folds written", io.sha256(HERE / "folds.json"),
        {s: [v["n"] for v in out["seeds"][s]["folds"].values()] for s in out["seeds"]}, "replaced", out["replaced"])


def seeds():
    return [int(s) for s in io.read_json(HERE / "folds.json")["seeds"]]


def fold_rows(seed, k):
    D = inputs()
    fj = io.read_json(HERE / "folds.json")["seeds"][str(seed)]["fold_of"]
    f = np.array([fj[r] for r in D.roi])
    folds.check_day_integrity(D.days, f)
    a, b = np.flatnonzero(f != k), np.flatnonzero(f == k)
    arms.assert_fold_isolation(a, b, D.days, D.roi)
    return a, b


# ------------------------------------------------------------------ v3 fits

def est_path(seed, k):
    return WORK / f"est_{seed}_{k}.npz"


def estimates(seed, k):
    """The lines of run 121 `get_estimates`, with the cache under work/."""
    D = inputs()
    a, b = fold_rows(seed, k)
    path = est_path(seed, k)
    if not path.exists():
        t0 = time.time()
        fp = arms.torch_fit_predict(D.x, D.rec[:, :16])
        assess, fit = arms.estimate_fold(D.x, D.rec[:, :16], D.days, D.y, a, b, fp)
        save_npz(path, a=a, b=b, assess=assess, fit=fit)
        log(f"concept estimates seed {seed} fold {k}: {time.time() - t0:.0f}s")
    z = load_npz(path)
    assert np.array_equal(z["a"], a) and np.array_equal(z["b"], b)
    return {"assess": z["assess"], "fit": z["fit"]}


def fit_path(seed, k, name):
    return WORK / f"fit_{seed}_{k}_{name}.npz"


def stage_fit(seed, k, name):
    A8 = a8()
    path = fit_path(seed, k, name)
    if path.exists():
        return
    assert est_path(seed, k).exists(), "estimates are made by the driver"
    r = r105()
    D, D8 = inputs(), views()
    a, b = fold_rows(seed, k)
    E = estimates(seed, k)
    t0 = time.time()
    if name == "outer":
        res = A8.fit(D8, a, b, E, r)
        c = res["clean"]
        assert np.array_equal(c["rows"], b)
        meta = {"n_terms": res["n_terms"], "n_pairs": res["n_pairs"], "pairs": res["pairs"], "violations": res["violations"],
                "seconds": time.time() - t0, "kd": A8.KD, "ebm_params": A8.EBM}
        save_npz(path, rows=b, proba=c["proba"], share=c["share"], base_pred=c["pred"].astype(str), meta=json.dumps(meta))
    else:
        ia, ib = families.inner_splits(D8, a)[int(name[2:])]
        ra, rb = a[ia], a[ib]
        arms.assert_fold_isolation(ra, rb, D8.days)
        res = A8.fit(D8, ra, rb, {"fit": E["fit"][ia], "assess": E["fit"][ib]}, r)
        assert np.array_equal(res["clean"]["rows"], rb)
        save_npz(path, rows=rb, proba=res["clean"]["proba"])
    log(f"EBM fit seed {seed} fold {k} {name}: {time.time() - t0:.0f}s")


def inner_logp(seed, k, a):
    D = inputs()
    P = np.full((len(a), len(D.classes)), np.nan)
    for i, (_, ib) in enumerate(families.inner_splits(D, a)):
        z = load_npz(fit_path(seed, k, f"in{i}"))
        assert np.array_equal(z["rows"], a[ib])
        P[ib] = z["proba"]
    assert np.isfinite(P).all()
    return offsets.logp_from_proba(P)


# ------------------------------------------------------------------ per-fold models

def post_path(seed, k):
    return WORK / f"post_{seed}_{k}.npz"


_FEAT = None


def features():
    """FeaturesV2 rows of the pool in `inputs()` order (NaN for non-finite values), cached under work/."""
    global _FEAT
    if _FEAT is None:
        path = WORK / "featuresv2.npz"
        D = inputs()
        if not path.exists():
            with zipfile.ZipFile(data.DATA_ROOT / "FeaturesV2.zip") as z, z.open("FeaturesV2.csv") as f:
                X, names = e4().join_features(pd.read_csv(f, chunksize=20000), D.roi, D.y)
            save_npz(path, X=X, names=np.array(names), roi=D.roi.astype(str))
        z = load_npz(path)
        assert z["roi"].tolist() == D.roi.astype(str).tolist()
        _FEAT = z["X"], z["names"].tolist()
    return _FEAT


def stage_post(seed, k):
    from sklearn.ensemble import RandomForestClassifier
    path = post_path(seed, k)
    if path.exists():
        return
    t0 = time.time()
    D, D8 = inputs(), views()
    classes = np.array(D.classes)
    a, b = fold_rows(seed, k)
    lp_in = inner_logp(seed, k, a)
    # v3: offsets on the inner out-of-fold probabilities, applied to the outer probabilities
    off, before, after = offsets.coordinate_ascent(lp_in, D.y[a], D.classes)
    z = load_npz(fit_path(seed, k, "outer"))
    assert np.array_equal(z["rows"], b)
    v3 = classes[offsets.apply(offsets.logp_from_proba(z["proba"]), off)].astype(str)
    # v3.2: the A10 layer
    v32, lay = e4().layer(lp_in, D, a, b, z["proba"])
    # image heads: IMG092+A6, and the layer fitted on IMG092 inner probabilities applied to it (run 127 C5b)
    img = arms.run_image_fold("IMG092", D8, a, b)
    P = np.full((len(a), len(D.classes)), np.nan)
    for ia, ib in families.inner_splits(D, a):
        arms.assert_fold_isolation(a[ia], a[ib], D.days)
        res = arms.run_image_fold("IMG092", D, a[ia], a[ib])
        assert np.array_equal(res["clean"]["rows"], a[ib])
        P[ib] = res["clean"]["proba"]
    assert np.isfinite(P).all() and np.array_equal(img["clean"]["rows"], b)
    c5b, lay_img = e4().layer(offsets.logp_from_proba(P), D, a, b, img["clean"]["proba"])
    # R1: random forest on FeaturesV2, training-fold medians for missing values
    X, names = features()
    med = np.nanmedian(X[a], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xf = np.where(np.isfinite(X), X, med)
    rf = RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=4, random_state=seed).fit(Xf[a], D.y[a])
    assert list(rf.classes_) == D.classes
    r1 = classes[rf.predict_proba(Xf[b]).argmax(1)].astype(str)
    meta = {"seed": seed, "fold": k, "n_rows": int(len(b)), "inner_before": before, "inner_after": after,
            "offsets": dict(zip(D.classes, off.tolist())), "v3_fit": z["meta"], "layer_v3": lay, "layer_img": lay_img,
            "aug_views": img["aug_views"], "rf_features": len(names), "seconds": time.time() - t0}
    save_npz(path, rows=b, v3=v3, v32=v32["pred"], img=img["clean"]["pred"].astype(str), c5b=c5b["pred"], r1=r1,
             share=z["share"], meta=json.dumps(meta))
    y = D.y[b]
    log(f"post seed {seed} fold {k}: macro-F1 v3 {metrics.macro_f1(y, v3, D.classes):.2f}, v3.2 "
        f"{metrics.macro_f1(y, v32['pred'], D.classes):.2f}, IMG092+A6 {metrics.macro_f1(y, img['clean']['pred'], D.classes):.2f}, "
        f"+layer {metrics.macro_f1(y, c5b['pred'], D.classes):.2f}, R1 {metrics.macro_f1(y, r1, D.classes):.2f}; "
        f"T {lay['T']:.3f} alpha {lay['alpha']} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ driver

def stage_all():
    stage_folds()
    r105()  # copies run 105's G8 inputs once, before any fitting process starts
    jobs = [(s, k, n) for s in seeds() for k in range(5) for n in FITS if not fit_path(s, k, n).exists()]
    running = {}

    def post_ready():
        for s in seeds():
            for k in range(5):
                if not post_path(s, k).exists() and all(fit_path(s, k, n).exists() for n in FITS):
                    stage_post(s, k)

    post_ready()
    while jobs or running:
        while jobs and len(running) < MAX_PROCS:
            s, k, n = jobs.pop(0)
            estimates(s, k)
            out = open(WORK / f"fit_{s}_{k}_{n}_stdout.log", "w", encoding="utf-8")
            running[(s, k, n)] = (subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "fit", str(s), str(k), n],
                                                   stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL), out)
            log("EBM fit started", s, k, n)
        time.sleep(15)
        for key, (p, out) in list(running.items()):
            if p.poll() is None:
                continue
            out.close()
            del running[key]
            if p.returncode != 0 or not fit_path(*key).exists():
                for q, _ in running.values():
                    q.kill()
                raise SystemExit(f"EBM fit {key} failed (exit {p.returncode}); see work/fit_{key[0]}_{key[1]}_{key[2]}_stdout.log")
            post_ready()
    post_ready()
    stage_report()
    log("EXIT=0 run 128 complete")


# ------------------------------------------------------------------ report

def balanced_accuracy(y, p, classes):
    return 100 * float(np.mean([(p[y == c] == c).mean() for c in classes]))


def old_seed_preds(seed):
    """Seeds 42 and 44 from the run 121 and run 127 out-of-fold files, checked against their reported scores."""
    D = inputs()
    roi = D.roi.astype(str).tolist()

    def csv(name, col):
        df = pd.read_csv(R121 / "work" / name, dtype=str, keep_default_na=False)
        assert df.ROI.tolist() == roi
        return df[col].to_numpy(str)
    pred = {"v3": csv(f"oof_a8_{seed}.csv", "A8"), "v3.2": csv(f"oof_a10_{seed}.csv", "A10"),
            "IMG092+A6": csv(f"oof_a6_{seed}.csv", "IMG092_A6")}
    z = load_npz(R127 / "work" / f"e2_R1_{seed}.npz")
    pos = {r: i for i, r in enumerate(z["roi"].astype(str))}
    pred["R1"] = z["pred"].astype(str)[[pos[r] for r in roi]]
    files = [R127 / "work" / f"e1_img_{seed}_{k}.npz" for k in range(5)]
    if all(f.exists() for f in files):
        c5b = np.full(len(roi), "", dtype=object)
        for f in files:
            e = load_npz(f)
            c5b[e["rows_b"]] = e["pred_b"].astype(str)
        assert (c5b != "").all()
        pred["IMG092+A6 + A10 layer"] = c5b.astype(str)
    e1 = io.read_json(R127 / "metrics_e1.json")["seeds"][str(seed)]["macro_f1"]
    check = {"v3": "C1", "v3.2": "C2", "IMG092+A6": "C4", "IMG092+A6 + A10 layer": "C5b"}
    for m, c in check.items():
        if m in pred and c in e1:
            assert abs(metrics.macro_f1(D.y, pred[m], D.classes) - e1[c]["macro_f1"]) < 1e-6, (seed, m)
    share = io.read_json(R121 / "metrics_a8.json")["residual_share"][str(seed)]["A8"]["mean"]
    return pred, share, "StratifiedGroupKFold(5, shuffle)" if seed == 42 else "random_day_split (Addendum A)"


def new_seed_preds(seed):
    D = inputs()
    n = len(D.y)
    pred = {m: np.full(n, "", dtype=object) for m in MODELS}
    share = np.full(n, np.nan)
    keys = {"v3": "v3", "v3.2": "v32", "IMG092+A6": "img", "IMG092+A6 + A10 layer": "c5b", "R1": "r1"}
    for k in range(5):
        z = load_npz(post_path(seed, k))
        for m, key in keys.items():
            pred[m][z["rows"]] = z[key].astype(str)
        share[z["rows"]] = z["share"]
    assert all((v != "").all() for v in pred.values()) and np.isfinite(share).all()
    return {m: v.astype(str) for m, v in pred.items()}, float(share.mean()), "random_day_split (Addendum A)"


def summary(values):
    v = np.array(values, float)
    if not len(v):
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "min": float(v.min()), "max": float(v.max())}


def stage_report():
    D = inputs()
    classes = D.classes
    done = [s for s in seeds() if all(post_path(s, k).exists() for k in range(5))]
    missing = [s for s in seeds() if s not in done]
    per_seed = {}
    for seed in list(OLD_SEEDS) + done:
        pred, share, rule = old_seed_preds(seed) if seed in OLD_SEEDS else new_seed_preds(seed)
        sc = {m: {"macro_f1": metrics.macro_f1(D.y, p, classes), "accuracy": metrics.accuracy(D.y, p),
                  "balanced_accuracy": balanced_accuracy(D.y, p, classes),
                  "per_class_f1": dict(zip(classes, metrics.per_class_f1(D.y, p, classes).tolist()))} for m, p in pred.items()}
        gaps = {f"{new} - {ref}": metrics.paired_bootstrap(D.y, pred[ref], pred[new], D.days, classes, N_BOOT, BOOT_SEED)
                for new, ref in GAPS if new in pred and ref in pred}
        per_seed[str(seed)] = {"fold_rule": rule, "scores": sc, "gaps": gaps, "v3_residual_share": share}
        log(f"seed {seed} scored: " + ", ".join(f"{m} {v['macro_f1']:.2f}" for m, v in sc.items()))
    across = {}
    for subset, label in ((list(per_seed), "all seeds"), ([s for s in per_seed if s != "42"], "random-split seeds")):
        across[label] = {"seeds": subset,
                         "macro_f1": {m: summary([per_seed[s]["scores"][m]["macro_f1"] for s in subset if m in per_seed[s]["scores"]])
                                      for m in MODELS},
                         "gaps": {}}
        for new, ref in GAPS:
            g = f"{new} - {ref}"
            vals = [per_seed[s]["gaps"][g]["diff_pp"] for s in subset if g in per_seed[s]["gaps"]]
            if vals:
                across[label]["gaps"][g] = {**summary(vals), "same_sign_every_seed": bool(all(v > 0 for v in vals) or all(v < 0 for v in vals))}
    g42 = per_seed["42"]["gaps"]["v3.2 - v3"]
    hw = (g42["hi"] - g42["lo"]) / 2
    sd = across["all seeds"]["macro_f1"]["v3.2"]["sd"]
    out = {"label": "pool reused; measurement only; nothing adopted", "seeds_new_done": done, "seeds_new_missing": missing,
           "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "block": "day group"}, "per_seed": per_seed, "across": across,
           "reading_rule": {"v3.2_macro_f1_sd_all_seeds": sd, "half_width_seed42_v32_minus_v3_recomputed": hw,
                            "half_width_fixed_in_amendment": HALF_WIDTH_42,
                            "split_moves_scores_more_than_intervals": None if sd is None else bool(sd > HALF_WIDTH_42)},
           "folds": {s: {k: v["n"] for k, v in f["folds"].items()} for s, f in io.read_json(HERE / "folds.json")["seeds"].items()},
           "replaced_seeds": io.read_json(HERE / "folds.json")["replaced"]}
    io.write_json(HERE / "metrics.json", out)
    (HERE / "REPORT.md").write_text(report_text(out, classes), encoding="utf-8")
    log("report written; new seeds done", done, "missing", missing)


def report_text(m, classes):
    f = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
    seeds_ = list(m["per_seed"])
    L = ["# Run 128: split-seed variation (pool reused, measurement only)", "",
         "**Pool reused; nothing adopted.** Every model was refitted per outer fold on the 55-day pool. Only the assignment of days "
         "to folds changes between seeds; fitting seeds are fixed, so fitting-seed variation stays unmeasured.", "",
         f"Seeds: {', '.join(seeds_)}. Seed 42 uses StratifiedGroupKFold, the others run 094's random day split. Seeds 42 and 44 are "
         "read from runs 121 and 127." + (f" Not finished: {', '.join(map(str, m['seeds_new_missing']))}." if m["seeds_new_missing"] else ""), "",
         "## Macro-F1 per seed (pooled out-of-fold, 36,983 crops)", "",
         "| Model | " + " | ".join(f"Seed {s}" for s in seeds_) + " | Mean | SD | Min to max |", "|---|" + "---|" * (len(seeds_) + 3)]
    for mod in MODELS:
        a = m["across"]["all seeds"]["macro_f1"][mod]
        L.append(f"| {mod} | " + " | ".join(f(m["per_seed"][s]["scores"].get(mod, {}).get("macro_f1")) for s in seeds_) +
                 f" | {f(a['mean'])} | {f(a['sd'])} | {f(a['min'])} to {f(a['max'])} |")
    L += ["", "## Gaps per seed (macro-F1 points, paired day-block bootstrap 95% interval)", "",
          "| Gap | " + " | ".join(f"Seed {s}" for s in seeds_) + " |", "|---|" + "---|" * len(seeds_)]
    for new, ref in GAPS:
        g = f"{new} - {ref}"
        cells = []
        for s in seeds_:
            v = m["per_seed"][s]["gaps"].get(g)
            cells.append("n/a" if v is None else f"{v['diff_pp']:+.2f} ({v['lo']:.2f} to {v['hi']:.2f})")
        L.append(f"| {g} | " + " | ".join(cells) + " |")
    for label, a in m["across"].items():
        L += ["", f"## Across seeds: {label} ({', '.join(a['seeds'])})", "",
              "| Gap | Seeds | Mean | SD | Min to max | Same sign at every seed |", "|---|---|---|---|---|---|"]
        for g, v in a["gaps"].items():
            L.append(f"| {g} | {v['n']} | {v['mean']:+.2f} | {f(v['sd'])} | {v['min']:+.2f} to {v['max']:+.2f} | "
                     f"{'yes' if v['same_sign_every_seed'] else 'no'} |")
    r = m["reading_rule"]
    L += ["", "## Reading rule (fixed in the amendment)", "",
          f"- Between-seed SD of v3.2 macro-F1: {f(r['v3.2_macro_f1_sd_all_seeds'])}. Seed-42 half-width of v3.2 - v3: "
          f"{r['half_width_seed42_v32_minus_v3_recomputed']:.2f} recomputed ({r['half_width_fixed_in_amendment']:.2f} in the amendment).",
          "- " + ("Not judged (fewer than two seeds)." if r["split_moves_scores_more_than_intervals"] is None else
                  "Split choice moves v3.2's score **more** than the reported interval half-width." if r["split_moves_scores_more_than_intervals"]
                  else "Split choice moves v3.2's score **less** than the reported interval half-width."),
          "", "## Other measurements", "", "| Seed | Fold rule | v3 residual share | v3 accuracy | v3.2 accuracy | IMG092+A6 accuracy |",
          "|---|---|---|---|---|---|"]
    for s in seeds_:
        p = m["per_seed"][s]
        L.append(f"| {s} | {p['fold_rule']} | {100 * p['v3_residual_share']:.2f}% | {p['scores']['v3']['accuracy']:.2f} | "
                 f"{p['scores']['v3.2']['accuracy']:.2f} | {p['scores']['IMG092+A6']['accuracy']:.2f} |")
    L += ["", "## Per-class F1 of v3.2 by seed", "", "| Class | " + " | ".join(f"Seed {s}" for s in seeds_) + " |",
          "|---|" + "---|" * len(seeds_)]
    for c in classes:
        L.append(f"| {c} | " + " | ".join(f"{m['per_seed'][s]['scores']['v3.2']['per_class_f1'][c]:.2f}" for s in seeds_) + " |")
    L += ["", "## Limits", "",
          "- Pool reused: every design choice was made on these 55 days. This measures split variation, not generalisation.",
          "- Fitting seeds (EBM, estimators, PCA, logistic regression) are fixed; their variation is not measured.",
          "- The like-for-like gap (layer on the image head) has no seed-44 value; run 127 fitted it for seed 42 only.",
          "- No multiplicity correction. No reserved crop was read."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "folds":
        stage_folds()
    elif st == "all":
        stage_all()
    elif st == "fit":
        stage_fit(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif st == "post":
        stage_post(int(sys.argv[2]), int(sys.argv[3]))
    elif st == "report":
        stage_report()
    else:
        raise SystemExit("unknown stage " + st)
