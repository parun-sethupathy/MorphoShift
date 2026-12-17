"""Run 129: route to an end-to-end glass box. Protocol: AMENDMENT.md.

  run.py map                residual map of the frozen v3 (M) -> map.json, REPORT_M.md, gallery_residual_<i>.png
  run.py smoke              tiny zero-residual fits of both variants on a row sample (code path check only; nothing saved)
  run.py cost               G2 then G1 on run 121 seed-42 folds: EBM fits (at most 2 processes), offsets, A10 layer
  run.py fit <var> <k> <name>   one EBM fit, var G1 | G2, name in0 | in1 | in2 | outer (started by `cost`)
  run.py report             metrics_c.json and REPORT_C.md (finished variants only)

Run with: prelock/.venv/Scripts/python.exe -I -B run.py <stage>. Runs 121, 122, 127 and 128 are read only and
`morphoshift/` is not edited: zero residual components come from replacing `arms.PCA` in this process only.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from morphoshift import arms, data, families, io, metrics, models, offsets  # noqa: E402

R121 = data.RUNS / "121_sprint_protocol"
R122 = data.RUNS / "122_v3_freeze"
R127 = data.RUNS / "127_final_evidence"
R128 = data.RUNS / "128_multiseed_cv"
WORK = HERE / "work"
LOGFILE = HERE / "run_log.txt"
SEED = 42
EBM = {"outer_bags": 16, "interactions": 10, "n_jobs": 4}
VARIANTS = {"G2": "A1b", "G1": "A0"}  # G2 first (amendment)
FITS = ("in0", "in1", "in2", "outer")
MAX_PROCS = 2
CURV = "Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus"
N_BOOT, BOOT_SEED = 2000, 42

_A8 = _E4 = _D = None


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


def a8():
    global _A8
    if _A8 is None:
        _A8 = models.load_module("run121_a8_r129", R121 / "run_a8.py")
        _A8.log = log
    return _A8


def e4():
    global _E4
    if _E4 is None:
        _E4 = models.load_module("run127_e4_r129", R127 / "run_e4.py")
    return _E4


def inputs():
    global _D
    if _D is None:
        _D = a8().S.inputs()
    return _D


# ------------------------------------------------------------------ M: residual map

def frozen_bundle():
    import joblib
    files = io.read_json(R122 / "frozen.json")["files"]
    key = "MorphoShift_Master/med_acceptance/runs/122_v3_freeze/v3_bundle.joblib"
    assert io.sha256(PROJECT / key) == files[key], "v3 bundle hash differs from frozen.json"
    return joblib.load(R122 / "v3_bundle.joblib")  # our own file, written by run 122, hash checked above


def residual_scores(b, D, x8):
    """Run 122 `head_matrix`, last kd columns: the residual components of every pool crop."""
    z = load_npz(R122 / "work" / "est_full.npz")
    assert z["roi"].astype(str).tolist() == D.roi.tolist()
    A = np.column_stack((z["fit"], D.rec[:, 16:23]))
    j = b["swap_column_index"]
    A[:, j] = np.where(np.isfinite(D.qc), D.qc, b["swap"][b["schema_23"][j]]["fill_median"])
    assert b["library_columns"] == list(D.lnames)
    N = np.column_stack((A[:, b["kept_input_index"]], np.where(np.isfinite(D.lib), D.lib, b["library_fill_median"])))
    kd = b["kd"]
    assert b["names"][-kd:] == [f"residual_{i}" for i in range(kd)]
    return b["pca"].transform(x8 - b["ridge"].predict(N)), kd


def candidates(D):
    """Named per-crop measurements: full v1 library, 16 measured inputs (+7 extra), FeaturesV2."""
    lib_names, L = arms._library(D.roi, D.role)
    z = load_npz(R121 / "work" / "measured_inputs.npz")
    assert z["roi"].astype(str).tolist() == D.roi.tolist()
    f = R128 / "work" / "featuresv2.npz"
    if f.exists():
        fz = load_npz(f)
        assert fz["roi"].astype(str).tolist() == D.roi.tolist()
        F, fnames = fz["X"], [str(v) for v in fz["names"]]
    else:
        import zipfile
        with zipfile.ZipFile(data.DATA_ROOT / "FeaturesV2.zip") as zf, zf.open("FeaturesV2.csv") as fh:
            F, fnames = e4().join_features(pd.read_csv(fh, chunksize=20000), D.roi, D.y)
    sets = {"library_v1": ([f"lib:{n}" for n in lib_names], L),
            "measured": ([f"meas:{n}" for n in z["names"].astype(str)] + [f"meas:{n}" for n in z["extra_names"].astype(str)],
                         np.column_stack((z["x"], z["extra"])).astype(np.float64)),
            "featuresv2": ([f"fv2:{n}" for n in fnames], np.asarray(F, np.float64))}
    return {k: (n, np.where(np.isfinite(X), X, np.nan)) for k, (n, X) in sets.items()}


def cv_r2(X, t, fold):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    pred = np.empty_like(t)
    for k in np.unique(fold):
        a, b = fold != k, fold == k
        med = np.nanmedian(X[a], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xa, Xb = np.where(np.isfinite(X[a]), X[a], med), np.where(np.isfinite(X[b]), X[b], med)
        keep = Xa.std(0) > 0
        sc = StandardScaler().fit(Xa[:, keep])
        m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(sc.transform(Xa[:, keep]), t[a])
        pred[b] = m.predict(sc.transform(Xb[:, keep]))
    return float(1 - ((t - pred) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def verdict(r2):
    return "nameable" if r2 >= 0.80 else "partly nameable" if r2 >= 0.50 else "unnamed"


def gallery(D, R, i, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pool, reserved = data.load_pool()
    store = data.ImageStore(pool, reserved)
    order = np.argsort(R[:, i])
    curv = np.flatnonzero(D.y == CURV)
    rows = {"highest": order[::-1][:10], "lowest": order[:10], f"highest, {CURV.split('_')[1]}": curv[np.argsort(R[curv, i])[::-1][:10]]}
    fig, ax = plt.subplots(3, 10, figsize=(20, 7))
    for r, (label, idx) in enumerate(rows.items()):
        for c, j in enumerate(idx):
            ax[r, c].imshow(store.read_gray(D.roi[j]), cmap="gray")
            ax[r, c].set_title(f"{D.y[j][:14]}\n{R[j, i]:+.2f}", fontsize=7)
            ax[r, c].axis("off")
        ax[r, 0].text(-0.1, 0.5, label, transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=9, rotation=90)
    fig.suptitle(f"Residual component {i} of frozen v3: crops by score", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return {k: D.roi[v].tolist() for k, v in rows.items()}


def stage_map():
    D = inputs()
    x8 = a8().R6.load_views(D).x_head
    b = frozen_bundle()
    R, kd = residual_scores(b, D, x8)
    sets = candidates(D)
    names = [n for s in sets.values() for n in s[0]]
    X = np.column_stack([s[1] for s in sets.values()])
    fj = io.read_json(R121 / "folds.json")["seeds"][str(SEED)]["fold_of"]
    fold = np.array([fj[r] for r in D.roi])
    df = pd.DataFrame(X, columns=names)
    m = b["model"]
    imp = np.asarray(m.term_importances(), float)
    tnames = list(m.term_names_)
    out = {"label": "post hoc, pool reused, measurement only", "n_crops": int(len(D.y)), "kd": kd,
           "candidate_columns": {k: len(v[0]) for k, v in sets.items()},
           "residual_term_importance_share": float(imp[[("residual_" in t) for t in tnames]].sum() / imp.sum()),
           "residual_terms": {t: float(v / imp.sum()) for t, v in zip(tnames, imp) if "residual_" in t}, "components": {}}
    sd_all = R.std(0)
    for i in range(kd):
        t = R[:, i]
        rho = df.corrwith(pd.Series(t), method="spearman").dropna()
        top = rho.reindex(rho.abs().sort_values(ascending=False).index)[:10]
        r2 = {"all": cv_r2(X, t, fold), **{k: cv_r2(v[1], t, fold) for k, v in sets.items()}}
        prof = {c: float(t[D.y == c].mean() / sd_all[i]) for c in D.classes}
        g = gallery(D, R, i, HERE / f"gallery_residual_{i}.png")
        best = float(top.abs().iloc[0])
        out["components"][str(i)] = {"cv_r2": r2, "verdict": verdict(r2["all"]), "top_spearman": top.round(4).to_dict(),
                                     "best_single_abs_rho": best, "maps_to_one_measurement": bool(best >= 0.80),
                                     "class_profile_sd_units": prof, "gallery_rois": g}
        log(f"M component {i}: CV R2 all {r2['all']:.3f} ({verdict(r2['all'])}); best |rho| {best:.3f} {top.index[0]}")
    io.write_json(HERE / "map.json", out)
    (HERE / "REPORT_M.md").write_text(map_text(out, D.classes), encoding="utf-8")
    log("map written")


def map_text(m, classes):
    L = ["# Run 129 M: residual map of the frozen v3 (post hoc, measurement only)", "",
         f"The four residual components of the run 122 frozen v3 carry **{100 * m['residual_term_importance_share']:.1f}%** of the "
         "EBM's term importance (`term_importances()`, mean absolute contribution).", "",
         "Explainability is the day-grouped 5-fold cross-validated R² (run 121 seed-42 folds) of a ridge regression from named "
         f"per-crop measurements to the component. Candidates: {', '.join(f'{k} {v}' for k, v in m['candidate_columns'].items())} columns.",
         "", "| Component | R² all | R² library v1 | R² measured | R² FeaturesV2 | Verdict | Best single |ρ| | Best column |",
         "|---|---|---|---|---|---|---|---|"]
    for i, c in m["components"].items():
        r = c["cv_r2"]
        L.append(f"| residual_{i} | {r['all']:.3f} | {r['library_v1']:.3f} | {r['measured']:.3f} | {r['featuresv2']:.3f} | "
                 f"{c['verdict']} | {c['best_single_abs_rho']:.3f} | {next(iter(c['top_spearman']))} |")
    L += ["", "Reading rules (amendment): nameable R² ≥ 0.80; partly 0.50 to 0.80; unnamed below 0.50; maps to one measurement if "
          "the best single |ρ| ≥ 0.80.", "", "## Top Spearman correlations", ""]
    for i, c in m["components"].items():
        L += [f"**residual_{i}:** " + "; ".join(f"{k} {v:+.3f}" for k, v in c["top_spearman"].items()), ""]
    L += ["## Class profile (mean score per class, in pooled SD units)", "",
          "| Class | " + " | ".join(f"residual_{i}" for i in m["components"]) + " |", "|---|" + "---|" * len(m["components"])]
    for cl in classes:
        L.append(f"| {cl} | " + " | ".join(f"{c['class_profile_sd_units'][cl]:+.2f}" for c in m["components"].values()) + " |")
    L += ["", "## Residual terms in the frozen EBM (share of total importance)", "", "| Term | Share |", "|---|---|"]
    L += [f"| {t} | {100 * v:.2f}% |" for t, v in sorted(m["residual_terms"].items(), key=lambda kv: -kv[1])]
    L += ["", "Galleries: `gallery_residual_<i>.png` (10 highest, 10 lowest, 10 highest *C. curvisetus*).", "",
          "## Limits", "", "- In-sample for the residual's Ridge and PCA (description, not prediction).",
          "- Correlation with a measurement does not show the network uses that property; it shows the property could stand in for it.",
          "- No reserved crop was read."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ C: cost of removing Swin-T

class ZeroPCA:
    """Stand-in for `sklearn.decomposition.PCA` with no components (this process only)."""

    def __init__(self, n_components, random_state=None):
        assert n_components == 0

    def fit(self, X):
        return self

    def transform(self, X):
        return np.zeros((len(X), 0))


def zero_residual():
    arms.PCA = ZeroPCA


def fold_rows(k):
    D = inputs()
    fold = a8().S.fold_sets(SEED)  # checks run 121 folds.json against its recorded hash
    a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    arms.assert_fold_isolation(a, b, D.days, D.roi)
    return a, b


def estimates(var, k, a, b):
    if VARIANTS[var] == "A1b":
        return None
    p = R121 / "work" / "cache" / f"est_{SEED}_{k}.npz"
    assert p.exists(), "run 121 estimates are read, never refitted"
    z = load_npz(p)
    assert np.array_equal(z["a"], a) and np.array_equal(z["b"], b)
    return {"fit": z["fit"], "assess": z["assess"]}


def fit_one(var, D, ra, rb, E, r, params=None):
    zero_residual()
    arm = VARIANTS[var]
    if E is None:
        E = {"fit": None, "assess": None}
    res = arms.run_arm_fold(arm, D, ra, rb, E, r, log, ebm_params=dict(params or EBM), kd=0)
    assert not any(n.startswith("residual_") for n in arms.layout(r, D, arm != "A1b", 0)["names"])
    return res


def fit_path(var, k, name):
    return WORK / f"fit_{var}_{k}_{name}.npz"


def r105():
    r = models.load_run105(WORK, WORK)
    models.copy_g8_inputs(WORK)
    return r


def stage_fit(var, k, name):
    path = fit_path(var, k, name)
    if path.exists():
        return
    D, r = inputs(), r105()
    a, b = fold_rows(k)
    E = estimates(var, k, a, b)
    t0 = time.time()
    if name == "outer":
        res = fit_one(var, D, a, b, E, r)
        c = res["clean"]
        assert np.array_equal(c["rows"], b)
        meta = {k_: res[k_] for k_ in ("n_terms", "n_pairs", "pairs", "violations")} | {"seconds": time.time() - t0}
        save_npz(path, rows=b, proba=c["proba"], share=np.asarray(c["share"]), meta=json.dumps(meta))
    else:
        ia, ib = families.inner_splits(D, a)[int(name[2:])]
        ra, rb = a[ia], a[ib]
        arms.assert_fold_isolation(ra, rb, D.days)
        Ei = None if E is None else {"fit": E["fit"][ia], "assess": E["fit"][ib]}
        res = fit_one(var, D, ra, rb, Ei, r)
        assert np.array_equal(res["clean"]["rows"], rb)
        save_npz(path, rows=rb, proba=res["clean"]["proba"])
    log(f"EBM fit {var} fold {k} {name}: {time.time() - t0:.0f}s")


def stage_smoke():
    """Code path only: one tiny fit per variant on a row sample of fold 0. Nothing is saved; no score is printed."""
    D, r = inputs(), r105()
    a, b = fold_rows(0)
    rng = np.random.default_rng(0)
    for var in VARIANTS:
        E = estimates(var, 0, a, b)
        ia, ib = np.sort(rng.choice(len(a), 3000, replace=False)), np.sort(rng.choice(len(b), 500, replace=False))
        Es = None if E is None else {"fit": E["fit"][ia], "assess": E["assess"][ib]}
        res = fit_one(var, D, a[ia], b[ib], Es, r, {"outer_bags": 1, "interactions": 0, "n_jobs": 2})
        p = res["clean"]["proba"]
        print(var, "ok:", p.shape, bool(np.isfinite(p).all()), "terms", res["n_terms"], "max share", float(np.max(res["clean"]["share"])))


def post_path(var, k):
    return WORK / f"post_{var}_{k}.npz"


def stage_post(var, k):
    path = post_path(var, k)
    if path.exists():
        return
    D = inputs()
    classes = np.array(D.classes)
    a, b = fold_rows(k)
    P = np.full((len(a), len(D.classes)), np.nan)
    for i, (_, ib) in enumerate(families.inner_splits(D, a)):
        z = load_npz(fit_path(var, k, f"in{i}"))
        assert np.array_equal(z["rows"], a[ib])
        P[ib] = z["proba"]
    assert np.isfinite(P).all()
    lp_in = offsets.logp_from_proba(P)
    off, before, after = offsets.coordinate_ascent(lp_in, D.y[a], D.classes)
    z = load_npz(fit_path(var, k, "outer"))
    pred = classes[offsets.apply(offsets.logp_from_proba(z["proba"]), off)].astype(str)
    lay_out, lay_meta = e4().layer(lp_in, D, a, b, z["proba"])
    meta = {"var": var, "fold": k, "inner_before": before, "inner_after": after, "offsets": dict(zip(D.classes, off.tolist())),
            "fit": z["meta"], "layer": lay_meta}
    save_npz(path, rows=b, pred=pred, pred_layer=lay_out["pred"], meta=json.dumps(meta))
    log(f"post {var} fold {k}: macro-F1 {metrics.macro_f1(D.y[b], pred, D.classes):.2f}, with layer "
        f"{metrics.macro_f1(D.y[b], lay_out['pred'], D.classes):.2f}")


def stage_cost():
    r105()
    jobs = [(v, k, n) for v in VARIANTS for k in range(5) for n in FITS if not fit_path(v, k, n).exists()]
    running = {}

    def post_ready():
        for v in VARIANTS:
            for k in range(5):
                if not post_path(v, k).exists() and all(fit_path(v, k, n).exists() for n in FITS):
                    stage_post(v, k)

    post_ready()
    while jobs or running:
        while jobs and len(running) < MAX_PROCS:
            v, k, n = jobs.pop(0)
            out = open(WORK / f"fit_{v}_{k}_{n}_stdout.log", "w", encoding="utf-8")
            running[(v, k, n)] = (subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "fit", v, str(k), n],
                                                   stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL), out)
            log("EBM fit started", v, k, n)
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
    log("EXIT=0 run 129 cost complete")


# ------------------------------------------------------------------ report

def references(D):
    roi = D.roi.astype(str).tolist()

    def csv(name, col):
        df = pd.read_csv(R121 / "work" / name, dtype=str, keep_default_na=False)
        assert df.ROI.tolist() == roi
        return df[col].to_numpy(str)
    z = load_npz(R127 / "work" / f"e2_R1_{SEED}.npz")
    pos = {r: i for i, r in enumerate(z["roi"].astype(str))}
    return {"v3": csv(f"oof_a8_{SEED}.csv", "A8"), "v3.2": csv(f"oof_a10_{SEED}.csv", "A10"),
            "IMG092+A6": csv(f"oof_a6_{SEED}.csv", "IMG092_A6"), "R1": z["pred"].astype(str)[[pos[r] for r in roi]]}


def stage_report():
    D = inputs()
    classes = D.classes
    n = len(D.y)
    preds, done, missing, metas = {}, [], [], {}
    for v in VARIANTS:
        if not all(post_path(v, k).exists() for k in range(5)):
            missing.append(v)
            continue
        done.append(v)
        p, pl = np.full(n, "", dtype=object), np.full(n, "", dtype=object)
        metas[v] = []
        for k in range(5):
            z = load_npz(post_path(v, k))
            p[z["rows"]], pl[z["rows"]] = z["pred"], z["pred_layer"]
            metas[v].append({x: z["meta"][x] for x in ("inner_before", "inner_after")} |
                            {x: z["meta"]["fit"][x] for x in ("n_terms", "n_pairs", "violations")} |
                            {"T": z["meta"]["layer"]["T"], "alpha": z["meta"]["layer"]["alpha"]})
        assert (p != "").all() and (pl != "").all()
        preds[v], preds[v + "+layer"] = p.astype(str), pl.astype(str)
    ref = references(D)
    allp = {**ref, **preds}
    scores = {k: {"macro_f1": metrics.macro_f1(D.y, p, classes), "accuracy": metrics.accuracy(D.y, p),
                  "per_class_f1": dict(zip(classes, metrics.per_class_f1(D.y, p, classes).tolist()))} for k, p in allp.items()}
    comps = []
    for v in done:
        for new, base in ((v, "v3"), (v + "+layer", "v3.2"), (v + "+layer", "IMG092+A6"), (v, "R1"), (v + "+layer", "R1")):
            comps.append({"comparison": f"{new} - {base}", **metrics.paired_bootstrap(D.y, allp[base], allp[new], D.days, classes, N_BOOT, BOOT_SEED)})
    out = {"label": "post hoc, pool reused, measurement only; nothing adopted", "seed": SEED, "done": done, "missing": missing,
           "scores": scores, "comparisons": comps, "fold_meta": metas}
    io.write_json(HERE / "metrics_c.json", out)
    (HERE / "REPORT_C.md").write_text(cost_text(out, classes), encoding="utf-8")
    log("cost report written; done", done, "missing", missing)


def cost_text(m, classes):
    names = list(m["scores"])
    L = ["# Run 129 C: cost of removing Swin-T from the prediction path (post hoc, pool reused)", "",
         "**Measurement only; nothing adopted.** G1 = v3 without residual components (Swin-T only in the concept estimators). "
         "G2 = measured concept inputs and no residual: no Swin-T output enters any step. Both use the A4 EBM, A5 offsets from inner "
         f"folds, and optionally the A10 layer. Run 121 seed-{m['seed']} folds, pooled out of fold (36,983 crops)." +
         (f" Not finished: {', '.join(m['missing'])}." if m["missing"] else ""), "",
         "| Model | Macro-F1 | Accuracy |", "|---|---|---|"]
    L += [f"| {k} | {m['scores'][k]['macro_f1']:.2f} | {m['scores'][k]['accuracy']:.2f} |" for k in names]
    L += ["", "## Comparisons (macro-F1 points; paired day-block bootstrap, 2,000 draws, seed 42)", "",
          "| Comparison | Difference | 95% interval | Fixes | Breaks |", "|---|---|---|---|---|"]
    L += [f"| {c['comparison']} | {c['diff_pp']:+.2f} | {c['lo']:.2f} to {c['hi']:.2f} | {c['fixes']:,} | {c['breaks']:,} |"
          for c in m["comparisons"]]
    L += ["", "## Per-class F1", "", "| Class | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for c in classes:
        L.append(f"| {c} | " + " | ".join(f"{m['scores'][k]['per_class_f1'][c]:.2f}" for k in names) + " |")
    for v, rows in m["fold_meta"].items():
        L += ["", f"## {v} per fold", "", "| Fold | Inner before | Inner after offsets | Terms | Pairs | Non-monotone | T | alpha |",
              "|---|---|---|---|---|---|---|---|"]
        L += [f"| {k} | {r['inner_before']:.2f} | {r['inner_after']:.2f} | {r['n_terms']} | {r['n_pairs']} | {r['violations']} | "
              f"{r['T']:.3f} | {r['alpha']} |" for k, r in enumerate(rows)]
    L += ["", "## Limits", "", "- Pool reused; one split seed; post hoc. Not a held-out score.",
          "- G2's measured inputs come from fixed pixel code; the 7 direct inputs and library columns are per-crop measurements too.",
          "- noise03 not scored; adoption rules not applied. No reserved crop was read."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "map":
        stage_map()
    elif st == "smoke":
        stage_smoke()
    elif st == "cost":
        stage_cost()
    elif st == "fit":
        stage_fit(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif st == "report":
        stage_report()
    else:
        raise SystemExit("unknown stage " + st)
