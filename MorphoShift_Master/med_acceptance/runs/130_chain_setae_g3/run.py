"""Run 130: chain and setae measurements, G3 (end to end) and A11 (v3 + new columns). Protocol: AMENDMENT.md.

  run.py panel                 30-crop overlay panel for the visual gate -> panel.png, panel_values.csv
  run.py measure [workers]     12 values, clean (all pool crops) and noise03 (training crops) -> work/cs_clean.npz, cs_noise03.npz
  run.py fits                  driver: G3 seed 42, A11 seed 42, futility check, A11 seed 44 if allowed, report
  run.py fit <var> <seed> <k> <name>   one EBM fit (var G3 | A11; name in0 | in1 | in2 | outer)
  run.py report                metrics.json and REPORT.md (finished parts only)

Needs gate.json (written after the visual check of panel.png) before any fit. Runs 121, 122, 127 and 129 are read only;
`morphoshift/` is not edited (G3's zero residual replaces `arms.PCA` in its fitting process only).
"""

import copy
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
from morphoshift import arms, data, families, io, metrics, models, offsets  # noqa: E402
import chain_setae as CS  # noqa: E402

R121 = data.RUNS / "121_sprint_protocol"
R129 = data.RUNS / "129_glass_box_route"
WORK = HERE / "work"
PARTS = WORK / "parts"
LOGFILE = HERE / "run_log.txt"
EBM = {"outer_bags": 16, "interactions": 10, "n_jobs": 4}
FITS = ("in0", "in1", "in2", "outer")
MAX_PROCS = 2
CHUNK = 500
N_BOOT, BOOT_SEED = 2000, 42
PANEL_CLASSES = ("Chaetoceros_spp", "Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus", "Asterionellopsis_cf._glacialis")
LABEL = "selected after seeing results"

_A8 = _E4 = _D = _R129 = None
_store = None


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
        _A8 = models.load_module("run121_a8_r130", R121 / "run_a8.py")
        _A8.log = log
    return _A8


def e4():
    global _E4
    if _E4 is None:
        _E4 = models.load_module("run127_e4_r130", data.RUNS / "127_final_evidence" / "run_e4.py")
    return _E4


def r129():
    global _R129
    if _R129 is None:
        _R129 = models.load_module("run129_r130", R129 / "run.py")
    return _R129


def inputs():
    global _D
    if _D is None:
        _D = a8().S.inputs()
    return _D


# ------------------------------------------------------------------ measurement

def init_worker():
    global _store
    pool, reserved = data.load_pool()
    _store = data.ImageStore(pool, reserved)


def work_batch(args):
    rois, noisy = args
    from morphoshift.measure import noise03
    out, errs, secs = [], [], []
    for r in rois:
        t0 = time.time()
        try:
            g = _store.read_gray(r)
            out.append(CS.measure(noise03(g, r) if noisy else g))
            errs.append("")
        except (ValueError, ArithmeticError, IndexError, KeyError, TypeError, MemoryError) as e:
            out.append(np.full(len(CS.NAMES), np.nan))
            errs.append(f"{type(e).__name__}: {e}")
        secs.append(time.time() - t0)
    return np.array(out), errs, secs


def stage_measure(workers=4):
    D = inputs()
    PARTS.mkdir(parents=True, exist_ok=True)
    for view, rois in (("clean", D.roi), ("noise03", D.roi[D.has_noise])):
        final = WORK / f"cs_{view}.npz"
        if final.exists():
            continue
        chunks = [(i, rois[s:s + CHUNK]) for i, s in enumerate(range(0, len(rois), CHUNK))]
        todo = [(i, r) for i, r in chunks if not (PARTS / f"{view}_{i:04d}.npz").exists()]
        t0 = time.time()
        with Pool(workers, initializer=init_worker) as p:
            for (i, r), (X, errs, secs) in zip(todo, p.imap(work_batch, [(r, view == "noise03") for _, r in todo])):
                save_npz(PARTS / f"{view}_{i:04d}.npz", roi=r, X=X, err=np.array(errs), secs=np.array(secs))
                if i % 10 == 0:
                    log(f"measure {view}: chunk {i + 1} of {len(chunks)} ({time.time() - t0:.0f}s)")
        parts = [load_npz(PARTS / f"{view}_{i:04d}.npz") for i, _ in chunks]
        roi = np.concatenate([z["roi"] for z in parts]).astype(str)
        assert roi.tolist() == rois.tolist()
        X = np.concatenate([z["X"] for z in parts])
        err = np.concatenate([z["err"] for z in parts]).astype(str)
        secs = np.concatenate([z["secs"] for z in parts])
        save_npz(final, roi=roi, X=X, names=np.array(CS.NAMES), err=err)
        log(f"measure {view} done: {len(roi)} crops, {int((err != '').sum())} errors, all-NaN rows {int(np.isnan(X).all(1).sum())}, "
            f"median {np.median(secs):.3f}s per crop")


def stage_panel():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pool, reserved = data.load_pool()
    store = data.ImageStore(pool, reserved)
    rows = []
    fig, ax = plt.subplots(3, 10, figsize=(24, 8))
    for r, cl in enumerate(PANEL_CLASSES):
        rois = sorted(pool.ROI[pool["class"] == cl])[:10]
        for c, roi in enumerate(rois):
            g = store.read_gray(roi)
            v, geom = CS.measure(g, want_geom=True)
            rows.append({"class": cl, "ROI": roi, **dict(zip(CS.NAMES, v))})
            a = ax[r, c]
            a.imshow(g, cmap="gray")
            if geom is not None:
                a.contour(geom["solid"], levels=[0.5], colors="yellow", linewidths=0.5)
                if len(geom["path"]):
                    a.plot(geom["path"][:, 1], geom["path"][:, 0], "r-", lw=1)
                sy, sx = np.nonzero(geom["setae"])
                a.plot(sx, sy, "c.", ms=1)
            a.set_title(f"{cl[:14]}\nsetae {v[8]:.0f} cells {v[3]:.1f} cons {v[5]:.2f}", fontsize=7)
            a.axis("off")
    fig.suptitle("Run 130 gate: body outline (yellow), medial path (red), kept setae (cyan)", fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "panel.png", dpi=100)
    pd.DataFrame(rows).to_csv(HERE / "panel_values.csv", index=False)
    log("panel written")


# ------------------------------------------------------------------ inputs with the new columns

def kept_names():
    g = io.read_json(HERE / "gate.json")
    return [n for f in g["families_kept"] for n in CS.FAMILIES[f]]


def extend(D):
    """Shallow copy of D with the kept new columns appended to the library block (clean and noise03)."""
    names = kept_names()
    idx = [CS.NAMES.index(n) for n in names]
    zc, zn = load_npz(WORK / "cs_clean.npz"), load_npz(WORK / "cs_noise03.npz")
    assert zc["roi"].tolist() == D.roi.tolist() and zn["roi"].tolist() == D.roi[D.has_noise].tolist()
    Xn = np.full((len(D.roi), len(CS.NAMES)), np.nan)
    Xn[D.has_noise] = zn["X"]
    E = copy.copy(D)
    E.lib = np.column_stack((D.lib, zc["X"][:, idx]))
    E.lib_n = np.column_stack((D.lib_n, Xn[:, idx]))
    E.lnames = list(D.lnames) + names
    return E


def fold_rows(seed, k):
    D = inputs()
    fold = a8().S.fold_sets(seed)
    a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    arms.assert_fold_isolation(a, b, D.days, D.roi)
    return a, b


def estimates(var, seed, k, a, b):
    if var == "G3":
        return {"fit": None, "assess": None}
    p = R121 / "work" / "cache" / f"est_{seed}_{k}.npz"
    assert p.exists(), "run 121 estimates are read, never refitted"
    z = load_npz(p)
    assert np.array_equal(z["a"], a) and np.array_equal(z["b"], b)
    return {"fit": z["fit"], "assess": z["assess"]}


def fit_path(var, seed, k, name):
    return WORK / f"fit_{var}_{seed}_{k}_{name}.npz"


def stage_fit(var, seed, k, name):
    path = fit_path(var, seed, k, name)
    if path.exists():
        return
    D = inputs()
    r = models.load_run105(WORK, WORK)
    models.copy_g8_inputs(WORK)
    if var == "G3":
        arms.PCA = r129().ZeroPCA  # this process only
        Dx, arm, kd = extend(D), "A1b", 0
    else:
        Dx, arm, kd = extend(a8().R6.load_views(D)), "A0", a8().KD
    assert len(set(Dx.lnames)) == len(Dx.lnames)
    a, b = fold_rows(seed, k)
    E = estimates(var, seed, k, a, b)
    t0 = time.time()
    if name == "outer":
        res = arms.run_arm_fold(arm, Dx, a, b, E, r, log, ebm_params=dict(EBM), kd=kd, noise_proba=(var == "A11"))
        c, nz = res["clean"], res["noise03"]
        assert np.array_equal(c["rows"], b)
        meta = {x: res[x] for x in ("n_terms", "n_pairs", "pairs", "violations")} | {"seconds": time.time() - t0, "lnames": Dx.lnames}
        has_n = nz["proba"] is not None  # G3 does not score noise03 (no rule 5)
        save_npz(path, rows=b, proba=c["proba"], share=np.asarray(c["share"]),
                 rows_n=nz["rows"] if has_n else np.zeros(0, int),
                 proba_n=nz["proba"] if has_n else np.zeros((0, 15), np.float32),
                 share_n=np.asarray(nz["share"]) if has_n else np.zeros(0), meta=json.dumps(meta))
    else:
        ia, ib = families.inner_splits(Dx, a)[int(name[2:])]
        ra, rb = a[ia], a[ib]
        arms.assert_fold_isolation(ra, rb, Dx.days)
        Ei = E if var == "G3" else {"fit": E["fit"][ia], "assess": E["fit"][ib]}
        res = arms.run_arm_fold(arm, Dx, ra, rb, Ei, r, log, ebm_params=dict(EBM), kd=kd)
        assert np.array_equal(res["clean"]["rows"], rb)
        save_npz(path, rows=rb, proba=res["clean"]["proba"])
    log(f"EBM fit {var} seed {seed} fold {k} {name}: {time.time() - t0:.0f}s")


def post_path(var, seed, k):
    return WORK / f"post_{var}_{seed}_{k}.npz"


def stage_post(var, seed, k):
    path = post_path(var, seed, k)
    if path.exists():
        return
    D = inputs()
    classes = np.array(D.classes)
    a, b = fold_rows(seed, k)
    P = np.full((len(a), len(D.classes)), np.nan)
    for i, (_, ib) in enumerate(families.inner_splits(D, a)):
        z = load_npz(fit_path(var, seed, k, f"in{i}"))
        assert np.array_equal(z["rows"], a[ib])
        P[ib] = z["proba"]
    assert np.isfinite(P).all()
    lp_in = offsets.logp_from_proba(P)
    off, before, after = offsets.coordinate_ascent(lp_in, D.y[a], D.classes)
    z = load_npz(fit_path(var, seed, k, "outer"))

    def adj(proba):
        if not len(proba):
            return np.array([], dtype=str), proba
        lp = offsets.logp_from_proba(proba) + off
        pr = np.exp(lp - lp.max(1, keepdims=True))
        return classes[offsets.apply(offsets.logp_from_proba(proba), off)].astype(str), (pr / pr.sum(1, keepdims=True)).astype(np.float32)
    pred, proba = adj(z["proba"])
    pred_n, _ = adj(z["proba_n"])
    lay_out, lay_meta = e4().layer(lp_in, D, a, b, z["proba"])
    meta = {"var": var, "seed": seed, "fold": k, "inner_before": before, "inner_after": after,
            "offsets": dict(zip(D.classes, off.tolist())), "fit": z["meta"], "layer": lay_meta}
    save_npz(path, rows=b, pred=pred, proba=proba, share=z["share"], rows_n=z["rows_n"], pred_n=pred_n,
             share_n=z["share_n"], pred_layer=lay_out["pred"], meta=json.dumps(meta))
    log(f"post {var} seed {seed} fold {k}: macro-F1 {metrics.macro_f1(D.y[b], pred, D.classes):.2f}, with layer "
        f"{metrics.macro_f1(D.y[b], lay_out['pred'], D.classes):.2f}")


def pooled(var, seed, key="pred"):
    files = []
    for k in range(5):
        z = load_npz(post_path(var, seed, k))
        files.append({"rows": z["rows"], "pred": z[key], "proba": z["proba"], "share": z["share"], "rows_n": z["rows_n"],
                      "pred_n": z["pred_n"], "share_n": z["share_n"]})
    return arms.collect(files, len(inputs().y))


def done(var, seed):
    return all(post_path(var, seed, k).exists() for k in range(5))


def run_jobs(jobs):
    running = {}

    def post_ready():
        for (v, s) in {(j[0], j[1]) for j in jobs_all}:
            for k in range(5):
                if not post_path(v, s, k).exists() and all(fit_path(v, s, k, n).exists() for n in FITS):
                    stage_post(v, s, k)
    jobs_all = list(jobs)
    jobs = [j for j in jobs if not fit_path(*j).exists()]
    post_ready()
    while jobs or running:
        while jobs and len(running) < MAX_PROCS:
            j = jobs.pop(0)
            out = open(WORK / f"fit_{'_'.join(map(str, j))}_stdout.log", "w", encoding="utf-8")
            running[j] = (subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "fit", *map(str, j)],
                                           stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL), out)
            log("EBM fit started", *j)
        time.sleep(15)
        for j, (p, out) in list(running.items()):
            if p.poll() is None:
                continue
            out.close()
            del running[j]
            if p.returncode != 0 or not fit_path(*j).exists():
                for q, _ in running.values():
                    q.kill()
                raise SystemExit(f"EBM fit {j} failed (exit {p.returncode}); see work/fit_{'_'.join(map(str, j))}_stdout.log")
            post_ready()
    post_ready()


def check42():
    A8, D = a8(), inputs()
    S, R5 = A8.S, A8.R5
    ref, new = R5.pooled_a5("A0", 42, len(D.y)), pooled("A11", 42)
    s_ref, s_new = S.arm_scores(D, ref, "A0"), S.arm_scores(D, new, "A0")
    c = S.paired(D, ref, new)
    r, drop_rise, share = R5.rules_for("A0", s_ref, s_new, c)
    failed = [x for x in R5.FUTILITY_KEYS + ("6_residual_share_le_10pct",) if not r[x]]
    out = {"rules_seed42": r, "failed": failed, "run_seed44": not failed, "seed42_gain_pp": c["diff_pp"], "ci": [c["lo"], c["hi"]],
           "fixes": c["fixes"], "breaks": c["breaks"], "noise03_drop_rise_pp": drop_rise, "residual_share": share}
    io.write_json(WORK / "futility_a11_42.json", out)
    log("A11 futility check seed 42", out)
    return out


def stage_fits():
    assert (HERE / "gate.json").exists(), "visual gate first"
    assert (WORK / "cs_clean.npz").exists() and (WORK / "cs_noise03.npz").exists(), "measurements first"
    run_jobs([("G3", 42, k, n) for k in range(5) for n in FITS] + [("A11", 42, k, n) for k in range(5) for n in FITS])
    fut = io.read_json(WORK / "futility_a11_42.json") if (WORK / "futility_a11_42.json").exists() else check42()
    if fut["run_seed44"]:
        run_jobs([("A11", 44, k, n) for k in range(5) for n in FITS])
    stage_report()
    log("EXIT=0 run 130 complete")


# ------------------------------------------------------------------ report

def stage_report():
    A8, D = a8(), inputs()
    S, R5 = A8.S, A8.R5
    classes, n = D.classes, len(D.y)
    roi = D.roi.astype(str).tolist()

    def csv(name, col):
        df = pd.read_csv(R121 / "work" / name, dtype=str, keep_default_na=False)
        assert df.ROI.tolist() == roi
        return df[col].to_numpy(str)
    ref = {"v3": csv("oof_a8_42.csv", "A8"), "v3.2": csv("oof_a10_42.csv", "A10")}
    out = {"label": LABEL + "; pool reused", "gate": io.read_json(HERE / "gate.json"), "kept_columns": kept_names()}
    preds = dict(ref)
    g2 = [R129 / "work" / f"post_G2_{k}.npz" for k in range(5)]
    if all(p.exists() for p in g2):
        p, pl = np.full(n, "", dtype=object), np.full(n, "", dtype=object)
        for f in g2:
            z = load_npz(f)
            p[z["rows"]], pl[z["rows"]] = z["pred"], z["pred_layer"]
        preds["G2"], preds["G2+layer"] = p.astype(str), pl.astype(str)
    if done("G3", 42):
        preds["G3"] = pooled("G3", 42)["pred"].astype(str)
        preds["G3+layer"] = pooled("G3", 42, "pred_layer")["pred"].astype(str)
    if done("A11", 42):
        preds["A11"] = pooled("A11", 42)["pred"].astype(str)
    out["scores"] = {k: {"macro_f1": metrics.macro_f1(D.y, v, classes), "accuracy": metrics.accuracy(D.y, v),
                         "per_class_f1": dict(zip(classes, metrics.per_class_f1(D.y, v, classes).tolist()))} for k, v in preds.items()}
    comps = [(a, b_) for a, b_ in (("G3", "G2"), ("G3+layer", "G2+layer"), ("G3+layer", "v3.2"), ("G3", "v3"), ("A11", "v3"))
             if a in preds and b_ in preds]
    out["comparisons"] = {f"{a} - {b_}": metrics.paired_bootstrap(D.y, preds[b_], preds[a], D.days, classes, N_BOOT, BOOT_SEED)
                          for a, b_ in comps}
    sc = out["scores"]
    if all(k in sc for k in ("G3", "G2", "v3")) and sc["v3"]["macro_f1"] > sc["G2"]["macro_f1"]:
        out["residual_recovered_share"] = (sc["G3"]["macro_f1"] - sc["G2"]["macro_f1"]) / (sc["v3"]["macro_f1"] - sc["G2"]["macro_f1"])
    c = out["comparisons"].get("G3+layer - v3.2")
    out["end_to_end_rule"] = None if c is None else {"lower_bound": c["lo"], "passes": bool(c["lo"] > -1.0)}
    if done("A11", 42):
        ref42, new42 = R5.pooled_a5("A0", 42, n), pooled("A11", 42)
        s_ref42, s_new42 = S.arm_scores(D, ref42, "A0"), S.arm_scores(D, new42, "A0")
        c42 = S.paired(D, ref42, new42)
        c44 = s44 = None
        if done("A11", 44):
            ref44, new44 = R5.pooled_a5("A0", 44, n), pooled("A11", 44)
            c44 = S.paired(D, ref44, new44)
            s44 = {"A8": S.arm_scores(D, ref44, "A0"), "A11": S.arm_scores(D, new44, "A0")}
        d = R5.head_decision("A0", None, None, s_ref42, s_new42, c42, c44)
        d["decision_reason"] = d["decision_reason"].replace("Addendum F", "Addendum J")
        out["A11"] = {"decision": d, "seed42": {"A8": s_ref42, "A11": s_new42}, "seed44": s44}
    # measurements: by class, and against run 129's residual components
    zc = load_npz(WORK / "cs_clean.npz")
    X = zc["X"]
    out["measurement_by_class"] = {nm: {cl: [float(np.nanpercentile(X[D.y == cl, j], q)) for q in (25, 50, 75)] for cl in classes}
                                   for j, nm in enumerate(CS.NAMES)}
    R, _ = r129().residual_scores(r129().frozen_bundle(), D, a8().R6.load_views(D).x_head)
    rho = {}
    for i in range(R.shape[1]):
        s = pd.DataFrame(X, columns=CS.NAMES).corrwith(pd.Series(R[:, i]), method="spearman")
        rho[f"residual_{i}"] = s.round(4).to_dict()
    out["spearman_with_residual"] = rho
    io.write_json(HERE / "metrics.json", out)
    (HERE / "REPORT.md").write_text(report_text(out, classes), encoding="utf-8")
    log("report written")


def report_text(m, classes):
    L = ["# Run 130: chain and setae measurements (selected after seeing results; pool reused)", "",
         f"Gate: families kept {', '.join(m['gate']['families_kept'])}. {m['gate'].get('note', '')}", "",
         "## Scores (run 121 seed-42 folds, pooled out of fold)", "", "| Model | Macro-F1 | Accuracy |", "|---|---|---|"]
    L += [f"| {k} | {v['macro_f1']:.2f} | {v['accuracy']:.2f} |" for k, v in m["scores"].items()]
    L += ["", "## Comparisons (paired day-block bootstrap, 2,000 draws, seed 42)", "",
          "| Comparison | Difference | 95% interval | Fixes | Breaks |", "|---|---|---|---|---|"]
    L += [f"| {k} | {c['diff_pp']:+.2f} | {c['lo']:.2f} to {c['hi']:.2f} | {c['fixes']:,} | {c['breaks']:,} |" for k, c in m["comparisons"].items()]
    if "residual_recovered_share" in m:
        L += ["", f"Share of the residual's contribution recovered, (G3 - G2) / (v3 - G2): {100 * m['residual_recovered_share']:.1f}%."]
    if m.get("end_to_end_rule"):
        e = m["end_to_end_rule"]
        L += ["", f"End-to-end rule (lower bound of G3+layer - v3.2 above -1.0): lower bound {e['lower_bound']:.2f}, "
                  f"**{'passes' if e['passes'] else 'fails'}**."]
    if "A11" in m:
        d = m["A11"]["decision"]
        L += ["", f"## A11 against v3 (run 121 §5): **{d['decision']}** ({d['decision_reason']})", "", "| Rule | Outcome |", "|---|---|"]
        L += [f"| {k} | {'not run' if v is None else 'pass' if v else '**fail**'} |" for k, v in sorted(d["rules"].items())]
        L += ["", f"Seed-42 gain {d['seed42_gain_pp']:+.2f} ({d['seed42_ci'][0]:.2f} to {d['seed42_ci'][1]:.2f}); noise03 drop rise "
                  f"{d['noise03_drop_rise_pp']:+.2f}; residual share {100 * d['residual_share_seed42']:.2f}%."]
    names = list(m["scores"])
    L += ["", "## Per-class F1", "", "| Class | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for c in classes:
        L.append(f"| {c} | " + " | ".join(f"{m['scores'][k]['per_class_f1'][c]:.2f}" for k in names) + " |")
    L += ["", "## Spearman ρ of each measurement with run 129's residual components", "",
          "| Measurement | " + " | ".join(m["spearman_with_residual"]) + " |", "|---|" + "---|" * len(m["spearman_with_residual"])]
    for nm in m["measurement_by_class"]:
        L.append(f"| {nm} | " + " | ".join(f"{v[nm]:+.3f}" for v in m["spearman_with_residual"].values()) + " |")
    L += ["", "## Limits", "", f"- Every model here is {LABEL}; pool reused; G3 on one split seed.",
          "- New columns enter as main effects only (group outside run 105's allowed pairs).", "- No reserved crop was read."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "panel":
        stage_panel()
    elif st == "measure":
        stage_measure(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif st == "fits":
        stage_fits()
    elif st == "fit":
        stage_fit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif st == "report":
        stage_report()
    else:
        raise SystemExit("unknown stage " + st)
