"""Phase D one-shot scoring of the DAPlankton LAB FlowCam reserve, Design 2 (PROTOCOL_DAPLANKTON_FINAL.md, run 117).

Heads and residual refitted on the DAPlankton CytoSense fitting crops (manifest role source_train) in the 15 LAB labels;
frozen Swin-T front end, frozen run 044 estimators and frozen library code; FlowCam crops (role reserved_test) scored once.

  score_dap.py --smoke-source   20 CytoSense fitting crops (5 from each of 4 labels): front end, all four fits, and the
                                statistics path (200 draws) on those same crops. Writes only smoke_source/. No FlowCam,
                                IFCB or SEA image is opened.
  score_dap.py --full           features (CS fitting, CS early stop, FlowCam), fits, one scoring pass. Refuses to start
                                unless AMENDMENT.md exists next to this file, the manifest SHA-256 matches, every frozen
                                hash matches and metrics.json does not exist yet. Resumable from completed chunks.

Copy this file with front117.py and libworker117.py into the scoring run's folder. Use the project venv with -I -B.
EBM fits use the n_jobs of the reference EBM unless SCORE_EBM_JOBS is set.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front117 as F  # noqa: E402

RUNS = HERE.parent
ROOT = RUNS.parents[2]
DA = ROOT / "DAPlankton/DAPlankton"
MANIFEST = ROOT / "MorphoShift_Master/prelock/data/manifest.csv"
MANIFEST_SHA = "94ab64778877071bb4649804b4493c845f791df24abafce3f42de6dc9d64e795"
SPECS = [("V2", "v2", True), ("LIB_D", "lib_d", True), ("R4", "r4", False), ("IMG", None, None)]  # run 111, weight power 1
PAIRS = [("V2", "IMG"), ("V2", "LIB_D"), ("R4", "IMG"), ("LIB_D", "IMG"), ("V2", "R4")]
PRIMARY = {"V2_minus_IMG", "V2_minus_LIB_D"}


def r111():
    """Run 111 module (imports run 110 as .R), read-only: build_inputs, fit_ebm, fit_img, run 105 group rules."""
    return F.load_module("run111", RUNS / "111_zoolake/run111.py")


def manifest():
    if F.sha(MANIFEST) != MANIFEST_SHA:
        raise SystemExit("DAPlankton manifest SHA-256 differs from the repaired manifest")
    m = pd.read_csv(MANIFEST, keep_default_na=False, dtype=str)
    m = m[m.subset == "lab"].sort_values("relpath").reset_index(drop=True)
    m["member"], m["src"], m["cls"] = m.relpath, "da", m.label
    return m


def split(m):
    tr = m[(m.instrument == "CS") & (m.role == "source_train")].reset_index(drop=True)
    es = m[(m.instrument == "CS") & (m.role == "source_early_stop")].reset_index(drop=True)
    te = m[(m.instrument == "FC") & (m.role == "reserved_test")].reset_index(drop=True)
    st = {"cs_fit": len(tr), "cs_early_stop": len(es), "fc_test": len(te),
          "train_sha_in_test": int(tr.sha256.isin(set(te.sha256)).sum()),
          "fc_counts": te.cls.value_counts().sort_index().to_dict(), "cs_fit_counts": tr.cls.value_counts().sort_index().to_dict()}
    tr = tr[~tr.sha256.isin(set(te.sha256))].reset_index(drop=True)
    return tr, es, te, st


def ebm_jobs(ref):
    j = os.environ.get("SCORE_EBM_JOBS")
    return ref if j is None else ref.set_params(n_jobs=int(j))


def fit_all(Z, F_tr, y, schema, cols, ref, r5):
    """Fit the four recipes on the CS fitting crops. Returns {tag: (model, transform(F_eval) -> X)}."""
    fitted = {}
    for tag, kind, restrict in SPECS:
        t0 = time.time()
        if kind is None:
            m = Z.fit_img(F_tr["x"], y, 1)
            fitted[tag] = (m, lambda Fe: Fe["x"])
        else:
            def make(kind=kind):
                def tf(Fe):
                    return Z.R.build_inputs(kind, F_tr["est"], F_tr["L"], F_tr["x"], Fe["est"], Fe["L"], Fe["x"], schema, cols, r5)[1]
                return tf
            Xtr, _, names, g, _ = Z.R.build_inputs(kind, F_tr["est"], F_tr["L"], F_tr["x"], F_tr["est"][:2], F_tr["L"][:2], F_tr["x"][:2], schema, cols, r5)
            m = Z.fit_ebm(ref, Xtr, y, names, g, r5, restrict, 1)
            r5.check_binning(m, Xtr)
            fitted[tag] = (m, make())
            F.log(tag, "terms", len(m.term_features_), "columns", len(names))
        F.log(f"fit {tag} done in {time.time() - t0:.0f}s")
    return fitted


def evaluate(fitted, Fe, ycls, classes, draws, groups=None):
    C = len(classes)
    ci_ = {c: i for i, c in enumerate(classes)}
    y_i = np.array([ci_[c] for c in ycls])
    P, res = {}, {"n": int(len(y_i)), "models": {}}
    for tag, (m, tf) in fitted.items():
        assert list(m.classes_) == classes, tag
        pr = m.predict_proba(tf(Fe))
        P[tag] = pr.argmax(1)
        K = F.confusion(y_i, P[tag], C)
        st = F.stat_set(K, C)
        st.update(F.calibration(y_i, pr, C))
        tp, t, pp = np.diag(K), K.sum(1), K.sum(0)
        st.update({"bray_curtis": F.bray_curtis(y_i, P[tag], C),
                   "per_class": {c: {"support": int(t[i]), "recall": round(float(tp[i] / max(t[i], 1)), 4),
                                     "f1": round(float(2 * tp[i] / max(t[i] + pp[i], 1)), 4)} for i, c in enumerate(classes)},
                   "confusion": K.astype(int).tolist()})
        if hasattr(m, "term_features_"):
            st["terms"] = len(m.term_features_)
        res["models"][tag] = st
    bt = F.boot_paired(y_i, P, C, C, groups, draws)
    for tag in P:
        res["models"][tag]["ci_image"] = {s: F.ci(bt[tag][s]) for s in F.STATS}
    res["paired"] = {}
    for a, b in PAIRS:
        res["paired"][f"{a}_minus_{b}"] = {
            "macro_f1_diff_pp": round(100 * (res["models"][a]["macro_f1"] - res["models"][b]["macro_f1"]), 2),
            "ci_pp_image": [round(100 * v, 2) for v in F.ci(bt[a]["macro_f1"] - bt[b]["macro_f1"])],
            "accuracy_diff_pp": round(100 * (res["models"][a]["accuracy"] - res["models"][b]["accuracy"]), 2),
            "primary_question": f"{a}_minus_{b}" in PRIMARY}
    return res, P


def feats(ev, rows, name, workers, Image, ImageFilter, Swin, thr, cols, out):
    fe = F.features(rows, out / name, ev, Image, ImageFilter, Swin, thr, cols, {"da": DA}, workers)
    return fe


def run_smoke():
    out = HERE / "smoke_source"
    out.mkdir(exist_ok=True)
    F.LOG[0] = out / "smoke_log.txt"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # smoke runs are CPU-only
    os.environ.setdefault("SCORE_EBM_JOBS", "1")
    t0 = time.time()
    F.log("=== score_dap smoke on 20 CytoSense fitting crops ===")
    m = manifest()
    tr, _, _, st = split(m)
    labs = sorted(tr.cls.unique())[:4]
    rows = pd.concat([tr[tr.cls == c].sample(5, random_state=0) for c in labs]).sort_values("member").reset_index(drop=True)
    assert (rows.instrument == "CS").all() and (rows.role == "source_train").all()
    Z = r111()
    ev, Image, ImageFilter, Swin = F.setup()
    frozen = F.check_frozen(ev)
    import cpu_shim117  # smoke only: frozen CUDA functions replaced in memory by CPU copies
    frozen["cpu_shim"] = cpu_shim117.apply(ev)
    cfg = F.jread(ev.LEAD / "config.json")
    schema, thr = cfg["schema"], cfg["noise_threshold"]
    cols = F.lib_columns(ev)
    fe = feats(ev, rows, "features", 1, Image, ImageFilter, Swin, thr, cols, out)
    models = ev.load_models()  # project bundles listed in run 097 frozen.json, hash-checked above
    fe["est"] = ev.prior.forecast(models["ensemble"], fe["x"], fe["direct"])
    ref = ebm_jobs(models["bundle"]["LIB_R4"])
    fitted = fit_all(Z, fe, rows.cls.to_numpy(), schema, cols, ref, Z.R.r105())
    res, _ = evaluate(fitted, fe, rows.cls.to_numpy(), labs, 200)
    rep = {"n": len(rows), "labels": labs, "failed": int(fe["failed"].sum()), "x_shape": list(fe["x"].shape),
           "L_shape": list(fe["L"].shape), "library_nan_rate": float(np.isnan(fe["L"]).mean()),
           "finite_x": bool(np.isfinite(fe["x"]).all()), "in_sample_macro_f1": {k: round(v["macro_f1"], 3) for k, v in res["models"].items()},
           "paired_keys": sorted(res["paired"]), "split_stats": {k: v for k, v in st.items() if not isinstance(v, dict)},
           "frozen": frozen, "device": "cpu", "seconds": round(time.time() - t0),
           "note": "smoke test on 20 CytoSense source crops, fitted and scored in-sample; not a result"}
    F.jwrite(out / "smoke_report.json", rep)
    F.log("SMOKE OK", json.dumps(rep, default=str))


def run_full():
    F.LOG[0] = HERE / "run_log.txt"
    if not (HERE / "AMENDMENT.md").exists():
        raise SystemExit("AMENDMENT.md missing next to score_dap.py")
    if (HERE / "metrics.json").exists():
        raise SystemExit("metrics.json exists: the one-shot pass has already run")
    t0 = time.time()
    F.log("=== DAPlankton FlowCam one-shot pass (Design 2) ===")
    m = manifest()
    tr, es, te, st = split(m)
    Z = r111()
    ev, Image, ImageFilter, Swin = F.setup()
    frozen = F.check_frozen(ev)
    cfg = F.jread(ev.LEAD / "config.json")
    schema, thr = cfg["schema"], cfg["noise_threshold"]
    cols = F.lib_columns(ev)
    workers = int(os.environ.get("SCORE_WORKERS", "2"))
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    models = ev.load_models()  # project bundles listed in run 097 frozen.json, hash-checked above
    Fs = {}
    for name, rows in (("cs_fit", tr), ("cs_early_stop", es), ("fc_test", te)):  # FlowCam decoded last, after the fits' inputs
        fe = feats(ev, rows, name, workers, Image, ImageFilter, Swin, thr, cols, work)
        fe["est"] = ev.prior.forecast(models["ensemble"], fe["x"], fe["direct"])
        ok = ~fe["failed"]
        Fs[name] = ({k: v[ok] for k, v in fe.items()}, rows[ok].reset_index(drop=True), rows.member[~ok].tolist())
    F_tr, rtr, _ = Fs["cs_fit"]
    classes = sorted(rtr.cls.unique())
    assert len(classes) == 15, classes
    ref = ebm_jobs(models["bundle"]["LIB_R4"])
    fitted = fit_all(Z, F_tr, rtr.cls.to_numpy(), schema, cols, ref, Z.R.r105())
    F_es, res_, _ = Fs["cs_early_stop"]
    source_check, _ = evaluate(fitted, F_es, res_.cls.to_numpy(), classes, 2000)
    F_te, rte, dropped = Fs["fc_test"]
    res, P = evaluate(fitted, F_te, rte.cls.to_numpy(), classes, 2000)
    metrics = {"design": 2, "split": st, "fc_failures_dropped": dropped, "fc_scored": res, "cs_early_stop_source_check": source_check,
               "group_bootstrap": "not run: the manifest and file names carry no culture or sample identifier",
               "library_nan_rate_fc": round(float(np.isnan(F_te["L"]).mean()), 5),
               "noise_gated_share_fc": round(float(F_te["gated"].mean()), 4), "frozen": frozen,
               "published_context": {"table3_no_adaptation_avg": {"alexnet": 38.5, "resnet18": 28.9},
                                     "table3_to_fc_no_adaptation": {"ifcb_to_fc": {"alexnet": 31.7, "resnet18": 13.8},
                                                                    "cs_to_fc": {"alexnet": 19.0, "resnet18": 6.3}},
                                     "table3_deep_meda": {"avg_resnet": 67.0, "cs_to_fc": {"alexnet": 47.4, "resnet": 43.1}},
                                     "note": "accuracy, 80/20 random splits, unlabelled target images used for adaptation; context only"},
               "seconds": round(time.time() - t0)}
    out = rte[["member", "cls"]].copy()
    for tag, p in P.items():
        out[f"pred_{tag}"] = np.asarray(classes)[p]
    out.to_csv(HERE / "predictions.csv", index=False)
    F.jwrite(HERE / "metrics.json", metrics)
    F.jwrite(HERE / "config.json", {"score_dap_py_sha256": F.sha(Path(__file__)), "front117_py_sha256": F.sha(HERE / "front117.py"),
                                    "libworker117_py_sha256": F.sha(HERE / "libworker117.py"), "amendment_sha256": F.sha(HERE / "AMENDMENT.md"),
                                    "manifest_sha256": MANIFEST_SHA, "specs": SPECS, "pairs": PAIRS, "workers": workers})
    F.log("DONE", {k: round(100 * v["macro_f1"], 2) for k, v in res["models"].items()},
          {k: (v["macro_f1_diff_pp"], v["ci_pp_image"]) for k, v in res["paired"].items()})


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    if "--smoke-source" in sys.argv:
        run_smoke()
    elif "--full" in sys.argv:
        run_full()
    else:
        print(__doc__)
