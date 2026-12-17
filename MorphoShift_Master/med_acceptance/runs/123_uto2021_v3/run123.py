"""Run 123: second-use cross-site check of the frozen v3 on SYKE Utö 2021 (see AMENDMENT.md).

  run123.py hashes     recompute the run 108 / 122 hashes (and those of the other frozen files used)
  run123.py features   x and x8 (GPU) and the library columns (2 CPU workers), chunked and resumable -> work/features/
  run123.py check1     pipeline reproduction (IMG092 against run 099; LIB-R4 v2 inputs against the run 117 smoke test)
  run123.py score      predictions.csv, metrics.json, REPORT.md (needs check 1 passed)
  run123.py verify     done-when checks

Run with: prelock/.venv/Scripts/python.exe -I -B run123.py <stage>. Nothing is fitted. Earlier runs are read only.
Direct measurements and the noise gate are reused from the run 099 front-end cache. Nothing is imported or read from
the run 097 folder: its evaluate.py is only hashed because the run 108 and 122 frozen.json files list it.
"""

import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = RUNS.parents[1]  # repository
PROJECT = ROOT.parent  # frozen.json paths are relative to this folder
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from morphoshift import io, models, views  # noqa: E402

R092, R099, R108, R117, R122 = (RUNS / n for n in (
    "092_full_training", "099_syke_confirmation", "108_lib_r4_v2_freeze", "117_phase_d_prep", "122_v3_freeze"))
LEAD = RUNS / "044_noise_robustness"
STEP3 = PROJECT / "research" / "novelty_search" / "step3"
ZIP = PROJECT / "external_data" / "SYKE_Uto2021" / "phytoplankton_Uto_2021_labeled.zip"
WORK = HERE / "work"
FEAT = WORK / "features"
LOGFILE = HERE / "run_log.txt"
CHUNK, GPU_CROPS, WORKERS = 512, 16, 2
N_COHORT, N_BINS = 36922, 58
LABEL = ("**Second-use cross-site check, not a held-out confirmation.** SYKE Utö 2021 was already scored in run 099, used "
         "for calibration in run 102 and used for 20-crop smoke tests in run 117.")
STORED = ("LIB_R4", "IMG092", "REF044")
NEW = ("V3", "V3_no_offsets", "IMG092_A6", "LIB_R4_v2")
ORDER = ("V3", "V3_no_offsets", "IMG092_A6", "LIB_R4_v2", "LIB_R4", "IMG092", "REF044")
SHOW = {"V3": "v3", "V3_no_offsets": "v3 without offsets", "IMG092_A6": "IMG092+A6", "LIB_R4_v2": "LIB-R4 v2",
        "LIB_R4": "LIB-R4", "IMG092": "IMG092", "REF044": "REF044"}
PAIRS = [("1_V3_minus_LIB_R4_v2", "V3", "LIB_R4_v2"), ("2_V3_minus_LIB_R4", "V3", "LIB_R4"),
         ("3_IMG092_A6_minus_IMG092", "IMG092_A6", "IMG092"), ("4_IMG092_A6_minus_V3", "IMG092_A6", "V3")]
READ = ("1_V3_minus_LIB_R4_v2", "3_IMG092_A6_minus_IMG092")


def log(*a):
    io.log(*a, file=LOGFILE)


def need(ok, msg):
    if not ok:
        raise SystemExit("BLOCKED: " + str(msg))


def r099():
    return models.load_module("run099_for123", R099 / "run.py")  # module level holds constants and functions only


def cohort():
    p = pd.read_csv(R099 / "predictions.csv", keep_default_na=False)
    need(len(p) == N_COHORT and p["bin"].nunique() == N_BINS and p.member.is_unique, "run 099 cohort size")
    mapping = r099().MAPPING
    need((p.folder.map(mapping) == p.med_class).all(), "run 099 class mapping")
    return p


def front099(members):
    parts = []
    for f in sorted((R099 / "work" / "front").glob("front_*.npz")):
        with np.load(f, allow_pickle=False) as z:
            parts.append({k: z[k] for k in ("member", "x", "direct", "gated", "failed")})
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    need(out["member"].tolist() == members.tolist() and not out["failed"].any(), "run 099 front cache order or failures")
    return out


# ------------------------------------------------------------------ hashes

def stage_hashes():
    out = {}
    for name, path, keys in (("run108", R108 / "frozen.json", ("files",)), ("run122", R122 / "frozen.json", ("files", "inputs"))):
        f = io.read_json(path)
        listed = {k: v for key in keys for k, v in f[key].items()}
        bad = [k for k, v in listed.items() if io.sha256(PROJECT / k) != v]
        need(not bad, f"{name} hashes differ: {bad}")
        out[name] = {"checked": len(listed), "mismatches": 0}
    # IMG092 head (run 092): its SHA-256 is recorded in run 118 frozen.json
    f118 = (RUNS / "118_phase_f_freeze" / "frozen.json").read_text(encoding="utf-8")
    h = io.sha256(R092 / "image_only.joblib")
    need(h in f118, "run 092 image_only.joblib is not the file recorded in run 118")
    # run 044 estimators: recorded in run 090 bundle.json
    b90 = (RUNS / "090_prelock" / "bundle.json").read_text(encoding="utf-8")
    need(all(io.sha256(LEAD / f"noise_seed{s}.pt") in b90 for s in (42, 43, 44)), "run 044 estimator hashes")
    c99 = io.read_json(R099 / "config.json")
    need(io.sha256(STEP3 / "library.py") == c99["library_py_sha256"], "library.py differs from run 099")
    need(io.sha256(R099 / "run.py") == c99["run_py_sha256"], "run 099 run.py differs")
    need(r099().sha(ZIP, "md5") == c99["zip_md5"], "Utö archive MD5")
    out.update({"run092_image_head_matches_run118": True, "run044_estimators_match_run090": True,
                "uto_archive_md5_matches": True})
    io.write_json(WORK / "hashes.json", out)
    log("hashes ok", out)


# ------------------------------------------------------------------ features

def lib_columns():
    import joblib
    b3 = joblib.load(R122 / "v3_bundle.joblib")  # project bundle, hash checked in stage hashes
    b2 = joblib.load(R108 / "models.joblib")  # project bundle, hash checked in stage hashes
    need(list(b2["library_columns"]) == list(b3["library_columns"]), "v2 and v3 library columns differ")
    return list(b3["library_columns"]) + ["qc_log_major_px"]


def stage_features():
    import multiprocessing as mp

    from PIL import Image
    need((WORK / "hashes.json").exists(), "run stage hashes first")
    FEAT.mkdir(parents=True, exist_ok=True)
    members = cohort().member.to_numpy(str)
    cols = lib_columns()
    sys.path.insert(0, str(R117))
    import libworker117
    prior = models.load_module("blur_123", RUNS / "049_spatial_adapter" / "run.py").pilot
    enc = views.Encoder(prior.prepare, prior.encoder)
    chunks = [members[s:s + CHUNK] for s in range(0, len(members), CHUNK)]
    todo = [c for c in range(len(chunks)) if not (FEAT / f"chunk_{c:04d}.npz").exists()]
    pool = mp.get_context("spawn").Pool(WORKERS, initializer=libworker117.init,
                                        initargs=(str(STEP3 / "library.py"), str(STEP3), {"uto": str(ZIP)}, cols))
    t0, done = time.time(), 0
    try:
        # library jobs for all chunks are queued at once; the 2 workers run beside the single GPU process
        jobs = {c: [pool.apply_async(libworker117.work, ([("uto", m) for m in chunks[c][i:i + 128]],))
                    for i in range(0, len(chunks[c]), 128)] for c in todo}
        with zipfile.ZipFile(ZIP) as z:
            def read(m):
                with z.open(m) as h, Image.open(h) as im:
                    return np.asarray(im.convert("L"))

            for c in todo:
                sub = chunks[c]
                x8, x1 = [], []
                for g0 in range(0, len(sub), GPU_CROPS):
                    grays = [read(m) for m in sub[g0:g0 + GPU_CROPS]]
                    flat = [v for g in grays for v in views.dihedral_views(g)]
                    e = enc.embed(flat).reshape(len(grays), views.N_VIEWS, views.N_EMBED)
                    shapes = [g.shape for g in grays]
                    x8.append(views.combine(e, shapes))
                    x1.append(views.combine(e[:, :1], shapes))
                res = [j.get() for j in jobs.pop(c)]
                L = np.concatenate([r[0] for r in res])
                failed = np.concatenate([r[1] for r in res])
                for r in res:
                    for msg in r[2]:
                        log("library failure", msg)
                tmp = FEAT / f"chunk_{c:04d}.partial.npz"
                np.savez(tmp, member=sub, x=np.concatenate(x1), x8=np.concatenate(x8), L=L, failed=failed, columns=np.array(cols))
                os.replace(tmp, FEAT / f"chunk_{c:04d}.npz")
                done += len(sub)
                rate = done / (time.time() - t0)
                left = sum(len(chunks[k]) for k in jobs) / rate / 60
                log(f"features chunk {c + 1}/{len(chunks)}  {rate:.1f} crops/s, about {left:.0f} min left")
    finally:
        pool.terminate()
        pool.join()
    log(f"features done in {time.time() - t0:.0f}s")


def load_features(members):
    parts = []
    for c in range(0, (len(members) + CHUNK - 1) // CHUNK):
        with np.load(FEAT / f"chunk_{c:04d}.npz", allow_pickle=False) as z:
            parts.append({k: z[k] for k in ("member", "x", "x8", "L", "failed")})
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    need(out["member"].tolist() == members.tolist(), "feature order")
    return out


# ------------------------------------------------------------------ the frozen models

def setup_models():
    import joblib
    blur = models.load_module("blur_123", RUNS / "049_spatial_adapter" / "run.py")
    prior = blur.pilot
    schema = io.read_json(LEAD / "config.json")["schema"]
    ensemble = [blur.restore(LEAD / f"noise_seed{s}.pt", 386, 16) for s in prior.SEEDS]  # project files, hash checked
    sys.path.insert(0, str(R117))
    ss = models.load_module("score_syke_123", R117 / "score_syke.py")  # run 117 input builder (v2_inputs)
    # all three are project bundles whose SHA-256 values are checked in stage hashes
    b2 = joblib.load(R108 / "models.joblib")
    img92 = joblib.load(R092 / "image_only.joblib")
    need(list(b2["schema_23"]) == list(schema), "run 108 schema differs from run 044 schema")
    return prior, schema, ensemble, ss, b2, img92


def v2_matrix(prior, schema, ensemble, ss, b2, x, direct, L):
    est = prior.forecast(ensemble, x, direct)  # 16 estimates plus the 7 direct columns
    return ss.v2_inputs(b2, est, L, x, schema)


def calibration(y_i, proba):
    """ECE (15 bins) and Brier over all 15 classes (run 117 `front117.calibration`)."""
    sys.path.insert(0, str(R117))
    import front117
    return front117.calibration(y_i, proba, None)


# ------------------------------------------------------------------ check 1

def stage_check1():
    p = cohort()
    members = p.member.to_numpy(str)
    fe, f99 = load_features(members), front099(members)
    prior, schema, ensemble, ss, b2, img92 = setup_models()
    stored = p.IMG092.to_numpy(str)
    y = p.med_class.to_numpy(str)
    pred = img92.predict(fe["x"]).astype(str)
    cached = img92.predict(f99["x"]).astype(str)
    proba_c = img92.predict_proba(f99["x"])
    cls = [str(c) for c in img92.classes_]
    cal = calibration(np.array([cls.index(v) for v in y]), proba_c)
    ref_cal = io.read_json(R099 / "metrics.json")["scores"]["IMG092"]["calibration"]
    a = {"n": len(p), "agreement_pct_fresh_x": round(100 * float((pred == stored).mean()), 4),
         "differences_fresh_x": int((pred != stored).sum()),
         "differences_run099_cached_x": int((cached != stored).sum()),
         "max_abs_diff_fresh_x_vs_cached_x": float(np.abs(fe["x"] - f99["x"]).max()),
         "min_cosine_fresh_x_vs_cached_x": float(views.cosine(fe["x"], f99["x"]).min()),
         "calibration_code_on_cached_x": cal, "run099_IMG092_calibration": ref_cal}
    a["passed"] = bool(a["agreement_pct_fresh_x"] >= 99.5)

    with np.load(R117 / "smoke_uto" / "features" / "chunk_0000.npz", allow_pickle=False) as z:
        s = {k: z[k] for k in ("member", "x", "direct", "gated", "L", "failed")}
    pos = pd.Series(np.arange(len(members)), index=members).loc[s["member"]].to_numpy()
    with np.errstate(invalid="ignore"):
        dL = np.abs(fe["L"][pos] - s["L"])
    X_smoke = v2_matrix(prior, schema, ensemble, ss, b2, s["x"], s["direct"], s["L"])
    X_ours = v2_matrix(prior, schema, ensemble, ss, b2, fe["x"][pos], f99["direct"][pos], fe["L"][pos])
    m = b2["LIB_R4_v2"]
    p_smoke, p_ours = m.predict(X_smoke).astype(str), m.predict(X_ours).astype(str)
    counts = {str(k): int(v) for k, v in pd.Series(p_smoke).value_counts().items()}
    ref_counts = io.read_json(R117 / "smoke_uto" / "smoke_report.json")["v2_predictions"]
    b = {"n": int(len(pos)),
         "library_max_abs_diff": float(np.nanmax(dL)),
         "library_nan_pattern_equal": bool(np.array_equal(np.isnan(fe["L"][pos]), np.isnan(s["L"]))),
         "direct_max_abs_diff": float(np.abs(f99["direct"][pos] - s["direct"]).max()),
         "gate_equal": bool(np.array_equal(f99["gated"][pos], s["gated"])),
         "x_max_abs_diff_gpu_vs_smoke_cpu": float(np.abs(fe["x"][pos] - s["x"]).max()),
         "x_min_cosine": float(views.cosine(fe["x"][pos], s["x"]).min()),
         "v2_input_matrix_max_abs_diff": float(np.abs(X_ours - X_smoke).max()),
         "v2_prediction_differences": int((p_ours != p_smoke).sum()),
         "v2_counts_from_smoke_features": counts, "v2_counts_in_smoke_report": ref_counts}
    # the smoke features were made on the CPU (float32), so x is held to cosine; the measured inputs must be equal
    b["passed"] = bool(b["library_max_abs_diff"] <= 1e-9 and b["library_nan_pattern_equal"] and b["direct_max_abs_diff"] <= 1e-9
                       and b["gate_equal"] and b["x_min_cosine"] >= 0.9999 and b["v2_prediction_differences"] == 0
                       and counts == ref_counts)
    out = {"img092_reproduction": a, "run117_smoke_parity": b, "passed": bool(a["passed"] and b["passed"])}
    io.write_json(WORK / "check1.json", out)
    log("check 1", json.dumps(out))
    need(out["passed"], "check 1 failed")


# ------------------------------------------------------------------ score

def basic_scores(y, pred, classes, all_classes):
    """Run 099 layout: macro-F1, accuracy and per-class recall/F1 over `classes`; any other prediction counts as wrong."""
    per = {}
    f1s = []
    for c in classes:
        t, pp, tp = int((y == c).sum()), int((pred == c).sum()), int(((y == c) & (pred == c)).sum())
        f1 = 2 * tp / (t + pp) if t + pp else 0.0
        f1s.append(f1)
        per[c] = {"support": t, "recall": round(100 * tp / t, 2), "f1": round(100 * f1, 2)}
    ct = pd.crosstab(pd.Series(y), pd.Series(pred)).reindex(index=classes, columns=all_classes, fill_value=0)
    return {"macro_f1": round(100 * float(np.mean(f1s)), 2), "accuracy": round(100 * float((y == pred).mean()), 2),
            "per_class": per, "predicted_outside_mapped_classes_pct": round(100 * float((~np.isin(pred, classes)).mean()), 2),
            "confusion_15_columns": {"rows": classes, "columns": all_classes, "counts": ct.to_numpy().tolist()}}


def macro(y, pred, classes):
    out = []
    for c in classes:
        den = int((y == c).sum()) + int((pred == c).sum())
        out.append(2 * int(((y == c) & (pred == c)).sum()) / den if den else 0.0)
    return float(np.mean(out))


def compare(boot, y, after, before, groups, classes):
    lo, hi = boot(y, after, before, groups, classes)
    return {"diff_pp": round(100 * (macro(y, after, classes) - macro(y, before, classes)), 2),
            "lo_pp": round(100 * lo, 2), "hi_pp": round(100 * hi, 2),
            "fixes": int(((before != y) & (after == y)).sum()), "breaks": int(((before == y) & (after != y)).sum())}


def reading(lo, hi):
    if lo > 0:
        return "transfers"
    if hi < 0:
        return "cross-site regression"
    return "no evidence of transfer"


def stage_score():
    import joblib
    import torch

    from morphoshift import arms, offsets
    c1 = io.read_json(WORK / "check1.json")
    need(c1["passed"], "check 1 has not passed")
    hashes = io.read_json(WORK / "hashes.json")
    p = cohort()
    members = p.member.to_numpy(str)
    fe, f99 = load_features(members), front099(members)
    prior, schema, ensemble, ss, b2, img92 = setup_models()
    R = models.load_module("run122_for123", R122 / "run.py")  # predict_v3, with_offsets, load_estimator
    r94 = arms.r094()
    b3 = joblib.load(R122 / "v3_bundle.joblib")  # project bundle, hash checked
    head = joblib.load(R122 / "image_head.joblib")  # project bundle, hash checked
    classes15 = [str(c) for c in b3["classes"]]
    need(b3["schema_23"] == schema, "v3 schema differs")
    need(not fe["failed"].any(), f"{int(fe['failed'].sum())} library failures: count them before scoring")
    L23, qc = fe["L"][:, :-1], fe["L"][:, -1]
    direct = f99["direct"]
    pred, proba = {}, {}

    ens3 = [R.load_estimator(R122 / f"v3_estimator_seed{s}.pt", "cuda") for s in r94.SEEDS]
    est16 = np.mean([r94.project(m, fe["x"], "cuda") for m in ens3], axis=0)
    v3, base = R.predict_v3(b3, est16, direct, qc, L23, fe["x8"])
    off = np.asarray(b3["offsets"], float)
    z = offsets.logp_from_proba(base) + off
    q = np.exp(z - z.max(1, keepdims=True))
    pred["V3"], proba["V3"] = v3.astype(str), q / q.sum(1, keepdims=True)  # run 121 A5 calibration convention
    pred["V3_no_offsets"] = R.with_offsets(b3["classes"], base, np.zeros(len(classes15))).astype(str)
    proba["V3_no_offsets"] = base.astype(np.float64)
    need(np.array_equal(pred["V3"], np.array(classes15)[proba["V3"].argmax(1)]), "v3 argmax")

    m = head["model"]
    need([str(c) for c in m.classes_] == classes15, "image head class order")
    pred["IMG092_A6"], proba["IMG092_A6"] = m.predict(fe["x8"]).astype(str), m.predict_proba(fe["x8"])

    m2 = b2["LIB_R4_v2"]
    need([str(c) for c in m2.classes_] == classes15, "LIB-R4 v2 class order")
    X2 = v2_matrix(prior, schema, ensemble, ss, b2, fe["x"], direct, fe["L"])
    pred["LIB_R4_v2"], proba["LIB_R4_v2"] = m2.predict(X2).astype(str), m2.predict_proba(X2)
    log("predictions done; cuda", torch.cuda.get_device_name())

    for k in STORED:
        pred[k] = p[k].to_numpy(str)
    y = p.med_class.to_numpy(str)
    groups = p["bin"].to_numpy(str)
    M99 = io.read_json(R099 / "metrics.json")
    classes = list(M99["classes_scored"])
    y_i = np.array([classes15.index(v) for v in y])
    sc = {}
    for k in ORDER:
        s = basic_scores(y, pred[k], classes, classes15)
        s["calibration"] = calibration(y_i, proba[k]) if k in proba else M99["scores"][k]["calibration"]
        sc[k] = s
    for k in STORED:
        need(sc[k] == M99["scores"][k], f"{k} scores differ from run 099 metrics.json")

    boot = r099().bootstrap_diff
    ob = {"y": y.astype(object), "g": groups}
    preds = {k: v.astype(object) for k, v in pred.items()}
    cmp = {n: compare(boot, ob["y"], preds[a], preds[b], groups, classes) for n, a, b in PAIRS}
    for n in READ:
        cmp[n]["reading"] = reading(cmp[n]["lo_pp"], cmp[n]["hi_pp"])

    s1c = list(M99["S1_three_genus_classes"]["classes"])
    m1 = np.isin(y, s1c)
    s1 = {"classes": s1c, "n": int(m1.sum()),
          "scores": {k: {"macro_f1": round(100 * macro(y[m1], pred[k][m1], s1c), 2),
                         "accuracy": round(100 * float((y[m1] == pred[k][m1]).mean()), 2)} for k in ORDER},
          "comparisons": {n: compare(boot, ob["y"][m1], preds[a][m1], preds[b][m1], groups[m1], s1c) for n, a, b in PAIRS}}
    for k in STORED:
        need(s1["scores"][k] == M99["S1_three_genus_classes"]["scores"][k], f"{k} S1 differs from run 099")

    # the comparison code must give run 099's stored values on a pair run 099 reported
    ref = M99["comparisons"]["IMG092_vs_LIB_R4"]
    got = compare(boot, ob["y"], preds["IMG092"], preds["LIB_R4"], groups, classes)
    need(got == {k: ref[k] for k in got}, f"comparison code differs from run 099: {got} vs {ref}")

    c122 = io.read_json(R122 / "frozen.json")["checks"]
    c092 = io.read_json(R092 / "config.json")
    training = {"v3": c122["n_rows"], "IMG092_A6": c122["n_rows"], "IMG092": c092["fit_rows"],
                "LIB_R4_v2": io.read_json(R117 / "v2_inputs_check_out.json")["shape"][0],
                "augmented_views_in_both_image_heads": c092["augmented"]}
    need(c122["image_head"]["rows_fitted"] == c122["n_rows"] + c092["augmented"], "image head fitting rows")
    metrics = {
        "training_rows": training,
        "run": "123_uto2021_v3", "status_of_data": "second use: scored in run 099, calibration in run 102, smoke tests in run 117",
        "n_scored": int(len(p)), "bins": int(len(set(groups))), "classes_scored": M99["classes_scored"],
        "coverage": {k: int((pred[k] != "").sum()) for k in ORDER},
        "load_or_measure_failures": int(fe["failed"].sum()),
        "scores": sc, "comparisons": cmp, "S1_three_genus_classes": s1,
        "bootstrap": {"draws": 2000, "seed": 42, "group": "ifcb_bin"},
        "library_nan_rate": round(float(np.isnan(fe["L"][:, :-1]).mean()), 5),
        "noise_gated_share": round(float(f99["gated"].mean()), 4),
        "v3_predictions_changed_by_offsets": int((pred["V3"] != pred["V3_no_offsets"]).sum()),
        "checks": {"1_pipeline_reproduction": c1, "3_hashes": hashes,
                   "comparison_code_reproduces_run099": True, "stored_models_equal_run099_metrics": True},
        "calibration_source": {"computed_here": list(NEW), "copied_from_run099": list(STORED),
                               "V3": "softmax of the offset-adjusted log-probabilities (run 121 A5 convention)"},
    }
    io.write_json(HERE / "metrics.json", metrics)
    pd.DataFrame({"member": p.member, "folder": p.folder, "bin": p["bin"], "med_class": y,
                  **{k: pred[k] for k in ORDER}}).to_csv(HERE / "predictions.csv", index=False)
    (HERE / "REPORT.md").write_text(report_text(io.read_json(HERE / "metrics.json")), encoding="utf-8")
    log("scored", {k: sc[k]["macro_f1"] for k in ORDER})
    log("comparisons", json.dumps(cmp))


# ------------------------------------------------------------------ report

def report_text(m):
    sc, cmp, s1 = m["scores"], m["comparisons"], m["S1_three_genus_classes"]
    c1 = m["checks"]["1_pipeline_reproduction"]
    a, b = c1["img092_reproduction"], c1["run117_smoke_parity"]
    h = m["checks"]["3_hashes"]
    classes = list(m["classes_scored"])
    title = {"1_V3_minus_LIB_R4_v2": "1. v3 − LIB-R4 v2", "2_V3_minus_LIB_R4": "2. v3 − LIB-R4",
             "3_IMG092_A6_minus_IMG092": "3. IMG092+A6 − IMG092", "4_IMG092_A6_minus_V3": "4. IMG092+A6 − v3"}
    iv = lambda v: f"{v['diff_pp']:+.2f} ({v['lo_pp']:+.2f} to {v['hi_pp']:+.2f})"  # noqa: E731
    r1, r3 = (cmp[n] for n in READ)
    L = ["# Run 123: cross-site check of the frozen v3 on SYKE Utö 2021", "", LABEL,
         "No model was refitted, tuned or calibrated on it here.", "",
         f"- **Sprint effect, v3 − LIB-R4 v2:** {iv(r1)} points of macro-F1: **{r1['reading']}**.",
         f"- **Image-head effect, IMG092+A6 − IMG092:** {iv(r3)}: **{r3['reading']}**.", "",
         f"Cohort: {m['n_scored']:,} crops in {m['bins']} IFCB bins, {len(classes)} Med classes (run 099). Models predict all 15 "
         "classes; a prediction outside the 4 counts as wrong.", "",
         "## Scores", "",
         "| Model | Macro-F1 (4 classes) | Accuracy | ECE (15 bins) | Brier | Outside the 4 classes |",
         "|---|---|---|---|---|---|"]
    for k in ORDER:
        s = sc[k]
        L.append(f"| {SHOW[k]} | {s['macro_f1']:.2f} | {s['accuracy']:.2f} | {s['calibration']['ece_15']:.4f} | "
                 f"{s['calibration']['brier']:.4f} | {s['predicted_outside_mapped_classes_pct']:.2f}% |")
    L += ["", "LIB-R4, IMG092 and REF044 are the stored run 099 predictions (their ECE and Brier are copied from run 099). v3 "
          "calibration uses the softmax of the offset-adjusted log-probabilities (run 121 A5 convention).", "",
          "## Paired comparisons (macro-F1, points; bin-paired bootstrap, 2,000 draws, seed 42)", "",
          "| Comparison | Difference (95% interval) | Fixes | Breaks | Reading |", "|---|---|---|---|---|"]
    for n, v in cmp.items():
        L.append(f"| {title[n]} | {iv(v)} | {v['fixes']:,} | {v['breaks']:,} | {v.get('reading', 'descriptive')} |")
    L += ["", "The reading rule was fixed in the amendment for comparisons 1 and 3 only. Neither outcome changes a frozen model. "
          "Fixes and breaks count crops, so they can point the other way from macro-F1.", "",
          "## Per-class F1", "",
          "| Class | Crops | " + " | ".join(SHOW[k] for k in ORDER) + " |", "|---|---|" + "---|" * len(ORDER)]
    for c in classes:
        L.append(f"| {c} | {m['classes_scored'][c]:,} | " + " | ".join(f"{sc[k]['per_class'][c]['f1']:.2f}" for k in ORDER) + " |")
    L += ["", "## Component diagnostic: v3 without offsets", "",
          f"Pre-offset argmax: macro-F1 {sc['V3_no_offsets']['macro_f1']:.2f} against {sc['V3']['macro_f1']:.2f} with offsets "
          f"({m['v3_predictions_changed_by_offsets']:,} predictions differ). The offsets were tuned to Med class frequencies. "
          "For information only; v3 includes them.", "",
          f"## Sensitivity S1: three classes, Centric dropped ({s1['n']:,} crops)", "",
          "| Model | Macro-F1 | Accuracy |", "|---|---|---|"]
    L += [f"| {SHOW[k]} | {s1['scores'][k]['macro_f1']:.2f} | {s1['scores'][k]['accuracy']:.2f} |" for k in ORDER]
    L += ["", "| Comparison | Difference (95% interval) | Fixes | Breaks |", "|---|---|---|---|"]
    L += [f"| {title[n]} | {iv(v)} | {v['fixes']:,} | {v['breaks']:,} |" for n, v in s1["comparisons"].items()]
    L += ["", "## Checks", "",
          f"1. **Pipeline reproduction: {'passed' if c1['passed'] else 'FAILED'}.** IMG092 from freshly extracted Swin `x` agrees "
          f"with run 099 on {a['agreement_pct_fresh_x']:.4f}% of {a['n']:,} crops ({a['differences_fresh_x']} differ; required "
          f"99.5%). On the {b['n']} run 117 smoke crops the library columns differ by at most {b['library_max_abs_diff']:.1e} and "
          f"the direct measurements by {b['direct_max_abs_diff']:.1e}; the LIB-R4 v2 input matrix differs by at most "
          f"{b['v2_input_matrix_max_abs_diff']:.2e} (smoke `x` was computed on the CPU in float32, minimum cosine "
          f"{b['x_min_cosine']:.7f}) and {b['v2_prediction_differences']} predictions differ.",
          "2. **Coverage:** " + ", ".join(f"{SHOW[k]} {v:,}" for k, v in m["coverage"].items()) +
          f"; {m['load_or_measure_failures']} load or measurement failures.",
          f"3. **Hashes: passed.** Run 108 ({h['run108']['checked']} files) and run 122 ({h['run122']['checked']} files) recompute; "
          "the run 092 image head matches run 118's record and the run 044 estimators match run 090's.",
          "4. **Metric code:** recomputed macro-F1, accuracy, per-class values, S1 and one run 099 paired interval equal run 099's "
          "`metrics.json`.", "",
          "## Limits", "",
          "- Second use of this data. It is a cross-site check, not a confirmation.",
          f"- Comparisons 1 and 3 do not isolate the sprint's method changes. v3 and IMG092+A6 were also fitted on more crops "
          f"({m['training_rows']['v3']:,} pool crops) than LIB-R4 v2 ({m['training_rows']['LIB_R4_v2']:,}) and IMG092 "
          f"({m['training_rows']['IMG092']:,}), both image heads with {m['training_rows']['augmented_views_in_both_image_heads']:,} "
          "augmented views on top. This run cannot say which change caused a difference.",
          "- Four classes from one site and instrument, with a taxonomy mapping made for run 099.",
          "- The interval resamples IFCB bins and does not cover site-to-site or year-to-year variation.",
          "- v3 was selected after seeing results on the Med pool (run 122).",
          "- Direct measurements and the noise gate are reused from the run 099 cache; `x`, `x8` and the library columns were "
          "computed here."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ verify

def stage_verify():
    m, M99 = io.read_json(HERE / "metrics.json"), io.read_json(R099 / "metrics.json")
    d = pd.read_csv(HERE / "predictions.csv", keep_default_na=False)
    y = d.med_class.to_numpy(str)
    classes = list(m["classes_scored"])
    out = {"check1_passed": m["checks"]["1_pipeline_reproduction"]["passed"],
           "coverage_36922_every_model": all(v == N_COHORT for v in m["coverage"].values())
           and all(int((d[k] != "").sum()) == N_COHORT for k in ORDER),
           "stored_models_equal_run099": all(m["scores"][k] == M99["scores"][k] for k in STORED),
           "predictions_csv_gives_metrics_json": all(round(100 * macro(y, d[k].to_numpy(str), classes), 2)
                                                     == m["scores"][k]["macro_f1"] for k in ORDER),
           "report_matches_metrics_json": (HERE / "REPORT.md").read_text(encoding="utf-8") == report_text(m)}
    io.write_json(WORK / "verify.json", out)
    log("verify", out)
    need(all(out.values()), out)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    WORK.mkdir(exist_ok=True)
    {"hashes": stage_hashes, "features": stage_features, "check1": stage_check1, "score": stage_score,
     "verify": stage_verify}[sys.argv[1]]()
