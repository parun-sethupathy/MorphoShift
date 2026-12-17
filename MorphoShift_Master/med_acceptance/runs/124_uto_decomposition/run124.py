"""Run 124: post-hoc decomposition of the run 123 Utö regression (see AMENDMENT.md). Third use of SYKE Utö 2021.

  run124.py hashes           baseline snapshot and hashes of the run 122 / 123 files used
  run124.py check1 A0|A4     check 1: the fit path as one fold reproduces the run 121 seed-42 fold-0 predictions
  run124.py fit L1|L2|I1     full-data fit on all 36,983 pool crops (models go to work/, not tracked by git)
  run124.py score            L1o offsets, Utö predictions, predictions.csv, metrics.json, REPORT.md
  run124.py verify           done-when checks

Run with: prelock/.venv/Scripts/python.exe -I -B run124.py <stage> [name]. Earlier runs are read only.
"""

import os
import sys
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"  # joblib children; -I ignores it for this process, -B covers it
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = RUNS.parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from morphoshift import arms, data, io, models, offsets  # noqa: E402

R121, R122, R123 = (RUNS / n for n in ("121_sprint_protocol", "122_v3_freeze", "123_uto2021_v3"))
WORK = HERE / "work"
LOGFILE = HERE / "run_log.txt"
BRIEF = "20261211-0610-stage13-decomp.md"
# the brief and the files handoff.ps1 writes beside it (its log, pid and session id)
SIDECARS = {BRIEF + s for s in ("", ".log", ".pid", ".session")}
EMPTY = np.array([], dtype=int)
N_COHORT = 36922
LABEL = ("**Post-hoc diagnostic and the third use of SYKE Utö 2021.** It was designed after run 123's result was seen, adopts "
         "nothing, changes no frozen model, and Utö cannot confirm any choice it suggests.")
ARMS = {"A0": {"n_jobs": 4}, "A4": {"n_jobs": 4, "outer_bags": 16, "interactions": 10}}
FULL = {"L1": "A0", "L2": "A4"}
NEW = ("L1", "L2", "L1o", "I1")
STORED = {"L0": "LIB_R4_v2", "L3": "V3_no_offsets", "L4": "V3", "I0": "IMG092", "I2": "IMG092_A6"}
ORDER = ("L0", "L1", "L2", "L3", "L4", "L1o", "I0", "I1", "I2")
SHOW = {"L0": "LIB-R4 v2 (42 days)", "L1": "A0 (55 days)", "L2": "A0+A4", "L3": "A0+A4+A6 (v3 without offsets)",
        "L4": "v3 (A0+A4+A6+A5)", "L1o": "A0+A5", "I0": "IMG092 (42 days)", "I1": "IMG092 (55 days)", "I2": "IMG092+A6"}
STEPS = [("L1", "L0", "refit on 55 days"), ("L2", "L1", "A4"), ("L3", "L2", "A6"), ("L4", "L3", "A5"),
         ("L1o", "L1", "A5 without A4 or A6"), ("I1", "I0", "image head: refit on 55 days"), ("I2", "I1", "image head: A6")]
TOTALS = [("L4", "L0", "1_V3_minus_LIB_R4_v2"), ("I2", "I0", "3_IMG092_A6_minus_IMG092")]


def log(*a):
    io.log(*a, file=LOGFILE)


def need(ok, msg):
    if not ok:
        raise SystemExit("BLOCKED: " + str(msg))


def r122():
    return models.load_module("run122_for124", R122 / "run.py")  # S, make_bundle, predict_v3, load_estimator, npz


def r123():
    m = models.load_module("run123_for124", R123 / "run123.py")
    m.WORK, m.LOGFILE = WORK, LOGFILE  # its hash stage writes here; features are still read from run 123
    return m


def setup():
    R = r122()
    r105 = models.load_run105(HERE, WORK)
    models.copy_g8_inputs(WORK)
    D = R.S.inputs()
    data.assert_no_reserved(D.roi, D.reserved)
    assert getattr(D, "x_head", None) is None  # single-view x everywhere in this run
    return R, r105, D


def walk_files():
    for base, _, files in os.walk(PROJECT):
        for f in files:
            yield Path(base) / f


# ------------------------------------------------------------------ hashes

def stage_hashes():
    base = WORK / "baseline.txt"
    if not base.exists():
        io.write_json(base, {"time": time.time(), "pyc": sorted(str(p) for p in walk_files() if p.suffix == ".pyc")})
    r123().stage_hashes()  # run 108 / 122 frozen files and inputs, image head, estimators, library, Utö archive
    used = [R123 / "AMENDMENT.md", R123 / "run123.py", R123 / "predictions.csv", R123 / "metrics.json",
            R122 / "work" / "est_full.npz", *sorted((R123 / "work" / "features").glob("chunk_*.npz")),
            *(R121 / "work" / "cache" / f"{n}_42_{k}.npz" for n in ("A0", "A4", "a5_A0") for k in range(5))]
    io.write_json(WORK / "inputs_sha256.json", {p.relative_to(PROJECT).as_posix(): io.sha256(p) for p in used})
    r105 = models.load_run105(HERE, WORK)
    models.copy_g8_inputs(WORK)
    assert r105.WORK == WORK
    # the run 123 outputs must be the ones its own score stage wrote
    need(io.read_json(R123 / "work" / "verify.json")["predictions_csv_gives_metrics_json"], "run 123 verify")
    log("hashes done:", len(used), "further inputs recorded")


# ------------------------------------------------------------------ check 1

def stage_check1(arm):
    R, r105, D = setup()
    fold = R.S.fold_sets(42)
    a, b = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
    arms.assert_fold_isolation(a, b, D.days, D.roi)
    E = R.cached_estimates(D, 42, 0, a, b)
    ref = arms.load_fold(R.CACHE / f"{arm}_42_0.npz")
    cap = {}
    log("check 1", arm, "fitting on seed-42 folds != 0")
    res = arms.run_arm_fold("A0", D, a, b, E, r105, log, ebm_params=dict(ARMS[arm]), noise_proba=True, capture=cap)
    c, n = res["clean"], res["noise03"]
    out = {"arm": arm, "n_rows": int(len(b)), "n_noise_rows": int(len(n["rows"])),
           "rows_equal": bool(np.array_equal(c["rows"], ref["rows"]) and np.array_equal(n["rows"], ref["rows_n"])),
           "pred_differences": int((c["pred"].astype(str) != ref["pred"].astype(str)).sum()),
           "noise03_pred_differences": int((n["pred"].astype(str) != ref["pred_n"].astype(str)).sum()),
           "max_abs_proba_diff": float(np.abs(c["proba"] - ref["proba"]).max())}
    # the bundle path used to score Utö must give the same numbers as the fold code
    bundle = R.make_bundle(D, r105, cap, np.zeros(len(D.classes)))
    pred_b, proba_b = R.predict_v3(bundle, E["assess"], D.rec[b, 16:23], D.qc[b], D.lib[b], D.x[b])
    out["bundle_path_pred_differences"] = int((pred_b != ref["pred"].astype(str)).sum())
    out["bundle_path_max_abs_proba_diff"] = float(np.abs(proba_b - c["proba"]).max())
    if arm == "A0":  # L1o's offset source is this same fit
        z = R.npz(R.CACHE / "a5_A0_42_0.npz")
        out["max_abs_diff_from_a5_proba_base"] = float(np.abs(c["proba"] - z["proba_base"]).max())
    out["passed"] = bool(out["rows_equal"] and not (out["pred_differences"] or out["noise03_pred_differences"]
                                                    or out["bundle_path_pred_differences"]))
    io.write_json(WORK / f"check1_{arm}.json", out)
    log("check 1", out)
    need(out["passed"], f"check 1 {arm} differs: {out}")


# ------------------------------------------------------------------ full fits

def stage_fit(name):
    import joblib  # noqa: F401  (R.dump uses it)

    for arm in ARMS:
        need(io.read_json(WORK / f"check1_{arm}.json")["passed"], f"check 1 {arm} has not passed")
    R, r105, D = setup()
    n = len(D.y)
    a = np.arange(n)
    t0 = time.time()
    if name == "I1":
        cap = {}
        img = arms.run_image_fold("IMG092", D, a, EMPTY, capture=cap)
        c092 = io.read_json(RUNS / "092_full_training" / "config.json")
        assert img["aug_views"] == len(D.aug_rows) == c092["augmented"] and cap["rows_fitted"] == n + img["aug_views"]
        R.dump(WORK / "I1.joblib", {"model": cap["model"], "classes": list(D.classes)})
        info = {"rows_fitted": cap["rows_fitted"], "aug_views": img["aug_views"],
                "iterations": int(cap["model"][-1].n_iter_[0])}
    else:
        z = R.npz(R122 / "work" / "est_full.npz")
        assert z["roi"].astype(str).tolist() == D.roi.tolist()
        cap = {}
        res = arms.run_arm_fold("A0", D, a, EMPTY, {"fit": z["fit"], "assess": np.zeros((0, 16))}, r105, log,
                                ebm_params=dict(ARMS[FULL[name]]), capture=cap)
        m, lay = cap["model"], cap["lay"]
        v = r105.violations(m, lay)
        assert int((v == 1).sum()) == 0 and len(cap["Xf"]) == n
        bundle = R.make_bundle(D, r105, cap, np.zeros(len(D.classes)))
        bundle.update(ebm_params=ARMS[FULL[name]], feature_use="x (single view) for estimators and residual")
        R.dump(WORK / f"{name}.joblib", bundle)
        info = {"rows_fitted": n, "n_terms": res["n_terms"], "n_pairs": res["n_pairs"], "outer_bags": int(m.outer_bags),
                "interactions": int(m.interactions), "non_monotone_declared_curves": int((v == 1).sum())}
    info["seconds"] = round(time.time() - t0, 1)
    io.write_json(WORK / f"fit_{name}.json", info)
    log("fit", name, info)


# ------------------------------------------------------------------ score

def offsets_l1(R, D):
    fold = R.S.fold_sets(42)
    P, seen = np.full((len(D.y), len(D.classes)), np.nan), np.zeros(len(D.y), int)
    for k in range(5):
        c = R.npz(R.CACHE / f"a5_A0_42_{k}.npz")
        assert np.array_equal(c["rows"], np.flatnonzero(fold == k))
        P[c["rows"]] = c["proba_base"]
        seen[c["rows"]] += 1
    assert (seen == 1).all() and np.isfinite(P).all()
    return offsets.coordinate_ascent(offsets.logp_from_proba(P), D.y, D.classes)


def stage_score():
    import joblib

    R, r105, D = setup()
    S3 = r123()
    inputs = io.read_json(WORK / "inputs_sha256.json")
    bad = [k for k, v in inputs.items() if io.sha256(PROJECT / k) != v]
    need(not bad, f"inputs changed: {bad}")

    off, before, after = offsets_l1(R, D)

    p = S3.cohort()
    members = p.member.to_numpy(str)
    fe, f99 = S3.load_features(members), S3.front099(members)
    need(not fe["failed"].any(), "library failures")
    L23, qc, direct = fe["L"][:, :-1], fe["L"][:, -1], f99["direct"]
    r94 = arms.r094()
    ens = [R.load_estimator(R122 / f"v3_estimator_seed{s}.pt", "cuda") for s in r94.SEEDS]  # hash checked
    est16 = np.mean([r94.project(m, fe["x"], "cuda") for m in ens], axis=0)

    pred = {}
    # bundles written by stage fit of this run (trusted, local)
    b1, b2 = (joblib.load(WORK / f"{n}.joblib") for n in ("L1", "L2"))
    b3 = joblib.load(R122 / "v3_bundle.joblib")  # hash checked
    classes15 = [str(c) for c in b3["classes"]]
    for name, b in (("L1", b1), ("L2", b2)):
        need(list(b["classes"]) == classes15 and b["library_columns"] == list(b3["library_columns"])
             and b["schema_23"] == b3["schema_23"], f"{name} layout differs from v3")
        pred[name] = R.predict_v3(b, est16, direct, qc, L23, fe["x"])[0].astype(str)
    pred["L1o"] = R.predict_v3({**b1, "offsets": off}, est16, direct, qc, L23, fe["x"])[0].astype(str)
    head = joblib.load(WORK / "I1.joblib")["model"]
    need([str(c) for c in head.classes_] == classes15, "I1 class order")
    pred["I1"] = head.predict(fe["x"]).astype(str)

    # the same code must give run 123's v3 columns from run 123's features (same input path)
    v3_again = R.predict_v3(b3, est16, direct, qc, L23, fe["x8"])
    q = pd.read_csv(R123 / "predictions.csv", keep_default_na=False)
    need(q.member.tolist() == members.tolist(), "run 123 prediction order")
    v3_diff = int((v3_again[0].astype(str) != q.V3.to_numpy(str)).sum())
    need(v3_diff == 0, f"input path does not reproduce run 123 v3: {v3_diff} differences")
    for name, col in STORED.items():
        pred[name] = q[col].to_numpy(str)

    y = p.med_class.to_numpy(str)
    groups = p["bin"].to_numpy(str)
    M3 = io.read_json(R123 / "metrics.json")
    classes = list(M3["classes_scored"])
    sc = {k: S3.basic_scores(y, pred[k], classes, classes15) for k in ORDER}
    for name, col in STORED.items():
        need(sc[name] == {k: v for k, v in M3["scores"][col].items() if k != "calibration"}, f"{name} differs from run 123")

    boot = S3.r099().bootstrap_diff
    ob = {k: v.astype(object) for k, v in pred.items()}
    yo = y.astype(object)
    cmp = {f"{a}_minus_{b}": {"change": what, **S3.compare(boot, yo, ob[a], ob[b], groups, classes),
                              "predictions_changed": int((pred[a] != pred[b]).sum())} for a, b, what in STEPS}
    totals = {}
    for a, b, key in TOTALS:
        got = S3.compare(boot, yo, ob[a], ob[b], groups, classes)
        need(got == {k: M3["comparisons"][key][k] for k in got}, f"{a}-{b} differs from run 123: {got}")
        totals[f"{a}_minus_{b}"] = got

    metrics = {
        "run": "124_uto_decomposition", "status": "post hoc; third use of SYKE Utö 2021; nothing adopted",
        "n_scored": int(len(p)), "bins": int(len(set(groups))), "classes_scored": M3["classes_scored"],
        "coverage": {k: int(np.isin(pred[k], classes15).sum()) for k in ORDER},
        "models": {k: SHOW[k] for k in ORDER}, "run123_column": STORED,
        "scores": sc, "steps": cmp, "totals_equal_to_run123": totals,
        "bootstrap": {"draws": 2000, "seed": 42, "group": "ifcb_bin"},
        "fits": {n: io.read_json(WORK / f"fit_{n}.json") for n in ("L1", "L2", "I1")},
        "L1o_offsets": {"values": dict(zip(D.classes, off.round(1).tolist())), "oof_macro_f1_before": before,
                        "oof_macro_f1_after_in_sample_for_offsets": after},
        "v3_offsets": dict(zip(classes15, np.asarray(b3["offsets"], float).round(1).tolist())),
        "checks": {"1_reproduction": {a: io.read_json(WORK / f"check1_{a}.json") for a in ARMS},
                   "2_hashes": io.read_json(WORK / "hashes.json"), "2_further_inputs_recorded": len(inputs),
                   "input_path_differences_from_run123_v3": v3_diff, "stored_columns_equal_run123_metrics": True},
    }
    io.write_json(HERE / "metrics.json", metrics)
    pd.DataFrame({"member": p.member, "folder": p.folder, "bin": p["bin"], "med_class": y,
                  **{k: pred[k] for k in ORDER}}).to_csv(HERE / "predictions.csv", index=False)
    (HERE / "REPORT.md").write_text(report_text(io.read_json(HERE / "metrics.json")), encoding="utf-8")
    log("scored", {k: sc[k]["macro_f1"] for k in ORDER})
    for k, v in cmp.items():
        log(k, v)


# ------------------------------------------------------------------ report

def report_text(m):
    sc, steps, classes = m["scores"], m["steps"], list(m["classes_scored"])
    name = lambda k: k.replace("_minus_", " − ")  # noqa: E731
    iv = lambda v: f"{v['diff_pp']:+.2f} ({v['lo_pp']:+.2f} to {v['hi_pp']:+.2f})"  # noqa: E731
    side = lambda v: "below 0" if v["hi_pp"] < 0 else "above 0" if v["lo_pp"] > 0 else "includes 0"  # noqa: E731
    t = m["totals_equal_to_run123"]
    L = ["# Run 124: decomposing the Utö 2021 cross-site regression", "", LABEL, "",
         f"Cohort: {m['n_scored']:,} crops in {m['bins']} IFCB bins, {len(classes)} Med classes (as run 123). Nothing was fitted "
         "or tuned on Utö. A prediction outside the 4 classes counts as wrong.", "",
         "## Steps (macro-F1, points; bin-paired bootstrap, 2,000 draws, seed 42)", "",
         "| Step | Change | Difference (95% interval) | Interval | Fixes | Breaks | Predictions changed |",
         "|---|---|---|---|---|---|---|"]
    for k, v in steps.items():
        L.append(f"| {name(k)} | {v['change']} | {iv(v)} | {side(v)} | {v['fixes']:,} | {v['breaks']:,} | "
                 f"{v['predictions_changed']:,} |")
    L += ["", "Fixes and breaks count crops, so they can point the other way from macro-F1."]
    chain = ("L1_minus_L0", "L2_minus_L1", "L3_minus_L2", "L4_minus_L3")
    parts = ", ".join(f"{steps[k]['diff_pp']:+.2f}" for k in chain)
    L += ["", f"The library-model chain L1−L0 to L4−L3 ({parts}) adds up, "
          f"apart from rounding, to run 123's v3 − LIB-R4 v2 of {iv(t['L4_minus_L0'])}. The image chain "
          f"({steps['I1_minus_I0']['diff_pp']:+.2f}, {steps['I2_minus_I1']['diff_pp']:+.2f}) adds up to run 123's IMG092+A6 − "
          f"IMG092 of {iv(t['I2_minus_I0'])}. L1o − L1 is a side branch and is not part of the chain.", ""]
    for word, label in (("below 0", "lies below 0"), ("above 0", "lies above 0"), ("includes 0", "includes 0")):
        ks = [name(k) + f" ({v['change']})" for k, v in steps.items() if side(v) == word]
        L.append(f"- Interval {label}: " + ("; ".join(ks) if ks else "no step") + ".")
    L += ["", "## Scores", "",
          "| Column | Model | Macro-F1 (4 classes) | Accuracy | Outside the 4 classes |", "|---|---|---|---|---|"]
    for k in ORDER:
        s = sc[k]
        L.append(f"| {k} | {m['models'][k]} | {s['macro_f1']:.2f} | {s['accuracy']:.2f} | "
                 f"{s['predicted_outside_mapped_classes_pct']:.2f}% |")
    L += ["", f"{', '.join(m['run123_column'])} are the stored run 123 predictions; the others were fitted here.", "",
          "## Per-class F1", "",
          "| Class | Crops | " + " | ".join(ORDER) + " |", "|---|---|" + "---|" * len(ORDER)]
    for c in classes:
        L.append(f"| {c} | {m['classes_scored'][c]:,} | " + " | ".join(f"{sc[k]['per_class'][c]['f1']:.2f}" for k in ORDER) + " |")
    o = m["L1o_offsets"]
    L += ["", "## Offsets", "",
          f"L1o's offsets come from coordinate ascent on the run 121 seed-42 out-of-fold A0 probabilities (Med macro-F1 "
          f"{o['oof_macro_f1_before']:.2f} to {o['oof_macro_f1_after_in_sample_for_offsets']:.2f}, the second figure in-sample "
          "for the offsets).", "", "| Class | L1o | v3 |", "|---|---|---|"]
    L += [f"| {k} | {v:+.1f} | {m['v3_offsets'][k]:+.1f} |" for k, v in o["values"].items()]
    c = m["checks"]
    a0, a4 = c["1_reproduction"]["A0"], c["1_reproduction"]["A4"]
    f, h = m["fits"], c["2_hashes"]
    L += ["", "## Checks", "",
          f"1. **Reproduction: {'passed' if a0['passed'] and a4['passed'] else 'FAILED'}.** Seed-42 fold 0 ({a0['n_rows']:,} "
          f"crops): A0 differs from the run 121 cache in {a0['pred_differences']} clean and {a0['noise03_pred_differences']} "
          f"noise03 predictions (largest probability difference {a0['max_abs_proba_diff']:.1e}), A4 in {a4['pred_differences']} "
          f"and {a4['noise03_pred_differences']} ({a4['max_abs_proba_diff']:.1e}). The bundle path used on Utö gives "
          f"{a0['bundle_path_pred_differences']} and {a4['bundle_path_pred_differences']} differences.",
          f"2. **Hashes: passed.** Run 108 ({h['run108']['checked']} files) and run 122 ({h['run122']['checked']} files) "
          f"recompute, with the run 123 stage's other hash checks; {c['2_further_inputs_recorded']} further input files were "
          "hashed before fitting and recomputed before scoring.",
          "3. **Isolation:** only run 124 files were written.",
          f"- **Input path:** v3 recomputed here differs from run 123's column in {c['input_path_differences_from_run123_v3']} "
          "predictions; the stored columns and both totals equal run 123's `metrics.json`.",
          "- **Coverage:** " + ", ".join(f"{k} {v:,}" for k, v in m["coverage"].items()) + ".",
          f"- **Fits:** L1 {f['L1']['n_terms']} terms ({f['L1']['n_pairs']} pairs), L2 {f['L2']['n_terms']} terms "
          f"({f['L2']['n_pairs']} pairs), both on {f['L1']['rows_fitted']:,} crops; I1 on {f['I1']['rows_fitted']:,} rows, "
          f"{f['I1']['aug_views']:,} of them augmented views.", "",
          "## Limits", "",
          "- Post hoc, third use of this data. No decision rule, nothing adopted; a change suggested here needs its own "
          "pre-registered evaluation on unused data.",
          "- The steps are one ordering. A component's effect can differ in another order (compare L4 − L3 with L1o − L1).",
          "- Seven intervals, with no correction for multiple comparisons. They resample IFCB bins and do not cover site or "
          "year variation, or refit variation.",
          "- \"Refit on 55 days\" bundles the added days with the other differences between the run 108 / 092 fits and the "
          "run 122 code path (including the estimators used).",
          "- I1 uses the cached single-view run 044 augmentation features; I2 used 8-view features of the same augmented crops, "
          "so I2 − I1 is A6 as applied in run 122, augmentation views included.",
          "- Four classes from one site and instrument."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ verify

def stage_verify():
    S3 = r123()
    m, M3 = io.read_json(HERE / "metrics.json"), io.read_json(R123 / "metrics.json")
    d = pd.read_csv(HERE / "predictions.csv", keep_default_na=False)
    y = d.med_class.to_numpy(str)
    classes = list(m["classes_scored"])
    base = io.read_json(WORK / "baseline.txt")
    changed, pyc = [], []
    for p in walk_files():
        if p.suffix == ".pyc":
            pyc.append(str(p))
        try:
            newer = p.stat().st_mtime > base["time"]
        except OSError:
            continue
        if newer and HERE not in p.parents and p.name not in SIDECARS and ".git" not in p.parts:
            changed.append(p.relative_to(PROJECT).as_posix())
    out = {"check1_exact": all(m["checks"]["1_reproduction"][a]["passed"] for a in ARMS),
           "coverage_36922_every_new_column": all(m["coverage"][k] == N_COHORT and int((d[k] != "").sum()) == N_COHORT
                                                  for k in NEW),
           "stored_columns_equal_run123": all(
               m["scores"][k] == {n: v for n, v in M3["scores"][c].items() if n != "calibration"} for k, c in STORED.items()),
           "predictions_csv_gives_metrics_json": all(round(100 * S3.macro(y, d[k].to_numpy(str), classes), 2)
                                                     == m["scores"][k]["macro_f1"] for k in ORDER),
           "report_matches_metrics_json": (HERE / "REPORT.md").read_text(encoding="utf-8") == report_text(m),
           "files_changed_outside_run124_and_brief": changed,
           "new_pyc_files": sorted(set(pyc) - set(base["pyc"]))}
    io.write_json(WORK / "verify.json", out)
    log("verify", out)
    need(all(v is True or v == [] for v in out.values()), out)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    {"hashes": stage_hashes, "check1": stage_check1, "fit": stage_fit, "score": stage_score,
     "verify": stage_verify}[sys.argv[1]](*sys.argv[2:])
