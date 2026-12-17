"""Run 132: single pre-specified reuse of the sealed test for v3.2 (see AMENDMENT.md, committed d62dcd7).

  run132.py hashes     check every frozen.json (runs 108, 122, 126) and the source archive
  run132.py features   x, x8 (GPU), direct measurements, library columns for the 11,223 sealed crops (run 125 front end)
  run132.py check1     IMG092 from the new features against the stored run 097 IMG092 predictions (>= 99.5%), x vs run 097 cache
  run132.py score      the frozen models once; predictions.csv, metrics.json, REPORT.md (refuses if metrics.json exists)

Run with: prelock/.venv/Scripts/python.exe -I -B run132.py <stage>. Nothing is fitted.
"""

import glob
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = RUNS.parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from morphoshift import io, metrics, models  # noqa: E402

R097 = RUNS / "097_reserved_test"
ARCHIVE = PROJECT / "MedPlanktonSet" / "IFCB_images.zip"
WORK = HERE / "work"
FEAT = WORK / "features"
LOGFILE = HERE / "run_log.txt"
LABEL = "single pre-specified reuse of the sealed test; the design of v3.2 followed the run 097 result"
FROZEN = [RUNS / "108_lib_r4_v2_freeze" / "frozen.json", RUNS / "122_v3_freeze" / "frozen.json",
          RUNS / "126_v3_2_freeze" / "frozen.json"]
SHOW = {"V3_2": "v3.2", "V3": "v3", "IMG092_A6": "Image head + 8 views (IMG092+A6)", "LIB_R4_v2": "LIB-R4 v2",
        "LIB_R4": "LIB-R4 (run 097, stored)", "IMG090": "Image-only twin IMG090 (run 097, stored)",
        "IMG092": "Image head IMG092 (run 097, stored)", "REF044": "Earlier concept model (run 097, stored)"}
PAIRS = [("V3_2", "LIB_R4"), ("V3_2", "IMG090"), ("V3_2", "IMG092"), ("V3_2", "IMG092_A6"), ("V3_2", "V3"), ("V3_2", "LIB_R4_v2")]


def log(*a):
    io.log(*a, file=LOGFILE)


def need(ok, msg):
    if not ok:
        raise SystemExit("BLOCKED: " + str(msg))


def r125():
    R = models.load_module("run125_for132", RUNS / "125_syke2025_fresh" / "run125.py")
    R.log, R.LOGFILE = log, LOGFILE  # never write into the run 125 folder
    return R


def cohort():
    """Sealed crops in the run 097 order, with archive members and station-day units."""
    stored = pd.read_csv(R097 / "reserved_predictions.csv", dtype=str, keep_default_na=False)
    split = pd.read_csv(RUNS / "007_day_group_baseline" / "split_manifest.csv", dtype=str, keep_default_na=False)
    role_col = [c for c in split.columns if (split[c] == "reserved_test").any()]
    need(len(role_col) == 1, "split manifest role column")
    sealed = set(split.loc[split[role_col[0]] == "reserved_test", "ROI"])
    need(len(stored) == 11223 and set(stored.ROI) == sealed, "stored run 097 rows differ from the sealed partition")
    man = pd.read_csv(RUNS / "004_image_manifest.csv", usecols=["ROI", "archive_path"], dtype=str).set_index("ROI")
    stored["member"] = man.loc[stored.ROI, "archive_path"].to_numpy(str)
    return stored


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage_hashes():
    bad, n = [], 0
    for fj in FROZEN:
        files = json.load(open(fj, encoding="utf-8"))["files"]
        for rel, h in files.items():
            n += 1
            if sha(PROJECT / rel) != h:
                bad.append(rel)
    log(f"hashes: {n} frozen files checked, {len(bad)} mismatches", bad[:5])
    need(not bad, f"frozen files changed: {bad}")
    io.write_json(WORK / "hashes.json", {"checked": n, "mismatches": bad, "archive_sha256": sha(ARCHIVE)})


def stage_features():
    need((WORK / "hashes.json").exists(), "run hashes first")
    c = cohort()
    r125().extract(ARCHIVE, c.member.tolist(), FEAT)


def features():
    c = cohort()
    fe = r125().load_features(c.member.tolist(), FEAT)
    return c, fe


def stage_check1():
    import joblib
    c, fe = features()
    nfail = int(fe["failed"].sum())
    need(nfail <= 0.005 * len(c), f"{nfail} failed crops (> 0.5%)")
    ok = ~fe["failed"]
    img92 = joblib.load(RUNS / "092_full_training" / "image_only.joblib")
    p = img92.predict(fe["x"][ok]).astype(str)
    agree = float((p == c.IMG092.to_numpy(str)[ok]).mean())
    cache = {}
    for f in sorted(glob.glob(str(R097 / "reserved" / "front_*.npz"))):
        with np.load(f, allow_pickle=False) as z:
            for r, v in zip(z["ROI"].astype(str), z["x"]):
                cache[r] = v
    idx = [i for i, r in enumerate(c.ROI) if r in cache and ok[i]]
    diff = float(np.max(np.abs(fe["x"][idx] - np.stack([cache[c.ROI.iloc[i]] for i in idx])))) if idx else None
    res = {"crops": len(c), "failed": nfail, "img092_agreement": round(agree, 5), "x_compared": len(idx),
           "x_max_abs_diff": diff, "passed": agree >= 0.995}
    io.write_json(WORK / "check1.json", res)
    log("check1", res)
    need(res["passed"], "IMG092 agreement below 99.5%")


def macro_ci(y, p, days, classes, n_boot=2000, seed=42):
    y, p, days = map(np.asarray, (y, p, days))
    ud, inv = np.unique(days, return_inverse=True)
    cnt = np.stack([np.stack(metrics._counts(y[inv == d], p[inv == d], classes)) for d in range(len(ud))])
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud))
        s = np.einsum("d,dtk->tk", w, cnt)
        out[i] = 100 * metrics._f1(*s).mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def brier(proba, y_idx):
    oh = np.zeros_like(proba)
    oh[np.arange(len(y_idx)), y_idx] = 1
    return float(((proba - oh) ** 2).sum(1).mean())


def stage_score():
    need(io.read_json(WORK / "check1.json")["passed"], "check1 has not passed")
    need(not (HERE / "metrics.json").exists(), "metrics.json exists: run 132 was already scored (AMENDMENT section 8)")
    c, fe = features()
    ok = ~fe["failed"]
    c, fe = c[ok].reset_index(drop=True), {k: v[ok] for k, v in fe.items()}
    R = r125()
    pred, proba, order, classes = R.predict_all(fe)
    Z = models.load_module("run126_for132", RUNS / "126_v3_2_freeze" / "run.py")
    need(not Z.verify_frozen()["mismatches"], "run 126 frozen files")
    post = io.read_json(Z.POST)
    need(list(post["classes"]) == list(classes), "v3.2 class order")
    days = c.day_group.to_numpy(str)
    pred["V3_2"], proba["V3_2"] = Z.predict_v3_2(post, proba["V3_1"], days)
    pred["V3_2"] = pred["V3_2"].astype(str)
    order["V3_2"] = classes
    for k in ("LIB_R4", "IMG090", "IMG092", "REF044"):
        pred[k] = c[k].to_numpy(str)
    y = c["class"].to_numpy(str)
    stored = io.read_json(R097 / "reserved_metrics.json")
    out = c[["ROI", "day_group", "class"]].copy()
    for k in SHOW:
        out[k] = pred[k]
    out.to_csv(HERE / "predictions.csv", index=False)
    scores = {}
    for k in SHOW:
        lo, hi = macro_ci(y, pred[k], days, classes)
        s = {"name": SHOW[k], "macro_f1": round(metrics.macro_f1(y, pred[k], classes), 2), "ci": [round(lo, 2), round(hi, 2)],
             "accuracy": round(metrics.accuracy(y, pred[k]), 2),
             "per_class_f1": dict(zip(classes, np.round(metrics.per_class_f1(y, pred[k], classes), 2).tolist()))}
        if k in proba:
            o = list(order[k])
            yi = np.array([o.index(v) for v in y])
            P = np.asarray(proba[k], float)
            s["ece"] = round(metrics.ece(P, yi), 4)
            s["brier"] = round(brier(P, yi), 4)
        scores[k] = s
    pairs = {}
    for a, b in PAIRS:
        r = metrics.paired_bootstrap(y, pred[b], pred[a], days, classes)
        pairs[f"{a}_minus_{b}"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}
    cls = list(classes)
    cm = np.zeros((len(cls), len(cls)), int)
    for t, p in zip(y, pred["V3_2"]):
        cm[cls.index(t), cls.index(p)] += 1
    m = {"label": LABEL, "n_crops": int(len(c)), "station_days": int(len(set(days))), "classes": cls,
         "stored_run097_check": {k: scores[k]["macro_f1"] for k in ("LIB_R4", "IMG090", "IMG092", "REF044")} | {
                                 "run097_metrics_file": {k: v for k, v in stored.items() if not isinstance(v, (dict, list))}},
         "prediction": {"band": [89.0, 90.5], "point": 89.7, "flag_above": 91.5},
         "scores": scores, "pairs": pairs, "confusion_v3_2": cm.tolist(),
         "v3_2_differs_from_v3": int((pred["V3_2"] != pred["V3"]).sum())}
    io.write_json(HERE / "metrics.json", m)
    log("scored", {k: scores[k]["macro_f1"] for k in scores})


if __name__ == "__main__":
    {"hashes": stage_hashes, "features": stage_features, "check1": stage_check1, "score": stage_score}[sys.argv[1]]()
