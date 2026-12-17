"""Run 127 E2: random-forest baselines. Protocol: AMENDMENT.md section E2.

  run_e2.py rf <name> <seed>   name R1 (FeaturesV2), R2 (FeaturesV4), R3 (A0 input matrix), seeds 42 and 44; R4 (R1 under a
                               random stratified split), seed 42 only -> work/e2_<name>_<seed>.npz
  run_e2.py report             metrics_e2.json and REPORT_E2.md

Run with: prelock/.venv/Scripts/python.exe -I -B run_e2.py <stage>. Run 121 files are read only; no reserved row is kept.
"""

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
from morphoshift import arms, data, io, metrics, models  # noqa: E402

R121 = data.RUNS / "121_sprint_protocol"
WORK = HERE / "work"
LOGFILE = HERE / "run_log_e2.txt"
# ROIname and roi_number identify the crop; IFCB_category and Class_vector are the label.
DROP = ("ROIname", "IFCB_category", "Class_vector", "roi_number")
RUNS_E2 = {"R1": (42, 44), "R2": (42, 44), "R3": (42, 44), "R4": (42,)}
TABLE = {"R1": "FeaturesV2", "R2": "FeaturesV4", "R4": "FeaturesV2"}


def log(*a):
    io.log(*a, file=LOGFILE)


# ------------------------------------------------------------------ helpers

def join_features(chunks, rois, labels):
    """Feature rows of `rois`, in that order, keyed by ROIname (runs 020 and 097). `chunks` is an iterable of table
    pieces; rows of other ROIs are discarded as each piece is read. Every ROI must have exactly one row whose
    IFCB_category equals its label. Returns (matrix with NaN for non-finite values, column names)."""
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


def fill_train_median(X_fit, X_pred):
    """Missing values take the training-fold median (0 where a training column is wholly missing)."""
    X_fit, X_pred = np.where(np.isfinite(X_fit), X_fit, np.nan), np.where(np.isfinite(X_pred), X_pred, np.nan)
    med = np.array([np.median(c[~np.isnan(c)]) if (~np.isnan(c)).any() else 0.0 for c in X_fit.T])
    return np.where(np.isnan(X_fit), med, X_fit), np.where(np.isnan(X_pred), med, X_pred)


def balanced_accuracy(y, p, classes):
    return 100 * float(np.mean([(p[y == c] == c).mean() for c in classes]))


def reading(comparisons):
    """Amendment E2 reading rule for v3.2 - R1: both seeds' lower bounds above 0, else no difference shown, or a loss."""
    if all(c["lo"] > 0 for c in comparisons):
        return "beats"
    if all(c["hi"] < 0 for c in comparisons):
        return "loss"
    return "no difference shown"


# ------------------------------------------------------------------ data

def sprint():
    return models.load_module("run121_127e2", R121 / "run.py")  # read only: inputs, fold_sets


def feature_table(D, version):
    with zipfile.ZipFile(data.DATA_ROOT / f"{version}.zip") as z, z.open(f"{version}.csv") as handle:
        return join_features(pd.read_csv(handle, chunksize=20000), D.roi, D.y)


def cpath(name, seed):
    return WORK / f"e2_{name}_{seed}.npz"


def stage_rf(name, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold
    assert seed in RUNS_E2[name], (name, seed)
    path = cpath(name, seed)
    if path.exists():
        log(name, seed, "cached")
        return
    S = sprint()
    D = S.inputs()
    data.assert_no_reserved(D.roi, D.reserved)
    n = len(D.y)
    if name == "R4":
        fold = np.full(n, -1)
        for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), D.y)):
            fold[b] = k
    else:
        fold = S.fold_sets(seed)
    if name == "R3":
        work = WORK / "e2_r105"
        work.mkdir(parents=True, exist_ok=True)
        models.copy_g8_inputs(work)
        r105 = models.load_run105(work, work)
        X = names = None
    else:
        X, names = feature_table(D, TABLE[name])
    pred = np.full(n, "", dtype=object)
    proba = np.full((n, len(D.classes)), np.nan, np.float32)
    n_missing, t_all = 0, time.time()
    for k in range(5):
        t0 = time.time()
        a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        if name == "R3":
            arms.assert_fold_isolation(a, b, D.days, D.roi)
            assert (S.CACHE / f"est_{seed}_{k}.npz").exists(), "cached estimates are reused, never refitted"
            Xf, views, lay = arms.fold_matrices("A0", D, a, b, S.get_estimates(D, seed, k, a, b), r105)
            rows, Xb = views["clean"]
            assert np.array_equal(rows, b)
            names = lay["names"]
        else:
            if name != "R4":
                arms.assert_fold_isolation(a, b, D.days, D.roi)
            Xf, Xb = X[a], X[b]
        n_missing += int((~np.isfinite(Xb)).sum())
        Xf, Xb = fill_train_median(Xf, Xb)
        m = RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=4, random_state=seed).fit(Xf, D.y[a])
        assert list(m.classes_) == D.classes
        p = m.predict_proba(Xb)
        del m
        pred[b], proba[b] = np.array(D.classes)[p.argmax(1)], p
        log(f"{name} seed {seed} fold {k}: macro-F1 {metrics.macro_f1(D.y[b], pred[b], D.classes):.2f} ({time.time() - t0:.0f}s)")
    assert (pred != "").all() and np.isfinite(proba).all()
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, rows=np.arange(n), roi=D.roi, fold=fold, pred=pred.astype(str), proba=proba,
                        feature_names=np.array(names, dtype=str), n_missing_assessment_values=n_missing)
    tmp.replace(path)
    log(f"{name} seed {seed}: pooled macro-F1 {metrics.macro_f1(D.y, pred.astype(str), D.classes):.4f} ({time.time() - t_all:.0f}s)")


# ------------------------------------------------------------------ report

def cached_ours(S, D, seed, prefix):
    """Pooled out-of-fold predictions of run 121 (`a8` = v3, `a10` = v3.2)."""
    fold = S.fold_sets(seed)
    pred = np.full(len(D.y), "", dtype=object)
    for k in range(5):
        with np.load(S.CACHE / f"{prefix}_{seed}_{k}.npz", allow_pickle=False) as z:
            rows = z["rows"]
            assert np.array_equal(rows, np.flatnonzero(fold == k))
            pred[rows] = z["pred"].astype(str)
    assert (pred != "").all()
    return pred.astype(str)


def stage_report():
    S = sprint()
    D = S.inputs()
    y, classes = D.y, D.classes
    on_record = io.read_json(R121 / "metrics_a10.json")["seeds"]
    P, info = {}, {}
    for name, seeds in RUNS_E2.items():
        for seed in seeds:
            if not cpath(name, seed).exists():
                if name == "R3":
                    continue
                raise SystemExit(f"missing {cpath(name, seed).name}: run `rf {name} {seed}` first")
            with np.load(cpath(name, seed), allow_pickle=False) as z:
                assert z["roi"].tolist() == D.roi.tolist()
                P[name, seed] = z["pred"].astype(str)
                info.setdefault(name, {"n_features": int(len(z["feature_names"])), "feature_names": z["feature_names"].tolist(),
                                       "n_missing_assessment_values": {}})
                info[name]["n_missing_assessment_values"][str(seed)] = int(z["n_missing_assessment_values"])
    for seed in (42, 44):
        for prefix, label in (("a8", "v3"), ("a10", "v3.2")):
            P[label, seed] = cached_ours(S, D, seed, prefix)
            ref = on_record[str(seed)]["A8" if label == "v3" else "A10"]["macro_f1"]
            assert abs(metrics.macro_f1(y, P[label, seed], classes) - ref) < 1e-9, (label, seed)
    scores = {f"{m} seed {s}": {"macro_f1": metrics.macro_f1(y, p, classes), "accuracy": metrics.accuracy(y, p),
                                "balanced_accuracy": balanced_accuracy(y, p, classes),
                                "per_class_f1": dict(zip(classes, map(float, metrics.per_class_f1(y, p, classes))))}
              for (m, s), p in P.items()}
    plan = [("v3", "R1", s) for s in (42, 44)] + [("v3.2", "R1", s) for s in (42, 44)]
    plan += [("v3", "R3", s) for s in (42, 44) if ("R3", s) in P] + [("R4", "R1", 42)]
    comparisons = [{"comparison": f"{new} - {ref}", "fold_seed": s,  # the bootstrap's own "seed" is 42 for every row
                    **metrics.paired_bootstrap(y, P[ref, s], P[new, s], D.days, classes, 2000, 42)} for new, ref, s in plan]
    verdict = reading([c for c in comparisons if c["comparison"] == "v3.2 - R1"])
    out = {"n_crops": int(len(y)), "n_days": int(len(set(D.days))), "n_classes": len(classes),
           "forest": {"n_estimators": 500, "max_features": "sqrt", "n_jobs": 4, "random_state": "the seed", "class_weight": None},
           "bootstrap": {"n_boot": 2000, "seed": 42, "block": "day group"}, "dropped_columns": list(DROP), "models": info,
           "scores": scores, "comparisons": comparisons, "reading_v3_2_minus_R1": verdict,
           "R3_run": all(("R3", s) in P for s in (42, 44))}
    io.write_json(HERE / "metrics_e2.json", out)
    (HERE / "REPORT_E2.md").write_text(report_text(out), encoding="utf-8")
    log("report written; v3.2 - R1:", verdict)


def report_text(m):
    sentence = {"beats": "**Our model beats a random forest on the dataset's features** (v3.2 - R1: both seeds' lower bounds are above 0).",
                "loss": "**v3.2 loses to a random forest on the dataset's features** (both seeds' upper bounds are below 0).",
                "no difference shown": "**No difference shown** between v3.2 and a random forest on the dataset's features "
                                       "(the two seeds' lower bounds are not both above 0)."}[m["reading_v3_2_minus_R1"]]
    desc = {"R1": "random forest on FeaturesV2, day-grouped folds", "R2": "random forest on FeaturesV4, day-grouped folds",
            "R3": "random forest on the A0 input matrix, day-grouped folds",
            "R4": "R1 under a **random stratified 5-fold split** (days ignored)", "v3": "v3 (run 121 A8, cached)",
            "v3.2": "v3.2 (run 121 A10, cached)"}
    L = ["# Run 127 E2: random-forest baselines", "", sentence, "",
         f"Pooled out-of-fold scores on the Med pool ({m['n_crops']:,} crops, {m['n_days']} day groups, {m['n_classes']} classes). "
         "Forests: 500 trees, `max_features=\"sqrt\"`, no class weights, no tuning, `random_state` = seed. Missing values take the "
         "training-fold median.", "", "## Scores", "", "| Model | What it is | Seed | Macro-F1 | Accuracy | Balanced accuracy |",
         "|---|---|---|---|---|---|"]
    for key, v in sorted(m["scores"].items()):
        name, seed = key.split(" seed ")
        L.append(f"| {name} | {desc[name]} | {seed} | {v['macro_f1']:.4f} | {v['accuracy']:.4f} | {v['balanced_accuracy']:.4f} |")
    L += ["", "## Comparisons", "", "Macro-F1 difference in points, paired by crop; 95% day-block bootstrap interval "
          f"({m['bootstrap']['n_boot']:,} draws, seed {m['bootstrap']['seed']}).", "",
          "| Comparison | Fold seed | Difference | 95% interval | Fixes | Breaks |", "|---|---|---|---|---|---|"]
    for c in m["comparisons"]:
        L.append(f"| {c['comparison']} | {c['fold_seed']} | {c['diff_pp']:+.4f} | {c['lo']:+.4f} to {c['hi']:+.4f} | {c['fixes']:,} | {c['breaks']:,} |")
    L += ["", "**R4 - R1 is only the inflation from a random split.** The R4 score is not comparable like for like with any "
          "day-grouped score in this table.", "", "## Per-class F1", "",
          "| Class | " + " | ".join(sorted(m["scores"])) + " |", "|---|" + "---|" * len(m["scores"])]
    for c in next(iter(m["scores"].values()))["per_class_f1"]:
        L.append(f"| {c} | " + " | ".join(f"{m['scores'][k]['per_class_f1'][c]:.2f}" for k in sorted(m["scores"])) + " |")
    L += ["", "## Inputs", ""]
    for name, v in sorted(m["models"].items()):
        L.append(f"- {name}: {v['n_features']} columns; missing assessment values by seed: "
                 + ", ".join(f"{s}: {n:,}" for s, n in sorted(v["n_missing_assessment_values"].items())) + ".")
    L += [f"- Dropped from FeaturesV2 and FeaturesV4: {', '.join('`' + c + '`' for c in m['dropped_columns'])} "
          "(crop identifiers, and the label as a string and as a number).",
          "- Crops are matched to feature rows by `ROIname` (runs 020 and 097). Every pool crop has exactly one row."]
    if m["R3_run"]:
        n = m["models"]["R3"]["feature_names"]
        resid = sum(x.startswith("residual_") for x in n)
        L += [f"- R3 reads the whole matrix the A0 EBM head reads (`arms.fold_matrices(\"A0\", ...)`, cached estimates): {len(n)} "
              f"columns, of which {len(n) - resid} are measurements or concept estimates and {resid} are residual components of the "
              "image features. As in A0, the fitting rows carry recorded concept values and the assessed rows carry estimates. "
              "The amendment calls these inputs \"the library measurements the EBM head sees\"; the residual components are included "
              "because the head sees them. It is A0, so it has no 8-view averaging (A6), unlike v3.",
              "- v3 - R3 is therefore not a pure head swap: v3 also differs in its EBM settings (A4), view averaging (A6) and "
              "offsets (A5)."]
    else:
        L.append("- R3 was not run.")
    L += ["", "## Limits", "", "- v3 and v3.2 were selected by cross-validation on these folds; the forests were not tuned.",
          "- Seed 44 changes the fold assignment and the forest's random state.", "- No multiplicity correction. No reserved row was kept."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "rf":
        stage_rf(sys.argv[2], int(sys.argv[3]))
    elif st == "report":
        stage_report()
    else:
        raise SystemExit("unknown stage " + st)
