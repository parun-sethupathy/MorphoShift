"""Run 127 E3: v3.2 across sites, on cohorts already used (test reused). Protocol: AMENDMENT.md section E3.

  run_e3.py check    v3 from the run 122 bundle must reproduce the recorded v3 predictions of runs 123 and 125 exactly;
                     its probabilities before the offsets -> work/e3_proba_<cohort>.npz
  run_e3.py score    v3.2 and v3.2 without offsets -> work/e3_pred_<cohort>.csv, metrics_e3.json
  run_e3.py report   REPORT_E3.md (recomputes metrics_e3.json from work/e3_pred_<cohort>.csv first)

Run with: prelock/.venv/Scripts/python.exe -I -B run_e3.py <stage>. Nothing is fitted; no image is decoded (features are
the caches of runs 099, 123 and 125). Runs 099 to 126 are read only.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from morphoshift import arms, data, io, models  # noqa: E402

R123 = data.RUNS / "123_uto2021_v3"
R125 = data.RUNS / "125_syke2025_fresh"
R126 = data.RUNS / "126_v3_2_freeze"
WORK = HERE / "work"
LOGFILE = HERE / "run_log_e3.txt"
LABEL = "test reused"
BIN_ID = re.compile(r"^D(\d{8})T\d{6}_(IFCB\d+)$")
COHORTS = {"uto2021": {"name": "SYKE Utö 2021 (run 123 cohort)", "use": "fourth use", "dir": R123, "no_offsets": "V3_no_offsets"},
           "syke2025": {"name": "SYKE-plankton_IFCB_2025 (run 125 cohort)", "use": "second use", "dir": R125, "no_offsets": "V3_1"}}
SHOW = {"V3": "v3 (recorded)", "V3_2": "v3.2", "V3_2_no_offsets": "v3.2 without offsets (diagnostic)", "IMG092": "IMG092 (recorded)"}


def log(*a):
    io.log(*a, file=LOGFILE)


def day_unit(bin_id):
    """Batch of the per-day adaptation: the sampling date in the IFCB bin id, for each instrument separately."""
    m = BIN_ID.match(str(bin_id))
    if not m:
        raise ValueError(f"not an IFCB bin id: {bin_id!r}")
    return f"{m.group(2)}_{m.group(1)}"


def run_module(n):
    return models.load_module(f"run{n}_127e3", {123: R123 / "run123.py", 125: R125 / "run125.py", 126: R126 / "run.py"}[n])


# ------------------------------------------------------------------ cohorts (cached features and recorded predictions)

def load_cohort(key):
    """(recorded predictions, features) in the same member order. `direct` for Utö is the run 099 front-end cache."""
    recorded = pd.read_csv(COHORTS[key]["dir"] / "predictions.csv", keep_default_na=False, dtype=str)
    if key == "uto2021":
        R = run_module(123)
        p = R.cohort()
        members = p.member.to_numpy(str)
        fe = R.load_features(members)
        fe["direct"] = R.front099(members)["direct"]
        assert not fe["failed"].any()
    else:
        R = run_module(125)
        m = R.read_members()
        fe = R.load_features(m.member.to_numpy(str), R.FEAT)
        ok = ~fe["failed"]
        fe = {k: v[ok] for k, v in fe.items()}
        members = m.member.to_numpy(str)[ok]
    assert recorded.member.tolist() == members.tolist(), "recorded predictions and cached features are not in the same order"
    return recorded, fe


def ppath(key):
    return WORK / f"e3_proba_{key}.npz"


# ------------------------------------------------------------------ check

def stage_check():
    WORK.mkdir(exist_ok=True)
    Z = run_module(126)
    hashes = {"run122": Z.verify_r122(), "run126": Z.verify_frozen()}
    assert not hashes["run126"]["mismatches"], hashes["run126"]
    R122 = models.load_module("run122_127e3", Z.R122_DIR / "run.py")  # read only: predict_v3, load_estimator
    import joblib
    b = joblib.load(R122.BUNDLE)  # run 122 file, hash verified just above
    r = arms.r094()
    ens = [R122.load_estimator(R122.estimator_path(s), "cuda") for s in r.SEEDS]  # cuda, as in runs 123 and 125
    out = {"hashes": hashes, "cohorts": {}}
    for key, c in COHORTS.items():
        recorded, fe = load_cohort(key)
        est16 = np.mean([r.project(m, fe["x"], "cuda") for m in ens], axis=0)
        pred, proba = R122.predict_v3(b, est16, fe["direct"], fe["L"][:, -1], fe["L"][:, :-1], fe["x8"])
        base = np.array(b["classes"])[proba.argmax(1)]
        res = {"n": int(len(recorded)),
               "v3_differences": int((pred.astype(str) != recorded.V3.to_numpy(str)).sum()),
               "v3_without_offsets_differences": int((base.astype(str) != recorded[c["no_offsets"]].to_numpy(str)).sum())}
        out["cohorts"][key] = res
        log("check", key, res)
        if res["v3_differences"] or res["v3_without_offsets_differences"]:
            io.write_json(WORK / "e3_check.json", {**out, "passed": False})
            raise SystemExit(f"BLOCKED: v3 does not reproduce the recorded predictions on {key}: {res}")
        tmp = ppath(key).with_name(ppath(key).stem + ".partial.npz")
        np.savez_compressed(tmp, member=recorded.member.to_numpy(str), proba_base=proba, classes=np.array(b["classes"], dtype=str))
        tmp.replace(ppath(key))
    out["passed"] = True
    io.write_json(WORK / "e3_check.json", out)
    log("check passed: 0 differences from the recorded v3 predictions")


# ------------------------------------------------------------------ score

def stage_score():
    assert io.read_json(WORK / "e3_check.json")["passed"], "check first"
    Z = run_module(126)
    assert not Z.verify_frozen()["mismatches"]
    post = io.read_json(Z.POST)
    zero = {**post, "offsets": [0.0] * len(post["classes"])}
    for key in COHORTS:
        recorded = pd.read_csv(COHORTS[key]["dir"] / "predictions.csv", keep_default_na=False, dtype=str)
        with np.load(ppath(key), allow_pickle=False) as z:
            assert z["member"].tolist() == recorded.member.tolist() and z["classes"].tolist() == post["classes"]
            proba = z["proba_base"]
        days = np.array([day_unit(v) for v in recorded["bin"]])
        out = recorded[["member", "bin", "med_class", "V3", "IMG092"]].copy()
        out["day_unit"] = days
        out["V3_2"] = Z.predict_v3_2(post, proba, days)[0]
        out["V3_2_no_offsets"] = Z.predict_v3_2(zero, proba, days)[0]
        out.to_csv(WORK / f"e3_pred_{key}.csv", index=False)
        log(key, len(out), "crops,", len(set(days)), "day batches; v3.2 differs from v3 on", int((out.V3_2 != out.V3).sum()))
    write_metrics()


def evaluate(key, R):
    """Scores of one cohort as in runs 123 and 125 (R = run 125 module: macro, compare = run 099 bin bootstrap, verdict)."""
    d = pd.read_csv(WORK / f"e3_pred_{key}.csv", keep_default_na=False, dtype=str)
    ref = io.read_json(COHORTS[key]["dir"] / "metrics.json")
    classes = list(ref["classes_scored"])
    s = d[d.med_class.isin(classes)]
    y, groups = s.med_class.to_numpy(str), s["bin"].to_numpy(str)
    P = {k: s[k].to_numpy(str) for k in SHOW}
    scores = {k: {"macro_f1": round(100 * R.macro(y, p, classes), 2), "accuracy": round(100 * float((y == p).mean()), 2),
                  "balanced_accuracy": round(100 * float(np.mean([(p[y == c] == c).mean() for c in classes])), 2),
                  "per_class_f1": {c: round(100 * R.f1_of(y, p, c), 2) for c in classes},
                  "predicted_outside_scored_classes_pct": round(100 * float((~np.isin(p, classes)).mean()), 2)}
              for k, p in P.items()}
    for k in ("V3", "IMG092"):
        assert scores[k]["macro_f1"] == ref["scores"][k]["macro_f1"], (key, k, "differs from the run's metrics.json")

    def cmp(a, b):
        r = R.compare(y, P[a], P[b], groups, classes)
        diffs = {c: R.f1_of(y, P[a], c) - R.f1_of(y, P[b], c) for c in classes}
        r.update({"a": a, "b": b, "per_class_f1_diff_pp": {c: round(100 * v, 2) for c, v in diffs.items()},
                  "verdict": R.verdict("superiority", r["lo_pp"], r["hi_pp"], list(diffs.values()))})
        return r

    comparisons = [cmp("V3_2", "V3")] + ([cmp("V3_2", "IMG092")] if key == "syke2025" else [])
    sizes = d.day_unit.value_counts()
    return {"cohort": COHORTS[key]["name"], "label": LABEL, "use": COHORTS[key]["use"], "n_predicted": int(len(d)),
            "n_scored": int(len(s)), "bins": int(s["bin"].nunique()), "crops_by_class": {c: int((y == c).sum()) for c in classes},
            "day_batches": {"n": int(len(sizes)), "median_crops": float(sizes.median()), "min_crops": int(sizes.min()),
                            "max_crops": int(sizes.max()), "single_crop": int((sizes == 1).sum())},
            "v3_2_changes_from_v3": int((d.V3_2 != d.V3).sum()), "scores": scores, "comparisons": comparisons,
            "diagnostic_no_offsets_minus_v3": cmp("V3_2_no_offsets", "V3")}


def write_metrics():
    R = run_module(125)
    R.comparison_code_check()  # the run 099 bootstrap must give run 099's stored values
    out = {"label": LABEL, "check": io.read_json(WORK / "e3_check.json"),
           "bootstrap": {"method": "run 099 bin-paired bootstrap", "draws": 2000, "seed": 42, "group": "ifcb_bin"},
           "cohorts": {key: evaluate(key, R) for key in COHORTS}}
    io.write_json(HERE / "metrics_e3.json", out)
    return out


def stage_report():
    write_metrics()
    (HERE / "REPORT_E3.md").write_text(report_text(io.read_json(HERE / "metrics_e3.json")), encoding="utf-8")
    log("report written")


def report_text(m):
    iv = lambda v: f"{v['diff_pp']:+.2f} ({v['lo_pp']:+.2f} to {v['hi_pp']:+.2f})"  # noqa: E731
    L = ["# Run 127 E3: v3.2 across sites (test reused)", "",
         "**Test reused.** Both cohorts had been scored before: Utö 2021 for the fourth time, the SYKE 2025 cohort for the second. "
         "This is a secondary analysis. No decision about v3 or v3.2 follows from it, and nothing was fitted, tuned or calibrated.",
         "", "v3.2 is the run 126 frozen layer on the run 122 v3 model. The per-day adaptation runs on each instrument's sampling "
         "date (from the bin id). v3 and IMG092 are the recorded predictions of runs 123 and 125.", ""]
    for key, c in m["cohorts"].items():
        b = c["day_batches"]
        L += [f"## {c['cohort']}: {c['label']} ({c['use']})", "",
              f"{c['n_predicted']:,} crops predicted, {c['n_scored']:,} scored in {len(c['crops_by_class'])} classes, {c['bins']} IFCB "
              f"bins. Day batches: {b['n']} (median {b['median_crops']:g} crops, {b['min_crops']} to {b['max_crops']}; "
              f"{b['single_crop']} with one crop). v3.2 changes {c['v3_2_changes_from_v3']:,} v3 predictions.", "",
              "| Model (test reused) | Macro-F1 | Accuracy | Balanced accuracy | Outside the scored classes |", "|---|---|---|---|---|"]
        for k, s in c["scores"].items():
            L.append(f"| {SHOW[k]} | {s['macro_f1']:.2f} | {s['accuracy']:.2f} | {s['balanced_accuracy']:.2f} | "
                     f"{s['predicted_outside_scored_classes_pct']:.2f}% |")
        L += ["", "| Class | Crops | " + " | ".join(SHOW[k] + " F1" for k in c["scores"]) + " |", "|---|---|" + "---|" * len(c["scores"])]
        for cl, n in c["crops_by_class"].items():
            L.append(f"| {cl} | {n:,} | " + " | ".join(f"{s['per_class_f1'][cl]:.2f}" for s in c["scores"].values()) + " |")
        L += ["", "| Comparison (test reused) | Difference (95% interval) | Classes up / down | Fixes | Breaks | Verdict |",
              "|---|---|---|---|---|---|"]
        for v, note in [(v, "") for v in c["comparisons"]] + [(c["diagnostic_no_offsets_minus_v3"], " (diagnostic)")]:
            d = list(v["per_class_f1_diff_pp"].values())
            L.append(f"| {SHOW[v['a']].replace(' (diagnostic)', '')} − {SHOW[v['b']]}{note} | {iv(v)} | {sum(x > 0 for x in d)} / "
                     f"{sum(x < 0 for x in d)} | {v['fixes']:,} | {v['breaks']:,} | {v['verdict']} |")
        L.append("")
    n = m["check"]["cohorts"]
    L += ["## How to read this", "",
          "- Intervals: run 099 bin-paired bootstrap, 2,000 draws, seed 42. Better or worse needs the interval to exclude 0 and the "
          "per-class F1 difference to have that sign in at least 75% of the scored classes (rounded up); otherwise a one-sided "
          "interval is \"inconclusive\". The sign rule comes from run 125 and is applied to both cohorts here.",
          "- The diagnostic without offsets is there only because runs 124 and 125 found that the effect of the Med offsets depends "
          "on the site.", "",
          "## Checks", "",
          "- v3 recomputed from the run 122 bundle differs from the recorded predictions on "
          + ", ".join(f"{v['v3_differences']} of {v['n']:,} crops ({k}; without offsets {v['v3_without_offsets_differences']})"
                      for k, v in n.items()) + ".",
          "- Run 122 and run 126 hashes recompute; the bootstrap code reproduces run 099's stored comparison.", "",
          "## Limits", "",
          "- Test reused: the intervals do not account for the earlier looks at these cohorts, and there is no multiplicity correction.",
          "- The day batches hold only the cohort's crops, which were chosen by their true labels (mapped folders), not a day's "
          "whole sample. The EM prior is therefore estimated on a filtered mix, and a deployment batch would differ.",
          "- The frozen layer shrinks each day's prior towards the Med training mix with strength alpha = 200, so a day with few "
          "crops (most SYKE 2025 batches) gets almost no site adaptation and keeps the Med prior.",
          "- Few classes from one group's Baltic IFCB data, with taxonomy mappings made for runs 099 and 125."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    {"check": stage_check, "score": stage_score, "report": stage_report}[sys.argv[1]]()
