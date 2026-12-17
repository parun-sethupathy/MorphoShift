"""Run 106: glass-box combination without smoothing (G1 + G4 + G8). See AMENDMENT.md (6 December 2026).

  run.py setup     copy run 105's G8 inputs into work/ (byte-identical, run 105 untouched)
  run.py gate      baseline refit; stops unless CV macro-F1 91.44 +/- 0.02 and noise03 drop 1.62 +/- 0.02
  run.py combo     the one declared configuration (combo_ns), resumable per fold
  run.py report    decision rule, metrics.json, REPORT.md

Run 105 run.py is imported read-only (run with -B); its WORK, MODELS and HERE globals are redirected here.
Only run 094 training crops are loaded. Every joblib load is of a model this run wrote into work/models/.
"""

import hashlib
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
R105 = RUNS / "105_glass_box_ablation"
WORK = HERE / "work"
MODELS = WORK / "models"
BASE_F1, BASE_DROP = 91.44, 1.62
G8_INPUTS = ("equiv_clean.npz", "equiv_noise03.npz", "g8_corr.json")
TAG = "combo_ns"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r105 = load("r105_106", R105 / "run.py")
r105.HERE, r105.WORK, r105.MODELS = HERE, WORK, MODELS  # every read/write of r105 functions now lands in this run
log, jread, jwrite, f1 = r105.log, r105.jread, r105.jwrite, r105.f1


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stage_setup():
    out = {}
    for n in G8_INPUTS:
        src, dst = R105 / "work" / n, WORK / n
        if not dst.exists():
            shutil.copyfile(src, dst)
        assert sha(src) == sha(dst), n
        out[n] = sha(dst)
    jwrite(WORK / "setup.json", {"copied_from_run105": out})
    log("setup", out)


def stage_gate(D):
    o = r105.run_config(D, "base", r105.CONFIGS["base"])
    res = r105.collect(D, "base")[0]["clean"]
    ref = np.empty(len(D.y), dtype=object)
    for k in range(len(D.F)):
        with np.load(R105 / "work" / f"fold_base_{k}.npz", allow_pickle=False) as z:
            ref[z["rows"]] = z["clean"]
    g = {"cv_macro_f1": o["cv_macro_f1"], "expected": BASE_F1, "noise03_drop": o["noise03_drop"],
         "expected_drop": BASE_DROP, "agreement_run105_base": float((res == ref).mean()),
         "passed": bool(abs(o["cv_macro_f1"] - BASE_F1) <= .02 and abs(o["noise03_drop"] - BASE_DROP) <= .02)}
    jwrite(WORK / "gate.json", g)
    log("gate", g)
    if not g["passed"]:
        raise SystemExit("GATE FAILED: baseline not reproduced")


def stage_combo(D):
    assert jread(WORK / "gate.json")["passed"]
    sw = r105.swaps(D)
    assert len(sw) == 1, sw
    r105.run_config(D, TAG, r105.spec({}, allowed=True, swap=True, mono=True), D.candidates())


def decide(D):
    o, b = jread(WORK / f"cfg_{TAG}.json"), jread(WORK / "cfg_base.json")
    nsw = len(r105.swaps(D))
    better = {"fewer_terms": bool(o["n_terms"] < b["n_terms"]),
              "smoother": bool(o["roughness_native"] <= .7 * b["roughness_native"]
                               and o["roughness_grid"] <= .7 * b["roughness_grid"]),
              "fewer_non_monotonic_declared_curves": bool(o["declared_curves_non_monotonic"] < b["declared_curves_non_monotonic"]),
              "fewer_estimated_inputs": bool(nsw > 0), "estimated_inputs": 16 - nsw}
    rule = {"within_0.5": bool(o["cv_macro_f1"] >= b["cv_macro_f1"] - .5),
            "noise_drop_not_worse": bool(o["noise03_drop"] <= b["noise03_drop"]),
            "more_readable": bool(any(better[k] for k in ("fewer_terms", "smoother", "fewer_non_monotonic_declared_curves",
                                                          "fewer_estimated_inputs"))),
            "readability": better}
    passed = bool(rule["within_0.5"] and rule["noise_drop_not_worse"] and rule["more_readable"])
    return o, b, rule, passed


def stage_report(D):
    o, b, rule, passed = decide(D)
    r5 = jread(R105 / "work" / "cfg_combo.json")
    keys = ("cv_macro_f1", "accuracy", "noise03_macro_f1", "noise03_drop", "mean_residual_share", "n_terms",
            "median_terms_90pct", "roughness_native", "roughness_grid", "declared_curves_non_monotonic")
    m = {"run": "106_glass_box_combo_nosmooth", "date": "2026-12-06", "status": "post hoc, exploratory",
         "gate": jread(WORK / "gate.json"), "setup": jread(WORK / "setup.json"),
         "configuration": {"tag": TAG, "items": ["G1", "G4", "G8"], "g3_smoothing": False},
         "baseline": {k: b[k] for k in keys}, "combo_ns": o,
         "run105_combo_reference": {k: r5[k] for k in keys},
         "decision_rule": rule, "passes_rule": passed,
         "outcome": "passes the rule, provisional (post hoc; freeze needs the user's decision)" if passed
         else "fails the rule; LIB-R4 stays the model of record",
         "development_scored": False, "reserved_accessed": False}
    jwrite(HERE / "metrics.json", m)
    g, d = o["gain_vs_base"], o["drop_change_vs_base"]

    def row(name, x):
        return (f"| {name} | {x['cv_macro_f1']:.2f} | {x['accuracy']:.2f} | {x['noise03_drop']:.2f} | "
                f"{x['mean_residual_share']:.4f} | {x['n_terms']:.0f} | {x['median_terms_90pct']:.0f} | "
                f"{x['roughness_native']:.2f} / {x['roughness_grid']:.2f} | {x['declared_curves_non_monotonic']} |")

    pcs = "\n".join(f"| {c} | {b['per_class_f1'][c]:.2f} | {o['per_class_f1'][c]:.2f} | "
                    f"{o['per_class_f1'][c] - b['per_class_f1'][c]:+.2f} |" for c in b["per_class_f1"])
    fails = [k for k in ("within_0.5", "noise_drop_not_worse", "more_readable") if not rule[k]]
    verdict = ("**Passes the decision rule, provisionally.** The configuration was chosen after seeing run 105's results on "
               "the same folds, so this pass carries selection optimism. No freeze was made; freezing needs the user's "
               "decision." if passed else
               f"**Fails the decision rule** ({', '.join(fails)}). LIB-R4 stays the model of record.")
    text = f"""# Run 106: glass-box combination without smoothing (G1 + G4 + G8)

Date: 6 December 2026. Status: post hoc, exploratory. Amendment: `AMENDMENT.md` (written before any number).

## Outcome
{verdict}

## Gate
Fresh baseline refit: CV macro-F1 {m['gate']['cv_macro_f1']:.2f} (expected 91.44), noise03 drop {m['gate']['noise03_drop']:.2f}
(expected 1.62), prediction agreement with run 105's baseline {m['gate']['agreement_run105_base']:.4f}. Passed: {m['gate']['passed']}.

## Results (27,385 training crops, 42 days, GroupKFold(5))
| Model | Macro-F1 | Accuracy | noise03 drop | Residual share | Terms | Terms for 90% | Roughness native / grid | Non-monotonic declared curves |
|---|---|---|---|---|---|---|---|---|
{row('Baseline LIB-R4', b)}
{row('G1 + G4 + G8 (this run)', o)}
{row('Run 105 combination (with G3 s3)', r5)}

Change from baseline: {g['diff_pp']:+.2f} macro-F1, 95% day-clustered bootstrap interval [{g['lo_pp']:+.2f}, {g['hi_pp']:+.2f}];
per-fold changes {g['per_fold_pp']}. Change in noise03 drop: {json.dumps(d)}.

## Decision rule
- Within 0.5 macro-F1 of the baseline: {rule['within_0.5']}
- noise03 drop no worse than the baseline's: {rule['noise_drop_not_worse']}
- Readability better: {rule['more_readable']} (fewer terms {rule['readability']['fewer_terms']}, smoother {rule['readability']['smoother']},
  fewer non-monotonic declared curves {rule['readability']['fewer_non_monotonic_declared_curves']},
  estimated inputs {rule['readability']['estimated_inputs']} of 16)

## Per-class F1
| Class | Baseline | This run | Change |
|---|---|---|---|
{pcs}

## Caveats
- Post hoc: G3 was dropped because run 105 showed it raised the noise03 drop, on these same folds. Treat any pass as a
  hypothesis for held-out data, not a confirmed result.
- noise03 perturbs the measurement library and the swapped-in measurement only; Swin features, estimates and the 7 direct
  inputs stay clean, so the drop is not a whole-pipeline noise drop.
- The decision step and the shape library are glass-box; the Swin-T estimator and the residual are not. The residual
  share above is the opaque part's mean share of each decision.
- No development, reserved, external or SYKE crop was read.
"""
    (HERE / "REPORT.md").write_text(text, encoding="utf-8")
    log("report", "passes" if passed else "fails", rule)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    stage = sys.argv[1]
    if stage == "setup":
        stage_setup()
    else:
        D = r105.Data()
        {"gate": stage_gate, "combo": stage_combo, "report": stage_report}[stage](D)
