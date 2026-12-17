"""Run 118: Phase F freeze. See AMENDMENT.md (8 December 2026).

  run.py fit      code-path check against run 108, F2 head and residual, F2 estimators, F2 twin, in-sample sanity
  run.py freeze   re-verify earlier frozen files, frozen.json, SCORING_ENTRIES.md
Run 115's run.py is imported read-only (-B); it reads run 115's view features, library caches and cross-fitted F2
estimates. Every joblib/torch file loaded here was written by this run or is a frozen project file (trusted, local).
"""
import hashlib
import importlib.util
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = RUNS.parents[2]
R108, R115 = RUNS / "108_lib_r4_v2_freeze", RUNS / "115_phase_f2_augmentation"
TV = ("clean", "noise_tr", "blur_tr")
_s = importlib.util.spec_from_file_location("r115_118", R115 / "run.py")
r115 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(r115)


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(HERE / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def setup():
    S = r115.setup()            # Data, candidates, layout; run 115 WORK stays the read-only source of views and estimates
    S["log"] = log
    S["r105"].HERE = HERE
    D = S["D"]
    D.F = [(np.arange(len(D.y)), np.arange(len(D.y)))]  # one all-rows fold, as run 108
    return S


def fit_head(S, Xf, y, w):
    D, lay, r105 = S["D"], S["lay"], S["r105"]
    names, g = lay["names"], lay["group"]
    n = len(names)
    params = {"feature_names": names, "interactions": 3,
              "exclude": [(i, j) for i, j in combinations(range(n), 2) if {g[names[i]], g[names[j]]} not in r105.ALLOWED]}
    m = clone(D.d["ref_ebm"]).set_params(**params)
    m.fit(Xf, y, sample_weight=w)
    r105.monotonize(m, lay)
    r105.check_binning(m, Xf)
    return m


def structure(S, m):
    lay, r105 = S["lay"], S["r105"]
    g, names = lay["group"], lay["names"]
    pairs = [t for t in m.term_features_ if len(t) == 2]
    v = r105.violations(m, lay)
    return {"n_terms": len(m.term_features_), "pairs": [m.term_names_[i] for i, t in enumerate(m.term_features_) if len(t) == 2],
            "pairs_allowed": all({g[names[t[0]]], g[names[t[1]]]} in r105.ALLOWED for t in pairs),
            "declared_curves_non_monotonic": int((v == 1).sum()), "declared_curves_present": int((v >= 0).sum())}


def macro(S, y, p):
    return round(float(S["r105"].f1(y, p, S["D"].classes)), 2)


def cv_pred(tag):
    S = r115.setup()
    z = np.load(R115 / "work" / f"pred_{tag}_clean.npz")["proba"]
    return np.asarray(S["D"].classes)[z.argmax(1)]


def stage_fit():
    S = setup()
    D, lay, r105 = S["D"], S["lay"], S["r105"]
    checks = {}
    # 1. code-path check: clean rows, run 094 estimates -> must reproduce run 108
    b108 = joblib.load(R108 / "models.joblib")  # run 108 frozen bundle (hash-checked in freeze)
    Vb = r115.make_views("base", ["clean"])
    Xf, y, w, ctx = r115.build_fit(Vb, ("clean",), 0)
    same = {"ridge_coef": bool(np.array_equal(ctx["reg"].coef_, b108["ridge"].coef_)),
            "pca_components": bool(np.array_equal(ctx["pca"].components_, b108["pca"].components_)),
            "library_fill_median": bool(np.array_equal(ctx["med"], b108["library_fill_median"])),
            "swap_fill_median": bool(ctx["fill"] == b108["swap"]["FeretDiameter"]["fill_median"])}
    m = fit_head(S, Xf, y, w)
    Xa = r115.build_assess(Vb, "clean", 0, ctx)
    same["prediction_agreement_with_run108"] = float(np.mean(np.asarray(m.predict(Xa)) == np.asarray(b108["LIB_R4_v2"].predict(Xa))))
    same["in_sample_macro_f1_estimate_view"] = macro(S, D.y, np.asarray(m.predict(Xa), dtype=str))
    checks["code_path_vs_run108"] = same
    log("code-path check vs run 108", same)
    assert all(v is True for k, v in same.items() if k in ("ridge_coef", "pca_components", "library_fill_median", "swap_fill_median"))
    assert same["prediction_agreement_with_run108"] == 1.0
    del m
    # 2. F2 head and residual on all rows (clean, noise, blur), cross-fitted run 115 F2 estimates
    t = time.time()
    V = r115.make_views("f2", list(TV))
    Xf, y, w, ctx = r115.build_fit(V, TV, 0)
    m = fit_head(S, Xf, y, w)
    st = structure(S, m)
    assert st["n_terms"] == 53 and st["pairs_allowed"] and st["declared_curves_non_monotonic"] == 0, st
    Xa = r115.build_assess(V, "clean", 0, ctx)
    p = np.asarray(m.predict(Xa), dtype=str)
    checks["f2_head"] = {**st, "rows": int(len(y)), "seconds": round(time.time() - t, 1),
                         "in_sample_macro_f1_clean_crossfitted_estimates": macro(S, D.y, p),
                         "agreement_with_run115_cv_predictions": round(float(np.mean(p == cv_pred("f2"))), 4)}
    log("F2 head", checks["f2_head"])
    (orig_j, (qc, sign, _)), = lay["swap"].items()
    bundle = {"LIB_R4_v2": m, "ridge": ctx["reg"], "pca": ctx["pca"], "names": lay["names"], "library_columns": list(D.lnames),
              "library_fill_median": ctx["med"],
              "swap": {D.schema[orig_j]: {"measurement": qc, "sign": sign, "fill_median": ctx["fill"]}},
              "kept_input_columns": [D.schema[j] for j in lay["keep"]], "schema_23": list(D.schema[:23]),
              "monotone_pairs": [list(map(str, q)) for q in r105.MONO], "allowed_group_pairs": [sorted(q) for q in r105.ALLOWED],
              "groups": {k: v for k, v in lay["group"].items() if v}, "training_rows": list(TV), "model": "F2 (run 115 configuration)"}
    for k in ("LIB_R4_v2", "ridge", "pca", "names", "library_columns", "library_fill_median", "swap", "kept_input_columns", "schema_23"):
        assert k in bundle and k in b108
    tmp = HERE / "f2_bundle.joblib.partial"
    joblib.dump(bundle, tmp, compress=3)
    os.replace(tmp, HERE / "f2_bundle.joblib")
    # 3. F2 estimators on all crops, three views, run 044 projection format
    r094, ev = D.pilots.r094, S["r105"].ev
    x = np.concatenate([r115.view_x(D, v) for v in TV])
    tgt = np.tile(D.d["rec"][:, :16], (len(TV), 1))
    est_t = {}
    for seed in r094.SEEDS:
        path = HERE / f"f2_estimator_seed{seed}.pt"
        t = time.time()
        mod = r094.fit_projection(x, tgt, seed, "wide", r094.DEVICE, 40)
        tmpp = HERE / f"f2_estimator_seed{seed}.pt.partial"
        ev.prior.save_projection(mod, tmpp)
        chk = ev.blur.restore(tmpp, 386, 16)
        assert np.allclose(r094.project(chk, x[:2048], r094.DEVICE), r094.project(mod, x[:2048], r094.DEVICE), atol=1e-5)
        os.replace(tmpp, path)
        est_t[seed] = round(time.time() - t, 1)
        log("F2 estimator seed", seed, "rows", len(x), est_t[seed], "s")
    ens = [ev.blur.restore(HERE / f"f2_estimator_seed{s}.pt", 386, 16) for s in r094.SEEDS]  # frozen loader
    est = ev.prior.forecast(ens, D.d["x"], D.d["rec"][:, 16:23])
    V2 = {"clean": dict(x=D.d["x"], est=est[:, :16], L=V["clean"]["L"], Q=V["clean"]["Q"])}
    Xs = r115.build_assess(V2, "clean", 0, ctx)
    ps = np.asarray(m.predict(Xs), dtype=str)
    checks["f2_estimators"] = {"seconds": est_t, "rows": int(len(x)),
                               "in_sample_macro_f1_clean_full_data_estimators": macro(S, D.y, ps),
                               "agreement_with_run115_cv_predictions": round(float(np.mean(ps == cv_pred("f2"))), 4)}
    log("F2 estimators", checks["f2_estimators"])
    # 4. F2 twin
    t = time.time()
    tw = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42)).fit(
        x, np.tile(D.y, len(TV)))
    pt = np.asarray(tw.predict(D.d["x"]), dtype=str)
    checks["f2_twin"] = {"rows": int(len(x)), "seconds": round(time.time() - t, 1), "iterations": int(tw[-1].n_iter_[0]),
                         "in_sample_macro_f1_clean": macro(S, D.y, pt),
                         "agreement_with_run115_cv_predictions": round(float(np.mean(pt == cv_pred("imgf2"))), 4)}
    tmp = HERE / "f2_twin.joblib.partial"
    joblib.dump(tw, tmp, compress=3)
    os.replace(tmp, HERE / "f2_twin.joblib")
    log("F2 twin", checks["f2_twin"])
    r115.jwrite(HERE / "work" / "checks.json", checks)


def stage_freeze():
    checks = json.loads((HERE / "work" / "checks.json").read_text())
    ver = {}
    f108 = json.loads((R108 / "frozen.json").read_text())["files"]
    ver["run108_frozen_json"] = {"files": len(f108), "bad": [k for k, v in f108.items() if sha(ROOT / k) != v]}
    f097 = json.loads((RUNS / "097_reserved_test" / "frozen.json").read_text())["files"]
    for name, key in (("LIB_R4_run096", "096_library_cbm/models.joblib"), ("IMG092_run092", "092_full_training/image_only.joblib")):
        k = next(k for k in f097 if k.endswith(key))
        ver[name] = {"file": k, "sha256": f097[k], "matches_run097_frozen_json": sha(ROOT / k) == f097[k]}
    assert not ver["run108_frozen_json"]["bad"] and ver["LIB_R4_run096"]["matches_run097_frozen_json"] and ver["IMG092_run092"]["matches_run097_frozen_json"], ver
    rel = lambda p: p.relative_to(ROOT).as_posix()
    frozen_paths = [HERE / "AMENDMENT.md", HERE / "run.py", HERE / "f2_bundle.joblib", HERE / "f2_twin.joblib",
                    *(HERE / f"f2_estimator_seed{s}.pt" for s in (42, 43, 44)),
                    R115 / "run.py", R115 / "viewlib.py", R115 / "AMENDMENT.md",
                    RUNS / "105_glass_box_ablation/run.py", R108 / "run.py",
                    RUNS / "116_phase_f1_finetune/run.py", RUNS / "116_phase_f1_finetune/ftlib.py",
                    *(R115 / "work" / f"x_{v}.npz" for v in ("noise_tr", "blur_tr")),
                    *(R115 / "work" / f"lib_{v}.npz" for v in ("noise_tr", "blur_tr")),
                    *(R115 / "work" / f"estimate_f2_{v}.npz" for v in TV)]
    files = {rel(p): sha(p) for p in frozen_paths}
    frozen = {"run": "118_phase_f_freeze", "frozen": "2026-12-08", "window_closed": "2026-12-08 (early; every declared option run)",
              "models": {"F2": "f2_bundle.joblib + f2_estimator_seed42/43/44.pt", "F2_TWIN": "f2_twin.joblib",
                         "LIB_R4_v2": "run 108 (re-verified)", "LIB_R4": "run 096 (re-verified)", "IMG092": "run 092 (re-verified)",
                         "F1": "not frozen (failed adoption in run 116)"},
              "files": files, "reverified": ver, "checks": checks, "held_out_evaluated": False, "syke2022_accessed": False}
    r115.jwrite(HERE / "frozen.json", frozen)
    log("frozen.json written", len(files), "files")
    ent = lambda name: {"path": rel(HERE / name), "sha256": files[rel(HERE / name)]}
    phase_f = {"F2": {"kind": "glass", **ent("f2_bundle.joblib"), "twin": "F2_TWIN",
                      "estimators": [ent(f"f2_estimator_seed{s}.pt") for s in (42, 43, 44)]},
               "F2_TWIN": {"kind": "twin", **ent("f2_twin.joblib")},
               "F1": None, "F1_TWIN": None}
    r115.jwrite(HERE / "work" / "phase_f_entries.json", phase_f)
    block = json.dumps({k: v for k, v in phase_f.items() if v}, indent=4)
    L = ["# Run 118: entries for the one-shot SYKE 2022 pass (`runs/117_phase_d_prep/score_syke.py`)", "",
         "F1 scored: no", "",
         "F1 failed the pre-registered adoption rule in run 116, so there is no F1 model, no F1 twin, no fine-tuned encoder "
         "and no F1 estimator. The F1 path of `score_syke.py` does not run; no second Swin pass is needed. The F1 and "
         "F1_TWIN entries of `PHASE_F` stay as placeholders or are set to `None` (both are skipped when F1 is not scored).", "",
         "## Every model of the pass, in the order of `MODEL_ORDER`", "",
         "| Order | Model | Files (under `MorphoShift_Master/med_acceptance/`) | Loader in `score_syke.py` | Own Swin pass |", "|---|---|---|---|---|",
         "| 1 | V2 (LIB-R4 v2) | `runs/108_lib_r4_v2_freeze/models.joblib`; run 044 `noise_seed42/43/44.pt` | `joblib.load`, `v2_inputs`, head `LIB_R4_v2`; estimates `ev.prior.forecast(models['ensemble'], ...)` | no |",
         "| 2 | LIB_R4 | `runs/096_library_cbm/models.joblib`; run 044 ensemble | run 097 `ev.load_models` and `ev.predict_all` (key `LIB_R4`) | no |",
         "| 3 | IMG092 | `runs/092_full_training/image_only.joblib` | run 097 `ev.load_models` and `ev.predict_all` (key `IMG092`) | no |",
         "| 4 | F2 | `runs/118_phase_f_freeze/f2_bundle.joblib`; `f2_estimator_seed42/43/44.pt` | `PHASE_F['F2']`: `joblib.load`, head `LIB_R4_v2`, estimators `ev.blur.restore(path, 386, 16)` and `ev.prior.forecast`, then `v2_inputs` | no (first-pass features) |",
         "| 5 | F2_TWIN | `runs/118_phase_f_freeze/f2_twin.joblib` | `PHASE_F['F2_TWIN']`: `joblib.load`, `predict_proba` on the first-pass features | no |",
         "| 6 | F1 | none | not scored (F1 failed adoption) | not run |",
         "| 7 | F1_TWIN | none | not scored | not run |",
         "| 8 | REF044 (descriptive) | run 044 `matched_ebm.joblib`; run 044 ensemble | run 097 `ev.load_models` and `ev.predict_all` (key `REF044`) | no |",
         "| 9 | LIB_R0 (descriptive) | `runs/096_library_cbm/models.joblib` (key `LIB_R0`) | run 097 `ev.load_models` and `ev.predict_all` (key `LIB_R0`) | no |", "",
         "Files of models 1 to 3, 8 and 9 are hash-locked in run 108 and run 097 `frozen.json` and were re-verified by this run.", "",
         "## PHASE_F entries for F2 (paths relative to the project root)", "",
         "Replace the `F2` and `F2_TWIN` placeholders in `PHASE_F` with these values:", "", "```python", block.replace("null", "None"), "```", "",
         "## How `score_syke.py` loads them",
         "- `F2` (kind `glass`): `f2_bundle.joblib` is a run-108-format bundle with the same keys `v2_inputs` reads: "
         "`LIB_R4_v2` (the EBM head), `ridge`, `pca`, `names`, `library_columns`, `library_fill_median`, `swap` "
         "(FeretDiameter replaced by `qc_log_major_px`, with its fill median), `kept_input_columns`, `schema_23`, plus "
         "`training_rows` and descriptive keys. `predict` takes the head from `LIB_R4_v2`.",
         "- **The F2 entry must carry `estimators`.** F2's Ridge, PCA and head were fitted on estimates from the F2 "
         "estimators (refitted on clean, noise and blur rows), not on the run 044 ensemble. With `estimators` present, "
         "`predict` hash-checks each file, loads it with the frozen `ev.blur.restore(path, 386, 16)` and forecasts with "
         "`ev.prior.forecast(ens, x, direct)` on the first-pass Swin features. The comment in `score_syke.py` saying that "
         "F2 uses the frozen run 044 estimators is wrong for this F2 and should be corrected when the entries are pasted.",
         "- The estimator files are in the run 044 format written by `save_projection` (`network` state dict plus "
         "`center`, `scale`, `minimum`, `maximum`); this run checked that `restore` reloads each one and reproduces "
         "its predictions.",
         "- `F2_TWIN` (kind `twin`): `f2_twin.joblib` is a scikit-learn pipeline (StandardScaler and "
         "LogisticRegression, run 092 recipe) with `predict_proba` over the 386 first-pass Swin features.",
         "- Pass order as in the table above; F1 and F1_TWIN are not scored.", "",
         "## SHA-256", "", "| File | SHA-256 |", "|---|---|"]
    for k in ("f2_bundle.joblib", "f2_twin.joblib", *(f"f2_estimator_seed{s}.pt" for s in (42, 43, 44))):
        L.append(f"| `{rel(HERE / k)}` | `{files[rel(HERE / k)]}` |")
    L.append("")
    (HERE / "SCORING_ENTRIES.md").write_text(chr(10).join(L), encoding="utf-8")
    import re
    assert len(re.compile(r"^\s*F1 scored:\s*(yes|no)\s*$", re.I | re.M).findall(chr(10).join(L))) == 1
    log("SCORING_ENTRIES.md written")


if __name__ == "__main__":
    {"fit": stage_fit, "freeze": stage_freeze}[sys.argv[1]]()
