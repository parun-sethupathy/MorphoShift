"""Run 108: freeze LIB-R4 v2 (run 106 combo_ns refitted on all 27,385 training crops). See AMENDMENT.md.

  run.py fit      copy run 105 G8 inputs, build full-data matrices, fit and monotonise the head, write models.joblib
  run.py freeze   checks, frozen.json, REPORT.md

Run 105 run.py is imported read-only (run with -B); its WORK, MODELS and HERE globals point at this run.
Only run 094 training crops are loaded. No development, reserved or external crop is read.
"""

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = RUNS.parents[2]
R105 = RUNS / "105_glass_box_ablation"
WORK = HERE / "work"
G8_INPUTS = ("equiv_clean.npz", "equiv_noise03.npz", "g8_corr.json")
SPEC = {"params": {}, "allowed": True, "swap": True, "select": None, "mono": True, "parent": None}  # run 106 combo_ns


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


r105 = load("r105_108", R105 / "run.py")
r105.HERE, r105.WORK, r105.MODELS = HERE, WORK, WORK / "models"
log, jwrite, jread = r105.log, r105.jwrite, r105.jread


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def full_matrices(D, lay, cand):
    """Run 105 `matrices` with fitting rows = all rows, keeping the fitted Ridge, PCA and fill medians."""
    a = np.arange(len(D.y))
    d, rec = D.d, D.rec
    Lc, lnames = D.matrix((), "clean")
    med = np.nanmedian(Lc[a], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Lk = np.where(np.isnan(Lc), med, Lc)
    fit23, est23 = rec[:, :23].copy(), D.est.copy()
    swap_fill = {}
    for j, (c, _, replace) in lay["swap"].items():
        assert replace
        v = cand[c][0]
        m = float(np.nanmedian(v[a]))
        v = np.where(np.isfinite(v), v, m)
        fit23[:, j], est23[:, j] = v, v
        swap_fill[c] = m
    keep = lay["keep"]
    Nf = np.column_stack((est23[a][:, keep], Lk[a]))
    reg = Ridge(alpha=1.0).fit(Nf, d["x"][a])
    pca = PCA(r105.KD, random_state=42).fit(d["x"][a] - reg.predict(Nf))
    Xf = np.column_stack((fit23[a][:, keep], Lk[a], pca.transform(d["x"][a] - reg.predict(Nf))))
    Xa = np.column_stack((Nf, pca.transform(d["x"][a] - reg.predict(Nf))))  # estimate view, in-sample sanity only
    return Xf, Xa, reg, pca, list(lnames), med, swap_fill


def stage_fit():
    WORK.mkdir(exist_ok=True)
    copied = {}
    for n in G8_INPUTS:
        src, dst = R105 / "work" / n, WORK / n
        if not dst.exists():
            shutil.copyfile(src, dst)
        assert sha(src) == sha(dst), n
        copied[n] = sha(dst)
    D = r105.Data()
    cand = D.candidates()
    lay = r105.layout(D, True)
    assert len(lay["swap"]) == 1 and D.schema[next(iter(lay["swap"]))] == "FeretDiameter"
    Xf, Xa, reg, pca, lnames, med, swap_fill = full_matrices(D, lay, cand)
    n = len(D.y)
    D.F = [(np.arange(n), np.arange(n))]
    _, _, Xf2, Xb2 = r105.matrices(D, 0, lay, cand)
    assert np.array_equal(Xf, Xf2) and np.array_equal(Xa, Xb2["clean"]), "full-data matrices differ from run 105 matrices"
    names, g = lay["names"], lay["group"]
    params = {"feature_names": names, "interactions": 3,
              "exclude": [(i, j) for i, j in combinations(range(len(names)), 2) if {g[names[i]], g[names[j]]} not in r105.ALLOWED]}
    m = clone(D.d["ref_ebm"]).set_params(**params)
    m.fit(Xf, D.y, sample_weight=D.pilots.r094.weights(D.y))
    r105.monotonize(m, lay)
    r105.check_binning(m, Xf)
    pairs = [t for t in m.term_features_ if len(t) == 2]
    checks = {"matrices_identical_to_run105": True, "n_terms": len(m.term_features_),
              "pairs": [m.term_names_[i] for i, t in enumerate(m.term_features_) if len(t) == 2],
              "pairs_allowed": all({g[names[t[0]]], g[names[t[1]]]} in r105.ALLOWED for t in pairs),
              "declared_curves_non_monotonic": int((r105.violations(m, lay) == 1).sum()),
              "declared_curves_present": int((r105.violations(m, lay) >= 0).sum()),
              "in_sample_macro_f1_estimate_view_sanity_only": r105.f1(D.y, np.asarray(m.predict(Xa), dtype=str), D.classes),
              "copied_from_run105": copied}
    assert checks["n_terms"] == 53 and checks["pairs_allowed"] and checks["declared_curves_non_monotonic"] == 0, checks
    sw = {D.schema[j]: {"measurement": c, "sign": s, "fill_median": swap_fill[c]} for j, (c, s, _) in lay["swap"].items()}
    bundle = {"LIB_R4_v2": m, "ridge": reg, "pca": pca, "names": names, "library_columns": lnames,
              "library_fill_median": med, "swap": sw, "kept_input_columns": [D.schema[j] for j in lay["keep"]],
              "schema_23": list(D.schema[:23]), "monotone_pairs": [list(map(str, p)) for p in r105.MONO],
              "allowed_group_pairs": [sorted(p) for p in r105.ALLOWED], "groups": {k: v for k, v in g.items() if v}}
    tmp = HERE / "models.joblib.partial"
    joblib.dump(bundle, tmp, compress=3)
    os.replace(tmp, HERE / "models.joblib")
    jwrite(WORK / "checks.json", checks)
    log("fit done", {k: v for k, v in checks.items() if k != "copied_from_run105"})


def stage_freeze():
    checks = jread(WORK / "checks.json")
    code = [R105 / "run.py", RUNS / "103_measurement_repair/run.py", RUNS / "103_measurement_repair/library_v3.py",
            ROOT / "research/novelty_search/step3/library.py", ROOT / "research/novelty_search/step3/pilots.py",
            RUNS / "097_reserved_test/evaluate.py"]
    files = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
             for p in [HERE / "AMENDMENT.md", HERE / "run.py", HERE / "models.joblib", *code, *(WORK / n for n in G8_INPUTS)]}
    frozen = {"model": "LIB-R4 v2", "run": "108_lib_r4_v2_freeze", "frozen": "2026-12-06", "source_config": "run 106 combo_ns",
              "files": files, "checks": checks, "held_out_evaluated": False, "development_scored": False,
              "reserved_accessed": False}
    jwrite(HERE / "frozen.json", frozen)
    b = joblib.load(HERE / "models.joblib")  # written by stage_fit of this run: trusted, local
    text = f"""# Run 108: LIB-R4 v2 frozen (6 December 2026)

The user approved the freeze after reading run 106. Amendment: `AMENDMENT.md` (written before the fit).

## What was frozen
Run 106's `combo_ns` refitted once on all 27,385 training crops (42 days): LIB-R4 with
- FeretDiameter's Swin estimate replaced by the directly measured `{b['swap']['FeretDiameter']['measurement']}` (15 estimated inputs remain);
- interactions limited to physically allowed group pairs: {', '.join(checks['pairs'])};
- the 10 declared shape functions made monotone ({checks['declared_curves_non_monotonic']} of {checks['declared_curves_present']} non-monotonic after post-processing).

Bundle `models.joblib`: head, Ridge, PCA(4), input names, library fill medians, swap fill median. {checks['n_terms']} terms.

## Checks
- Full-data matrices identical to run 105's `matrices` code path: {checks['matrices_identical_to_run105']}.
- Pairs all in the allowed groups: {checks['pairs_allowed']}. Binning check passed.
- In-sample training macro-F1 (estimate view, sanity only, not a performance number): {checks['in_sample_macro_f1_estimate_view_sanity_only']}.
- `frozen.json` holds the SHA-256 of {len(files)} files.

## Evidence and limits
Cross-validated on the 42 training days only (run 106): 91.52 macro-F1 against LIB-R4's 91.44 (+0.09 [-0.24, +0.46]),
noise03 drop 1.46 against 1.62. Chosen post hoc after run 105. LIB-R4 v2 has **no held-out number yet**; its first
held-out evaluation needs its own dated amendment and fresh data (fresh Med days or SYKE 2022), never the spent reserve.
LIB-R4 (run 096) stays frozen and all its reported numbers stand. No development, reserved, sealed or SYKE 2022 crop was read.
"""
    (HERE / "REPORT.md").write_text(text, encoding="utf-8")
    log("frozen", len(files), "files")


if __name__ == "__main__":
    {"fit": stage_fit, "freeze": stage_freeze}[sys.argv[1]]()
