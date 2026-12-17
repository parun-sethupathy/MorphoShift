"""Exactness check of run 117 score_syke.v2_inputs against run 108's estimate-view matrix (Med training crops)."""
import importlib.util, sys, json
from pathlib import Path
import numpy as np, joblib
RUNS = Path(r"C:\Users\prune\OneDrive\Desktop\Project II CBM\MorphoShift_Master\med_acceptance\runs")
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
r108 = load("r108chk", RUNS / "108_lib_r4_v2_freeze/run.py")
r105 = r108.r105
r105.log = lambda *a: print(*a)  # never write into run 108's or 105's log
D = r105.Data(); cand = D.candidates(); lay = r105.layout(D, True)
Xf, Xa, reg, pca, lnames, med, swf = r108.full_matrices(D, lay, cand)
sys.path.insert(0, str(RUNS / "117_phase_d_prep"))
ss = load("score_syke_chk", RUNS / "117_phase_d_prep/score_syke.py")
b = joblib.load(RUNS / "108_lib_r4_v2_freeze/models.joblib")  # project bundle, hash-locked
Lc, ln = D.matrix((), "clean")
assert list(ln) == list(b["library_columns"])
Lfull = np.column_stack((Lc, cand["qc_log_major_px"][0]))
X = ss.v2_inputs(b, D.est.copy(), Lfull, D.d["x"], list(D.schema[:23]) if len(D.schema) > 23 else list(D.schema))
print(json.dumps({"shape": X.shape, "max_abs_diff_vs_run108_Xa": float(np.abs(X - Xa).max()),
                  "pred_agree": float((b["LIB_R4_v2"].predict(X) == b["LIB_R4_v2"].predict(Xa)).mean()),
                  "in_sample_f1_view": r105.f1(D.y, np.asarray(b["LIB_R4_v2"].predict(X), dtype=str), D.classes)}))
