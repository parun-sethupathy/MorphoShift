"""Run 118: load the frozen F2 files the way runs/117 score_syke.py does (its v2_inputs and residual_share source,
extracted with ast, not imported) and compare with the in-sample predictions of run.py. Training crops only."""
import ast, hashlib, importlib.util, json, sys
from pathlib import Path
import joblib, numpy as np
H = Path(__file__).resolve().parents[1]
RUNS = H.parent
src = (RUNS / "117_phase_d_prep" / "score_syke.py").read_text(encoding="utf-8")
ns = {"np": np}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("v2_inputs", "residual_share"):
        exec(compile(ast.Module([node], []), "score_syke", "exec"), ns)
spec = importlib.util.spec_from_file_location("run118", H / "run.py"); r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
S = r.setup(); D = S["D"]; ev = S["r105"].ev; r115 = r.r115
ent = json.loads((H / "work" / "phase_f_entries.json").read_text())
ROOT = r.ROOT
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
f2 = ent["F2"]
assert sha(ROOT / f2["path"]) == f2["sha256"] and all(sha(ROOT / e["path"]) == e["sha256"] for e in f2["estimators"])
obj = joblib.load(ROOT / f2["path"])  # written by run 118
m = obj.get("LIB_R4_v2", obj.get("head"))
ens = [ev.blur.restore(ROOT / e["path"], 386, 16) for e in f2["estimators"]]
x = D.d["x"]
est = ev.prior.forecast(ens, x, D.d["rec"][:, 16:23])
L, Q = r115.library_view("clean")
X = ns["v2_inputs"](obj, est, np.column_stack((L, Q)), x, list(D.schema[:23]))
p = np.asarray(m.predict(X), dtype=str)
tw = joblib.load(ROOT / ent["F2_TWIN"]["path"])
assert sha(ROOT / ent["F2_TWIN"]["path"]) == ent["F2_TWIN"]["sha256"]
pt = np.asarray(tw.predict(x), dtype=str)
out = {"f2_macro_f1_via_score_syke_v2_inputs": float(S["r105"].f1(D.y, p, D.classes)),
       "f2_mean_residual_share": round(float(np.mean(ns["residual_share"](m, X, 4))), 4),
       "twin_macro_f1": float(S["r105"].f1(D.y, pt, D.classes)),
       "twin_predict_proba_shape": list(tw.predict_proba(x).shape),
       "f2_classes_match": list(m.classes_) == list(D.classes)}
r115.jwrite(H / "work" / "loader_check.json", out)
print(out)
