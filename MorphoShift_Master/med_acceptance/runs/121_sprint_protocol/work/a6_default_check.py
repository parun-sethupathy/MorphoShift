"""One-off: the edited arms code with no views swapped in still reproduces the stage-2 image-head predictions (seed 42, fold 0)."""
import importlib.util, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[2])); sys.dont_write_bytecode = True
from morphoshift import arms, io
spec = importlib.util.spec_from_file_location("a6", HERE / "run_a6.py"); A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
D = A.S.inputs(); fold = A.S.fold_sets(42)
a, b = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
chk = io.read_json(A.WORK / "checks_a6.json"); out = {}
for h in A.IMG:
    res = arms.run_image_fold(h, D, a, b); ref = arms.load_fold(A.CACHE / f"{h}_42_0.npz")
    out[h] = {"clean_differences": int((res["clean"]["pred"].astype(str) != ref["pred"].astype(str)).sum()),
              "noise03_differences": int((np.asarray(res["noise03"]["pred"]).astype(str) != ref["pred_n"].astype(str)).sum())}
chk["default_path_reproduces_stage2_seed42_fold0"] = out
io.write_json(A.WORK / "checks_a6.json", chk); print(out)
