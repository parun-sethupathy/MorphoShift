"""Post-hoc, descriptive (not in AMENDMENT): bin-clustered bootstrap of accuracy differences on run 099 predictions.
2,000 draws, seed 42, resampling IFCB bins with replacement. Reads predictions.csv only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE / "predictions.csv")
bins = d["bin"].astype("category").cat.codes.to_numpy()
nb = bins.max() + 1
rng = np.random.default_rng(42)
draws = [np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(2000)]
out = {}
for a, b in [("LIB_R4", "IMG090"), ("LIB_R4", "IMG092"), ("LIB_R4", "REF044")]:
    ca = (d[a] == d.med_class).to_numpy(float)
    cb = (d[b] == d.med_class).to_numpy(float)
    na = np.bincount(bins, ca, nb); nbb = np.bincount(bins, cb, nb); n = np.bincount(bins, minlength=nb)
    diffs = [100 * ((w @ na) - (w @ nbb)) / (w @ n) for w in draws]
    out[f"{a}_minus_{b}_accuracy_pp"] = {"diff": round(100 * (ca.mean() - cb.mean()), 2),
                                         "lo": round(float(np.quantile(diffs, .025)), 2),
                                         "hi": round(float(np.quantile(diffs, .975)), 2)}
(HERE / "posthoc_accuracy.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
