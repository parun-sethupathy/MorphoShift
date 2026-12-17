"""Run 098 (exploratory): frozen LIB-R4 vs REF044 vs image-only on the run 092 1,000-crop development stress panel.
Conditions: clean, noise03 (Gaussian), defocus (Gaussian blur r=1), motion (5-px linear blur).
The library is recomputed on each degraded view; Swin features/direct inputs come from run 092 caches when they
exist (noise03, motion) and are computed live otherwise (clean panel rows, defocus). No model is refitted.
Development crops only; this is NOT confirmatory (development informed earlier decisions)."""

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
s = importlib.util.spec_from_file_location("ev098", RUNS / "097_reserved_test" / "evaluate.py")
ev = importlib.util.module_from_spec(s)
s.loader.exec_module(ev)
sys.path.insert(0, str(ev.STEP3))
s2 = importlib.util.spec_from_file_location("lib098", ev.LIBRARY)
lib = importlib.util.module_from_spec(s2)
s2.loader.exec_module(lib)
prior, blur = ev.prior, ev.blur


def main():
    cfg = json.loads((ev.LEAD / "config.json").read_text())
    schema, thr = cfg["schema"], cfg["noise_threshold"]
    panel = pd.read_csv(RUNS / "092_full_training/stress_manifest.csv")
    rows = ev.cohort("development").set_index("ROI").loc[panel.ROI].reset_index()
    m = ev.load_models()
    b = m["bundle"]
    cols = [lib.ALLN.index(c) for c in b["library_columns"]]
    net = prior.encoder().features[:6].eval()
    tf = Swin_T_Weights.IMAGENET1K_V1.transforms()
    sm = ImageFilter.GaussianBlur(.6)
    y = rows["class"].to_numpy()
    days = rows.day_group.to_numpy()
    res, preds = {}, {"ROI": rows.ROI, "class": y}
    with zipfile.ZipFile(prior.SOURCE) as z:
        imgs = []
        for r in rows.itertuples(index=False):
            with z.open(r.archive_path) as h, Image.open(h) as im:
                imgs.append(im.convert("L"))
    for mode in ("clean", "noise03", "defocus", "motion"):
        views = [im if mode == "clean" else blur.view(im, roi, mode) for im, roi in zip(imgs, rows.ROI)]
        cache = RUNS / f"092_full_training/{mode}_inputs.npz"
        if mode in ("noise03", "motion") and cache.exists():
            with np.load(cache) as c:
                assert c["ROI"].tolist() == rows.ROI.tolist()
                x, direct = c["x"], c["direct"]
        else:
            x = np.concatenate([prior.encode(views[i:i + 8], net, tf) for i in range(0, len(views), 8)])
            direct = np.asarray([np.r_[prior.measure(v.filter(sm) if prior.noise_estimate(v) > thr else v).image_values,
                                       prior.symmetry(v)] for v in views])
        L = np.asarray([[lib.measure(np.asarray(v))[k] for k in np.array(lib.ALLN)[cols]] for v in views], float)
        nan_rate = float(np.isnan(L).mean())
        L = np.where(np.isnan(L), b["library_fill_median"], L)
        fe = {"x": x, "direct": direct}
        p, _, _, share, pcls = ev.predict_all(fe, L, np.zeros((len(y), 16)), np.zeros(len(y), bool), m, schema)
        classes = pcls["LIB_R4"]
        res[mode] = {"scores": {k: ev.scores(y, v, classes)["macro_f1"] for k, v in p.items() if k != "LIB_R4_intervened"},
                     "LIB_R4_vs_REF044": ev.paired(y, p["LIB_R4"], p["REF044"], days, classes),
                     "LIB_R4_vs_IMG090": ev.paired(y, p["LIB_R4"], p["IMG090"], days, classes),
                     "residual_share": round(float(share.mean()), 4), "library_nan_rate": round(nan_rate, 4)}
        for k in ("LIB_R4", "LIB_R0", "REF044", "IMG090"):
            preds[f"{mode}_{k}"] = p[k]
        ev.log(mode, res[mode]["scores"], "vs REF044", res[mode]["LIB_R4_vs_REF044"]["diff_pp"],
               "vs IMG090", res[mode]["LIB_R4_vs_IMG090"]["diff_pp"])
    ev.write_json(OUT / "metrics.json", res)
    pd.DataFrame(preds).to_csv(OUT / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
