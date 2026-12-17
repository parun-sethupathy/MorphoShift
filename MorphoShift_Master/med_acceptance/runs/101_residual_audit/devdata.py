"""Run 101 helper (also imported by run 102): Med development inputs for the frozen models, built exactly as run 096 does
(run 092 clean_inputs, step3 library_dev cache, run 008/026 recorded values), with the run 097 evaluator's
`predict_all`. Gate: predictions equal run 096 / run 092 saved predictions. Read-only; reserved crops are never loaded."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
_s = importlib.util.spec_from_file_location("ev101", RUNS / "097_reserved_test" / "evaluate.py")
ev = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ev)
sys.path.insert(0, str(ev.STEP3))
prior, blur = ev.prior, ev.blur


def development(models):
    cfg = json.loads((ev.LEAD / "config.json").read_text())
    schema = cfg["schema"]
    b = models["bundle"]
    split = pd.read_csv(ev.SPLIT, usecols=["ROI", "role"])
    sealed = set(split.ROI[split.role.eq("reserved_test")])
    ref = pd.read_csv(RUNS / "092_full_training/clean_predictions.csv")
    with np.load(RUNS / "092_full_training/clean_inputs.npz", allow_pickle=False) as z:
        droi, x, direct = z["ROI"].astype(str), z["x"].astype(np.float32), z["direct"]
    assert droi.tolist() == ref.ROI.tolist() and len(droi) == 9598 and not (sealed & set(droi))
    idx, x_all, target, *_ = prior.load_inputs()
    rows = pd.Series(np.arange(len(idx)), index=idx.ROI.to_numpy()).loc[droi].to_numpy()
    assert np.array_equal(x_all[rows], x)
    with np.load(RUNS / "026_concept_capacity/symmetry_cues.npz", allow_pickle=False) as s:
        assert s["ROI"].tolist() == idx.ROI.tolist()
        measured = np.column_stack((target, s["cues"]))[rows]
    with np.load(ev.STEP3 / "cache" / "library_dev.npz", allow_pickle=False) as z:
        lroi, lcols, LX = z["roi"].astype(str), [str(c) for c in z["names"]], z["X"].astype(np.float64)
    Lraw = LX[pd.Series(np.arange(len(lroi)), index=lroi).loc[droi].to_numpy()][:, [lcols.index(c) for c in b["library_columns"]]]
    Lraw = np.where(np.isfinite(Lraw), Lraw, np.nan)
    L = np.where(np.isnan(Lraw), b["library_fill_median"], Lraw)
    fe = {"x": x, "direct": direct}
    covered = np.ones(len(droi), bool)
    pred, proba, est, share, pcls = ev.predict_all(fe, L, measured[:, :16], covered, models, schema)
    r96 = pd.read_csv(RUNS / "096_library_cbm/predictions.csv")
    assert r96.ROI.tolist() == droi.tolist()
    gate = {"LIB_R4": r96.LIB_R4, "LIB_R0": r96.LIB_R0, "REF044": r96.REF044, "LIB_R4_intervened": r96.LIB_R4_intervened,
            "IMG090": ref.reference_image, "IMG092": ref.full_image}
    agree = {k: float((np.asarray(pred[k]) == v.to_numpy()).mean()) for k, v in gate.items()}
    if min(agree.values()) < 1.0:
        raise SystemExit(f"development predictions do not reproduce saved ones: {agree}")
    seeds = np.stack([prior.project(m, x, "cuda") for m in models["ensemble"]])  # (3, n, 16) per-seed estimates
    return dict(roi=droi, y=ref["class"].to_numpy(), days=ref.day_group.to_numpy(), x=x, direct=direct, L=L, Lraw=Lraw,
                rec=measured, est=est, seeds=seeds, pred=pred, proba=proba, share=share, pcls=pcls, schema=schema,
                agreement=agree)
