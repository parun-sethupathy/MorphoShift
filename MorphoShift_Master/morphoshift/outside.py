"""Run 121 stage 3 (arm A2): outside crops, read from existing feature caches (Addendum C).

Outside crops are training rows only and are never scored. Nothing here decodes an image; the cache checks that do
live in `run.py` (stage `checks_a2`). Run 110 kept `gated` rows (the flag only records that the 0.6-sigma smoothing
was applied before the grid measurements) and dropped `failed` rows (`chain110.py` `stage_fit`); the same is done here.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import data

R110 = data.RUNS / "110_whoi2014_temporal"
R119 = data.RUNS / "119_syke2022_oneshot"
R117 = data.RUNS / "117_phase_d_prep"
R096 = data.RUNS / "096_library_cbm"
QC = "qc_log_major_px"
TARGET = {"Pyramimonas_spp": "p", "Proboscia_spp._Rhizosolenia_spp": "r"}
# (source key, outside folder, Med class, sub-arm)
SOURCES = (("syke2022", "Pyramimonas_sp", "Pyramimonas_spp", "p"),
           ("whoi_pyramimonas", "Pyramimonas_longicauda", "Pyramimonas_spp", "p"),
           ("whoi_rhizosolenia", "Rhizosolenia", "Proboscia_spp._Rhizosolenia_spp", "r"))
EXPECT_COUNT = {"whoi_rhizosolenia": 2000}  # run 110 cap; the others are fixed by the cleaned member lists
MIN_YEAR, MAX_YEAR = 2006, 2013
KEYS = ("member", "x", "direct", "gated", "failed", "L")


def read_chunks(folder):
    """Concatenate every `chunk_*.npz` of a run 110 / run 119 feature folder, in file order."""
    files = sorted(Path(folder).glob("*.npz"))
    if not files or any(f.name.endswith(".partial.npz") for f in files):
        raise ValueError(f"no complete chunk files in {folder}")
    parts = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            parts.append({k: z[k] for k in KEYS})
    out = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
    out["member"] = out["member"].astype(str)
    return out


def library_names(r096=R096):
    """The 23 library columns plus the swap column in the order run 110 / run 119 cached them (frozen project bundle)."""
    import joblib  # the project's own frozen run 096 bundle (hash-locked, also loaded by runs 097 and 110); not third-party
    return list(joblib.load(Path(r096) / "models.joblib")["library_columns"]) + [QC]


def map_library(L, names, lnames):
    """Cached L (23 + swap, in `names` order) -> (A0's 23 library columns in `lnames` order, swap column)."""
    names = list(names)
    if names[-1] != QC or names[:-1] != list(lnames):
        raise ValueError("outside library columns differ from A0's 23 library columns plus qc_log_major_px")
    L = np.asarray(L, dtype=np.float64)
    L = np.where(np.isfinite(L), L, np.nan)
    return L[:, :-1], L[:, -1]


def assert_scope(source, members, years=None):
    """No WHOI 2014 member and no SYKE Utö 2021 member (the SYKE labelled set holds only the 2022 `labeled_20201020` tree)."""
    members = [str(m) for m in members]
    if source == "syke2022":
        bad = [m for m in members if not m.startswith("labeled_20201020/")]
        if bad:
            raise ValueError(f"{len(bad)} SYKE members outside the 2022 labelled tree, e.g. {bad[:2]}")
    else:
        bad = [m for m in members if "IFCB1_2014" in m or "_2014_" in m]
        if bad:
            raise ValueError(f"{len(bad)} WHOI 2014 members, e.g. {bad[:2]}")
        if years is not None and not all(MIN_YEAR <= int(y) <= MAX_YEAR for y in years):
            raise ValueError("WHOI member outside 2006-2013")
    if any("2021" in m.split("/")[0] for m in members):
        raise ValueError("Utö 2021 member")


def load_outside(lnames, r110=R110, r119=R119, r117=R117):
    """Outside rows for A2: dict with member, source, label, arm ('p' or 'r'), x (386), direct (7), L (23), qc, gated, and counts."""
    names = library_names()
    parts, counts = [], {}
    # WHOI 2006-2013, run 110 training features (the cap-2000 pool, `failed` already marked)
    whoi = read_chunks(Path(r110) / "work" / "features_train")
    tc = pd.read_csv(Path(r110) / "work" / "train_clean.csv", dtype=str, keep_default_na=False).set_index("member")
    folder_of = tc.loc[whoi["member"], "folder"].to_numpy()
    year_of = tc.loc[whoi["member"], "year"].to_numpy()
    # SYKE 2022, run 119 features
    syke = read_chunks(Path(r119) / "work" / "features")
    sm = pd.read_csv(Path(r117) / "syke2022_members.csv", dtype=str, keep_default_na=False).set_index("member")
    s_folder = sm.loc[syke["member"], "folder"].to_numpy()
    for key, folder, label, arm in SOURCES:
        src, fo, years = (syke, s_folder, None) if key == "syke2022" else (whoi, folder_of, year_of)
        sel = fo == folder
        n_all = int(sel.sum())
        failed = src["failed"][sel]
        keep = np.flatnonzero(sel)[~failed]
        assert_scope(key, src["member"][keep], None if years is None else years[keep])
        L23, qc = map_library(src["L"][keep], names, lnames)
        parts.append({"member": src["member"][keep], "source": np.full(len(keep), key), "label": np.full(len(keep), label),
                      "arm": np.full(len(keep), arm), "x": src["x"][keep].astype(np.float32),
                      "direct": src["direct"][keep].astype(np.float64), "L": L23, "qc": qc, "gated": src["gated"][keep]})
        counts[key] = {"rows_in_cache": n_all, "failed_dropped": int(failed.sum()), "used": int(len(keep)),
                       "gated_kept": int(src["gated"][keep].sum()), "label": label, "arm": arm}
    if counts["whoi_rhizosolenia"]["rows_in_cache"] != EXPECT_COUNT["whoi_rhizosolenia"]:
        raise ValueError("Rhizosolenia is not the run 110 cap of 2000")
    if counts["syke2022"]["rows_in_cache"] != 1224:
        raise ValueError("SYKE Pyramimonas_sp is not 1,224")
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if len(set(out["member"])) != len(out["member"]):
        raise ValueError("duplicate outside members")
    for k in ("x", "direct", "L", "qc"):
        v = out[k]
        if k in ("x", "direct") and not np.isfinite(v).all():
            raise ValueError(f"nonfinite {k}")
    out["counts"] = counts
    out["lib_names"] = names
    return out


def subset(O, arm):
    """Row mask of the outside rows used by a sub-arm: 'p', 'r' or 'pr'."""
    return np.isin(O["arm"], list(arm))


def sample_weights(labels_fit, labels_out, factor=0.5):
    """Run 094 `weights` on the fitting rows (mean 1), and `factor` times the class weight for each outside row."""
    labels_fit, labels_out = np.asarray(labels_fit), np.asarray(labels_out)
    w = 1.0 / pd.Series(labels_fit).value_counts()
    scale = w.loc[labels_fit].to_numpy(float).mean()  # run 094 divides by the mean row weight
    w = w / scale
    return w.loc[labels_fit].to_numpy(float), factor * w.reindex(labels_out).to_numpy(float)


def balanced_weights(labels_fit, labels_out=(), factor=0.5):
    """sklearn `class_weight='balanced'` as per-row weights on the fitting rows; outside rows get `factor` times their class weight."""
    labels_fit, labels_out = np.asarray(labels_fit), np.asarray(labels_out)
    cls, cnt = np.unique(labels_fit, return_counts=True)
    w = pd.Series(len(labels_fit) / (len(cls) * cnt), index=cls)
    return w.loc[labels_fit].to_numpy(float), factor * w.reindex(labels_out).to_numpy(float)
