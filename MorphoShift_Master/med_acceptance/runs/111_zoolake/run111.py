"""Run 111: ZooLake (ID) and ZooLake2 (ID + 10 out-of-dataset cells). See AMENDMENT.md (written before any test/OOD decode).

  run111.py manifest   names + md5 of all JPEGs in the three zips -> work/ (no pixels decoded for scoring), split extraction
  run111.py pilot      timing on training images only -> pilot.json
  run111.py smoke      50 training crops through the front end
  run111.py all        resumable chain: features(train) -> features(test/OOD) -> fits -> one scoring pass -> metrics.json
Run with -I -B. Earlier run folders are read-only inputs (run 110 code is imported unchanged for the front end).
Third-party pickle: read only through a restricted Unpickler with stub classes (allowed names listed in ALLOW / STUB).
"""

import hashlib
import importlib.util
import io
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
import warnings
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ROOT = RUNS.parents[2]
WORK = OUT / "work"
LOG = OUT / "run_log.txt"
ZL_ZIP = ROOT / "external_data/ZooLake/data.zip"
Z2_ZIP = ROOT / "external_data/ZooLake2/ZooLake2.zip"
OOD_ZIP = ROOT / "external_data/ZooLake2/OOD_data.zip"
ZIPS = {"zl": ZL_ZIP, "zl2": Z2_ZIP, "ood": OOD_ZIP}
PICKLE_MEMBER = "ZooLake2/Files_used_for_training_testing.pickle"
SPLIT_DIR = "data/zoolake_train_test_val_separated/"
PROTOCOL = RUNS / "109_phase_c_protocols/PROTOCOL_ZOOLAKE.md"
KD = 4
SWAP_NAME = "qc_log_major_px"

# restricted unpickler: nothing outside these names can be resolved; pandas classes become inert stubs
ALLOW_NAMES = [("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"), ("builtins", "slice"),
               ("pandas.core.indexes.base", "_new_Index")]
STUB_NAMES = [("pandas.core.series", "Series"), ("pandas.core.internals.managers", "SingleBlockManager"),
              ("pandas.core.indexes.numeric", "Int64Index")]


# ---------------------------------------------------------------- run 110 front end, imported unchanged

def load_r110():
    s = importlib.util.spec_from_file_location("run110", RUNS / "110_whoi2014_temporal/run.py")
    m = importlib.util.module_from_spec(s)
    sys.modules["run110"] = m
    s.loader.exec_module(m)
    m.ZIPS = {k: v for k, v in ZIPS.items()}  # features() reads this global
    m.LOG = LOG
    return m


R = load_r110()


def log(*a):
    R.log(*a)


def jwrite(p, v):
    R.jwrite(p, v)


def jread(p):
    return R.jread(p)


def sha(p):
    return R.sha(p)


# ---------------------------------------------------------------- split extraction (restricted unpickler)

class Stub:
    def __setstate__(self, st):
        self.state = st


def _new_index(cls, d, **kw):
    o = Stub()
    o.data = d
    return o


def read_zl2_split(zf):
    import numpy as _np
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mr = _np._core.multiarray._reconstruct
    allow = {("numpy.core.multiarray", "_reconstruct"): mr, ("numpy", "ndarray"): _np.ndarray, ("numpy", "dtype"): _np.dtype,
             ("builtins", "slice"): slice, ("pandas.core.indexes.base", "_new_Index"): _new_index}

    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in allow:
                return allow[(module, name)]
            if (module, name) in STUB_NAMES:
                return type(name, (Stub,), {})
            raise pickle.UnpicklingError(f"blocked {module}.{name}")

    obj = U(io.BytesIO(zf.read(PICKLE_MEMBER))).load()
    assert isinstance(obj, list) and len(obj) == 3
    out = []
    for s in obj:
        arr = s.state["_mgr"].state[1][0]
        out.append(sorted(set(x.split("///")[-1] for x in arr)) if len(set(arr)) == len(arr) else None)
        assert out[-1] is not None, "duplicate filenames inside a split"
    return {"train": out[0], "test": out[1], "val": out[2]}


# ---------------------------------------------------------------- manifest

def md5_of(zf, name):
    return hashlib.md5(zf.read(name)).hexdigest()


def manifest():
    done = WORK / "manifest_stats.json"
    if done.exists():
        return
    WORK.mkdir(exist_ok=True)
    log("hashing zips (SHA-256)")
    meta = {f"{k}_sha256": sha(v) for k, v in ZIPS.items()}
    meta.update({f"{k}_bytes": v.stat().st_size for k, v in ZIPS.items()})
    meta["protocol_sha256"] = sha(PROTOCOL)
    jwrite(WORK / "hashes.json", meta)
    recs = []
    zl, z2, zo = (zipfile.ZipFile(ZIPS[k]) for k in ("zl", "zl2", "ood"))
    for key, z in (("zl", zl), ("zl2", z2), ("ood", zo)):
        for info in z.infolist():
            n = info.filename
            if info.is_dir() or not n.lower().endswith((".jpeg", ".jpg")):
                continue
            p = n.split("/")
            if key == "zl":
                cls, fn, cell = p[-3], p[-1], ""
                if p[1] != "zooplankton_0p5x" or p[-2] != "training_data":
                    continue
            elif key == "zl2":
                cls, fn, cell = p[-2], p[-1], ""
            else:
                cls, fn, cell = p[-2], p[-1], p[1]
            recs.append({"zip": key, "member": n, "cls": cls, "file": fn, "key": f"{cls}/{fn}", "cell": cell, "md5": md5_of(z, n)})
            if len(recs) % 10000 == 0:
                log("hashed", len(recs))
    df = pd.DataFrame(recs)
    # ---- official splits
    txt = {s: [x.strip() for x in zl.read(f"{SPLIT_DIR}{s}_filenames.txt").decode().splitlines() if x.strip()] for s in ("train", "val", "test")}
    zls = {s: {"/".join(x.split("/")[-3:]).replace("/training_data", "") for x in v} for s, v in txt.items()}
    d = df[df.zip == "zl"].copy()
    # a file named in several official lists goes to the evaluation list (test, then val); unnamed files are excluded
    pri = {}
    for s in ("train", "val", "test"):
        for k in zls[s]:
            pri[k] = s
    d["split"] = d["key"].map(pri).fillna("unassigned")
    zl_notes = {"list_lines": {s: len(v) for s, v in txt.items()}, "list_unique_keys": {s: len(v) for s, v in zls.items()},
                "keys_in_several_lists": int(sum(1 for k in pri if sum(k in zls[s] for s in zls) > 1)),
                "assigned_counts": d.split.value_counts().to_dict()}
    df.loc[d.index, "split"] = d["split"]
    sp2 = read_zl2_split(zl2 := z2)
    d2 = df[df.zip == "zl2"].copy()
    inv = {k: s for s, v in sp2.items() for k in v}
    d2["split"] = d2["key"].map(inv)
    assert d2.split.notna().all() and d2.split.value_counts().to_dict() == {"train": 23599, "test": 4425, "val": 1475}, d2.split.value_counts()
    df.loc[d2.index, "split"] = d2["split"]
    df.loc[df.zip == "ood", "split"] = "ood"
    assert df.split.notna().all()
    df.to_csv(WORK / "members.csv", index=False)
    st = {"zl_split_notes": zl_notes, "n_members": {k: int((df.zip == k).sum()) for k in ZIPS}, "split_counts": df.groupby(["zip", "split"]).size().to_dict().__repr__(),
          "zl_classes": int(df[df.zip == "zl"].cls.nunique()), "zl2_classes": int(df[df.zip == "zl2"].cls.nunique()),
          "ood_cells": sorted(df[df.zip == "ood"].cell.unique().tolist()), "ood_classes_not_in_zl2": sorted(set(df[df.zip == "ood"].cls) - set(df[df.zip == "zl2"].cls)),
          "pickle_allowed_names": [list(x) for x in ALLOW_NAMES + STUB_NAMES],
          "pickle_split_order": "train, test, validation (sizes 23599, 4425, 1475)"}
    jwrite(done, st)
    log("manifest", json.dumps(st)[:1500])


# ---------------------------------------------------------------- arms: cleaning and class sets

def clean_dups(df, label="cls"):
    """Same label keep first (sorted member); conflicting labels drop every copy. Returns kept frame and counts."""
    df = df.sort_values("member").reset_index(drop=True)
    drop, conflict, same = set(), 0, 0
    for _, g in df[df.duplicated("md5", keep=False)].groupby("md5"):
        if g[label].nunique() > 1:
            conflict += 1
            drop.update(g.index)
        else:
            same += 1
            drop.update(g.index[1:])
    return df[~df.index.isin(drop)].reset_index(drop=True), {"same_label_groups": same, "conflict_groups": conflict, "dropped": len(drop)}


def arms(cap=None):
    """Returns {arm: {"train": df, "test": df, "ood": df|None, "stats": {...}}}; cap = per-class cap on the ZooLake2 training split."""
    df = pd.read_csv(WORK / "members.csv", keep_default_na=False, dtype=str)
    out = {}
    for arm, zip_, evals in (("zl", "zl", ["test"]), ("zl2", "zl2", ["test", "ood"])):
        base = df[(df.zip == zip_) & (df.split == "train")]
        test = df[(df.zip == zip_) & (df.split == "test")]
        ood = df[df.zip == "ood"] if arm == "zl2" else None
        st = {"train_members": len(base), "test_members": len(test), "ood_members": 0 if ood is None else len(ood)}
        tr, c = clean_dups(base)
        st["train_dups"] = c
        te, c = clean_dups(test)
        st["test_dups"] = c
        ev_md5 = set(te.md5)
        if ood is not None:
            od, c = clean_dups(ood)
            st["ood_dups"] = c
            ev_md5 |= set(od.md5)
            st["ood_md5_in_zl2_test"] = int(od.md5.isin(set(te.md5)).sum())
        leak = tr.md5.isin(ev_md5)
        st["train_dropped_hash_in_test_or_ood"] = int(leak.sum())
        tr = tr[~leak].reset_index(drop=True)
        classes = sorted(tr.cls.unique())
        st["train_after_cleaning"] = int(len(tr))
        st["train_counts_after_cleaning"] = tr.cls.value_counts().sort_index().to_dict()
        if cap and arm == "zl2":
            parts = [g.sample(cap, random_state=42) if len(g) > cap else g for _, g in tr.groupby("cls", sort=True)]
            tr = pd.concat(parts).sort_values("member").reset_index(drop=True)
            st["train_capped"] = {"cap": cap, "rows": int(len(tr))}
        assert set(te.cls) <= set(classes), (arm, set(te.cls) - set(classes))
        if ood is not None:
            od = od[od.cls.isin(classes)].reset_index(drop=True) if not set(od.cls) <= set(classes) else od
        st["classes"] = classes
        st["test_after_cleaning"] = int(len(te))
        st["test_counts"] = te.cls.value_counts().sort_index().to_dict()
        if ood is not None:
            st["ood_after_cleaning"] = int(len(od))
            st["ood_counts_by_cell"] = od.groupby("cell").size().to_dict()
        out[arm] = {"train": tr, "test": te, "ood": od if ood is not None else None, "stats": st}
    return out


def unique_rows(frames):
    """One representative member per md5 (first by zip priority then member)."""
    d = pd.concat(frames)[["zip", "member", "md5"]]
    d["z"] = d.zip.map({"zl2": 0, "zl": 1, "ood": 2})
    d = d.sort_values(["md5", "z", "member"]).drop_duplicates("md5").drop(columns="z").reset_index(drop=True)
    return d


# ---------------------------------------------------------------- features keyed by md5 (run 110 chunked, resumable front end)

def feats(rows, name, ev, Image, ImageFilter, Swin, thr, cols):
    folder = WORK / name
    nch = -(-len(rows) // R.CHUNK)
    if all((folder / f"chunk_{c:04d}.npz").exists() for c in range(nch)):
        return R.load_features(rows, folder)
    return R.features(rows, folder, ev, Image, ImageFilter, Swin, thr, cols)


# ---------------------------------------------------------------- heads

def wts(y, power):
    n = pd.Series(y).map(pd.Series(y).value_counts()).to_numpy(float) ** -power
    return n / n.mean()


def fit_ebm(ref, Xtr, y, names, group_of, r5, restrict, power):
    from sklearn.base import clone
    params = {"feature_names": names, "interactions": 3}
    if restrict:
        params["exclude"] = [(i, j) for i, j in combinations(range(len(names)), 2)
                             if {group_of[names[i]], group_of[names[j]]} not in r5.ALLOWED]
    m = clone(ref).set_params(**params)
    m.fit(Xtr, y, sample_weight=wts(y, power))
    return m


def fit_img(x, y, power):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if power == 1:
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42))
        lr.fit(x, y)
    else:
        w = wts(y, power)
        cw = {c: float(w[y == c][0]) for c in set(y)}
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight=cw, max_iter=1000, random_state=42))
        lr.fit(x, y)
    return lr


# ---------------------------------------------------------------- pilot / smoke (training images only)

def protocol_cfg():
    p = OUT / "protocol.json"
    if not p.exists():
        raise SystemExit("protocol.json missing: the amendment has not fixed the cap rule yet")
    return jread(p)


def stage_pilot():
    WORK.mkdir(exist_ok=True)
    log("=== run 111 pilot (training images only) ===")
    manifest()
    ev, Image, ImageFilter, Swin = R.setup()
    R.check_frozen(ev)
    cfg = jread(ev.LEAD / "config.json")
    schema, thr = cfg["schema"], cfg["noise_threshold"]
    cols = R.lib_columns(ev)
    a = arms()
    tr = a["zl2"]["train"].sample(600, random_state=7).sort_values("member").reset_index(drop=True)
    tr["zip"] = "zl2"
    first, rest = tr.iloc[:200].reset_index(drop=True), tr.iloc[200:].reset_index(drop=True)
    t0 = time.time()
    f1 = R.features(first, WORK / "pilot_a", ev, Image, ImageFilter, Swin, thr, cols)
    t_a = time.time() - t0
    t0 = time.time()
    f2 = R.features(rest, WORK / "pilot_b", ev, Image, ImageFilter, Swin, thr, cols)
    t_b = time.time() - t0
    fe = {k: np.concatenate([f1[k], f2[k]]) for k in f1}
    models = ev.load_models()
    est = ev.prior.forecast(models["ensemble"], fe["x"], fe["direct"])
    y = tr.cls.to_numpy()
    r5 = R.r105()
    ref = models["bundle"]["LIB_R4"]
    out = {"seconds_per_crop_first200": round(t_a / 200, 4), "seconds_per_crop_next400": round(t_b / 400, 4),
           "mean_pixels_first600": None, "library_nan_rate": float(np.isnan(fe["L"]).mean()), "failed": int(fe["failed"].sum()), "ebm_fits": []}
    with zipfile.ZipFile(Z2_ZIP) as z:
        px = [np.prod(Image.open(z.open(m)).size) for m in tr.member.iloc[:100]]
    out["mean_pixels_first600"] = float(np.mean(px))
    for rows in (300, 600):
        idx = np.arange(rows)
        Xtr, _, names, g, _ = R.build_inputs("v2", est[idx], fe["L"][idx], fe["x"][idx], est[:5], fe["L"][:5], fe["x"][:5], schema, cols, r5)
        t1 = time.time()
        fit_ebm(ref, Xtr, y[idx], names, g, r5, True, 1)
        te = time.time() - t1
        t2 = time.time()
        fit_img(fe["x"][idx], y[idx], 1)
        out["ebm_fits"].append({"rows": rows, "classes": int(len(set(y[idx]))), "ebm_seconds": round(te, 1), "logreg_seconds": round(time.time() - t2, 1)})
        log("pilot fit", out["ebm_fits"][-1])
    r1, r2 = out["ebm_fits"]
    exp = float(np.clip(np.log(r2["ebm_seconds"] / r1["ebm_seconds"]) / np.log(2), 1.0, 1.5))
    out["scaling_exponent_ebm"] = round(exp, 2)
    per = max(out["seconds_per_crop_first200"], out["seconds_per_crop_next400"])
    n_uniq = len(unique_rows([a["zl"]["train"], a["zl2"]["train"], a["zl"]["test"], a["zl2"]["test"], a["zl2"]["ood"]]))
    out["unique_images_all"] = int(n_uniq)
    for cap in (None, 1500):
        a2 = arms(cap)
        n_tr = {k: len(v["train"]) for k, v in a2.items()}
        uniq = len(unique_rows([a2["zl"]["train"], a2["zl2"]["train"], a2["zl"]["test"], a2["zl2"]["test"], a2["zl2"]["ood"]]))
        feat = uniq * per
        fits = 0.0
        for arm, n in n_tr.items():
            one = r2["ebm_seconds"] * (n / r2["rows"]) ** exp * (1 if arm == "zl2" else 1)
            fits += 5 * one + 2 * r2["logreg_seconds"] * (n / r2["rows"]) ** 1.2 + 0  # 5 EBM fits (V2, LIB-D, LIB-R4, 2 sqrt), 2 image-only fits
        out[f"cap_{cap}"] = {"train_rows": n_tr, "unique_images": int(uniq), "features_h": round(feat / 3600, 2), "fits_h": round(fits / 3600, 2),
                             "projected_total_h": round((feat + fits) / 3600, 2)}
    out["rule"] = "projected_total_h with no cap > 10 -> cap ZooLake2 training at 1500 per class"
    jwrite(OUT / "pilot.json", out)
    log("PILOT", json.dumps(out))


def stage_smoke():
    log("=== run 111 smoke (training crops only) ===")
    ev, Image, ImageFilter, Swin = R.setup()
    cfg = jread(ev.LEAD / "config.json")
    a = arms(protocol_cfg()["cap"])
    s = pd.concat([a["zl"]["train"].sample(25, random_state=0), a["zl2"]["train"].sample(25, random_state=0)]).sort_values("member").reset_index(drop=True)
    fe = R.features(s, WORK / "smoke_features", ev, Image, ImageFilter, Swin, cfg["noise_threshold"], R.lib_columns(ev), workers=2)
    rep = {"n": len(s), "failed": int(fe["failed"].sum()), "x_shape": list(fe["x"].shape), "L_shape": list(fe["L"].shape),
           "library_nan_rate": float(np.isnan(fe["L"]).mean()), "finite_x": bool(np.isfinite(fe["x"]).all())}
    jwrite(WORK / "smoke_report.json", rep)
    log("SMOKE OK", json.dumps(rep))


# ---------------------------------------------------------------- scoring primitives

def confusion(y_i, p_i, C):
    return np.bincount(y_i * C + p_i, minlength=C * C).reshape(C, C).astype(float)


def cm_stats(K):
    """K: confusion (true rows, pred cols). macro_f1 over classes with a true or predicted image; macro_f1_all over all classes."""
    tp, t, p = np.diag(K), K.sum(1), K.sum(0)
    den = t + p
    f1 = np.divide(2 * tp, den, out=np.zeros_like(den), where=den > 0)
    rec = np.divide(tp, t, out=np.zeros_like(t), where=t > 0)
    return {"macro_f1": float(f1[den > 0].mean()), "macro_f1_all": float(f1.mean()), "accuracy": float(tp.sum() / max(K.sum(), 1)),
            "balanced_accuracy": float(rec[t > 0].mean()), "bray_curtis": float(np.abs(p - t).sum() / max((p + t).sum(), 1)),
            "nmae": float(np.abs(p - t).sum() / max(t.sum(), 1))}, f1, rec


def stats_vec(K):
    s, _, _ = cm_stats(K)
    return s


METRICS = ("macro_f1", "accuracy", "balanced_accuracy")


def boot_id(y_i, P, C, draws=2000, seed=42):
    """Paired image bootstrap: same resampled indices for every model. P: {model: pred_idx}."""
    rng = np.random.default_rng(seed)
    n = len(y_i)
    res = {m: {k: np.empty(draws) for k in METRICS} for m in P}
    for d in range(draws):
        idx = rng.integers(0, n, n)
        for m, p in P.items():
            s = stats_vec(confusion(y_i[idx], p[idx], C))
            for k in METRICS:
                res[m][k][d] = s[k]
    return res


def boot_ood_cells(Kc, models, draws=2000, seed=42):
    """Cluster bootstrap over cells. Kc[m]: array (cells, C, C). Returns draws of macro-OOD and micro-OOD statistics."""
    rng = np.random.default_rng(seed)
    ncell = next(iter(Kc.values())).shape[0]
    percell = {m: [[stats_vec(Kc[m][c])[k] for c in range(ncell)] for k in METRICS] for m in models}
    res = {m: {f"{kind}_{k}": np.empty(draws) for kind in ("macro", "micro") for k in METRICS} for m in models}
    for d in range(draws):
        idx = rng.integers(0, ncell, ncell)
        for m in models:
            tot = stats_vec(Kc[m][idx].sum(0))
            for j, k in enumerate(METRICS):
                res[m][f"macro_{k}"][d] = np.mean(np.asarray(percell[m][j])[idx])
                res[m][f"micro_{k}"][d] = tot[k]
    return res


def boot_ood_images(cell_y, cell_P, C, models, draws=2000, seed=44):
    """Image bootstrap within each cell (cells fixed)."""
    rng = np.random.default_rng(seed)
    res = {m: {f"{kind}_{k}": np.empty(draws) for kind in ("macro", "micro") for k in METRICS} for m in models}
    for d in range(draws):
        idxs = [rng.integers(0, len(y), len(y)) for y in cell_y]
        for m in models:
            Ks = [confusion(y[i], cell_P[m][c][i], C) for c, (y, i) in enumerate(zip(cell_y, idxs))]
            per = [stats_vec(K) for K in Ks]
            tot = stats_vec(np.sum(Ks, 0))
            for k in METRICS:
                res[m][f"macro_{k}"][d] = np.mean([p[k] for p in per])
                res[m][f"micro_{k}"][d] = tot[k]
    return res


def ci(v):
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def summarise(res, models, pairs):
    one = {m: {k: ci(res[m][k]) for k in res[m]} for m in models}
    diff = {f"{a}_minus_{b}": {k: ci(res[a][k] - res[b][k]) for k in res[a]} for a, b in pairs}
    return one, diff


# ---------------------------------------------------------------- fit + score one arm

MODEL_SPECS = [("V2", "v2", True, 1), ("LIB_D", "lib_d", True, 1), ("R4", "r4", False, 1), ("IMG", None, None, 1),
               ("V2_sqrt", "v2", True, .5), ("LIB_D_sqrt", "lib_d", True, .5), ("IMG_sqrt", None, None, .5)]
PAIRS = [("V2", "IMG"), ("LIB_D", "IMG"), ("V2", "LIB_D"), ("R4", "IMG"), ("V2_sqrt", "IMG_sqrt"), ("LIB_D_sqrt", "IMG_sqrt")]


def fit_arm(arm, tr, te, od, F, ev, models, schema, cols):
    """F: dict md5 -> row index into features matrices (F['x'], F['direct'], F['L'], F['est'])."""
    import joblib
    r5 = R.r105()
    ref = models["bundle"]["LIB_R4"]
    pf = WORK / f"preds_{arm}.npz"
    if pf.exists():
        return
    (WORK / "models").mkdir(exist_ok=True)
    ix = lambda df: np.array([F["idx"][m] for m in df.md5])  # noqa: E731
    itr, ite = ix(tr), ix(te)
    iod = ix(od) if od is not None else None
    ok = ~F["failed"]
    keep = ok[itr]
    log(arm, "failed dropped from training", int((~keep).sum()), "test", int((~ok[ite]).sum()), "ood", 0 if iod is None else int((~ok[iod]).sum()))
    tr, itr = tr[keep].reset_index(drop=True), itr[keep]
    te, ite = te[ok[ite]].reset_index(drop=True), ite[ok[ite]]
    if od is not None:
        od, iod = od[ok[iod]].reset_index(drop=True), iod[ok[iod]]
    y = tr.cls.to_numpy()
    classes = sorted(set(y))
    sets = {"test": ite, **({"ood": iod} if iod is not None else {})}
    preds, probas = {}, {}
    for tag, kind, restrict, power in MODEL_SPECS:
        t0 = time.time()
        if kind is None:
            lr = fit_img(F["x"][itr], y, power)
            assert list(lr.classes_) == classes
            joblib.dump(lr, WORK / "models" / f"{arm}_{tag}.joblib", compress=3)
            for s, ii in sets.items():
                probas[f"{tag}_{s}"] = lr.predict_proba(F["x"][ii])
        else:
            Xtr, Xs, names, g = None, {}, None, None
            # build_inputs fits Ridge/PCA on the training rows and transforms one evaluation set; run once per set, refit is deterministic
            outs = []
            for s, ii in sets.items():
                a_, b_, names, g, aux = R.build_inputs(kind, F["est"][itr], F["L"][itr], F["x"][itr], F["est"][ii], F["L"][ii], F["x"][ii], schema, cols, r5)
                Xtr = a_
                Xs[s] = b_
            m = fit_ebm(ref, Xtr, y, names, g, r5, restrict, power)
            r5.check_binning(m, Xtr)
            assert list(m.classes_) == classes
            joblib.dump({"model": m, "names": names, "aux": aux}, WORK / "models" / f"{arm}_{tag}.joblib", compress=3)
            for s in sets:
                probas[f"{tag}_{s}"] = m.predict_proba(Xs[s])
            log(arm, tag, "terms", len(m.term_features_), "columns", len(names))
        log(f"{arm} fit {tag} done in {time.time() - t0:.0f}s")
    np.savez(WORK / f"preds_{arm}.partial.npz", classes=np.array(classes), **{f"proba_{k}": v.astype(np.float32) for k, v in probas.items()})
    os.replace(WORK / f"preds_{arm}.partial.npz", pf)
    te.to_csv(WORK / f"{arm}_test_rows.csv", index=False)
    if od is not None:
        od.to_csv(WORK / f"{arm}_ood_rows.csv", index=False)
    tr[["member", "cls", "md5"]].to_csv(WORK / f"{arm}_train_rows_used.csv", index=False)


def score_arm(arm, ev):
    log(f"=== scoring {arm} ===")
    P = np.load(WORK / f"preds_{arm}.npz", allow_pickle=False)
    classes = P["classes"].tolist()
    C = len(classes)
    cidx = {c: i for i, c in enumerate(classes)}
    te = pd.read_csv(WORK / f"{arm}_test_rows.csv", keep_default_na=False, dtype=str)
    names = [t[0] for t in MODEL_SPECS]
    out = {"classes": classes, "n_classes": C, "test": {}, "models": names}
    y_te = np.array([cidx[c] for c in te.cls])
    pr = {m: P[f"proba_{m}_test"].astype(np.float64) for m in names}
    pi = {m: pr[m].argmax(1) for m in names}
    t = {"n": int(len(te)), "per_model": {}}
    for m in names:
        s, f1, rec = cm_stats(confusion(y_te, pi[m], C))
        s.update(ev.calibration(te.cls.to_numpy(), pr[m], classes))
        s["per_class_f1"] = {c: round(float(f1[i]), 4) for i, c in enumerate(classes)}
        s["per_class_recall"] = {c: round(float(rec[i]), 4) for i, c in enumerate(classes)}
        t["per_model"][m] = s
        log(arm, "test", m, {k: round(s[k], 4) for k in ("macro_f1", "accuracy", "balanced_accuracy", "ece_15")})
    res = boot_id(y_te, pi, C)
    one, diff = summarise(res, names, PAIRS)
    for m in names:
        t["per_model"][m]["image_bootstrap_ci"] = one[m]
    t["paired"] = {k: {"point": {s: t["per_model"][k.split("_minus_")[0]][s] - t["per_model"][k.split("_minus_")[1]][s] for s in METRICS},
                       "image_bootstrap_ci": v} for k, v in diff.items()}
    t["test_counts"] = te.cls.value_counts().sort_index().to_dict()
    out["test"] = t
    pred_df = te[["member", "cls"]].copy()
    for m in names:
        pred_df[f"pred_{m}"] = np.asarray(classes)[pi[m]]
    pred_df.to_csv(OUT / f"predictions_{arm}_test.csv", index=False)
    if arm == "zl2":
        od = pd.read_csv(WORK / "zl2_ood_rows.csv", keep_default_na=False, dtype=str)
        y_od = np.array([cidx[c] for c in od.cls])
        cells = sorted(od.cell.unique(), key=lambda c: int(c.replace("OOD", "")))
        prO = {m: P[f"proba_{m}_ood"].astype(np.float64) for m in names}
        piO = {m: prO[m].argmax(1) for m in names}
        cell_idx = [np.flatnonzero((od.cell == c).to_numpy()) for c in cells]
        Kc = {m: np.stack([confusion(y_od[ii], piO[m][ii], C) for ii in cell_idx]) for m in names}
        ood = {"n": int(len(od)), "cells": cells, "n_per_cell": {c: int(len(ii)) for c, ii in zip(cells, cell_idx)}, "per_model": {}}
        for m in names:
            percell = [cm_stats(Kc[m][i])[0] for i in range(len(cells))]
            micro, f1, rec = cm_stats(Kc[m].sum(0))
            macro = {k: float(np.mean([p[k] for p in percell])) for k in percell[0]}
            cal = ev.calibration(od.cls.to_numpy(), prO[m], classes)
            ood["per_model"][m] = {"macro_ood": macro, "micro_ood": micro, "micro_calibration": cal,
                                   "per_cell": {c: percell[i] for i, c in enumerate(cells)},
                                   "per_class_f1_merged": {c: round(float(f1[i]), 4) for i, c in enumerate(classes)},
                                   "per_class_recall_merged": {c: round(float(rec[i]), 4) for i, c in enumerate(classes)}}
            log(arm, "ood", m, {"macro_f1_macroOOD": round(macro["macro_f1"], 4), "macro_f1_microOOD": round(micro["macro_f1"], 4),
                                "acc_micro": round(micro["accuracy"], 4)})
        cl = boot_ood_cells(Kc, names)
        cell_y = [y_od[ii] for ii in cell_idx]
        cell_P = {m: [piO[m][ii] for ii in cell_idx] for m in names}
        im = boot_ood_images(cell_y, cell_P, C, names)
        for tag, resx in (("cell_bootstrap_ci", cl), ("image_bootstrap_ci", im)):
            one, diff = summarise(resx, names, PAIRS)
            for m in names:
                ood["per_model"][m][tag] = one[m]
            ood.setdefault("paired", {})
            for k, v in diff.items():
                ood["paired"].setdefault(k, {"point": {}})[tag] = v
        for k in ood["paired"]:
            a, b = k.split("_minus_")
            ood["paired"][k]["point"] = {f"{kind}_{s}": ood["per_model"][a][f"{kind}_ood"][s] - ood["per_model"][b][f"{kind}_ood"][s]
                                         for kind in ("macro", "micro") for s in METRICS}
        out["ood"] = ood
        pd_ = od[["member", "cls", "cell"]].copy()
        for m in names:
            pd_[f"pred_{m}"] = np.asarray(classes)[piO[m]]
        pd_.to_csv(OUT / "predictions_zl2_ood.csv", index=False)
    return out


# ---------------------------------------------------------------- chain

def main():
    t0 = time.time()
    WORK.mkdir(exist_ok=True)
    if not (OUT / "AMENDMENT.md").exists():
        raise SystemExit("AMENDMENT.md missing")
    cap = protocol_cfg()["cap"]
    log("=== run 111 chain, ZooLake2 training cap", cap, "===")
    cfgp = OUT / "config.json"
    if not cfgp.exists():
        jwrite(cfgp, {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "cap": cap, "seed": 42,
                      "run111_py_sha256": sha(OUT / "run111.py"), "amendment_sha256": sha(OUT / "AMENDMENT.md"),
                      "protocol_sha256": sha(PROTOCOL), "hashes": jread(WORK / "hashes.json"), "manifest": jread(WORK / "manifest_stats.json")})
    manifest()
    ev, Image, ImageFilter, Swin = R.setup()
    R.check_frozen(ev)
    cfg = jread(ev.LEAD / "config.json")
    schema, thr = cfg["schema"], cfg["noise_threshold"]
    cols = R.lib_columns(ev)
    a = arms(cap)
    jwrite(WORK / "arms_stats.json", {k: v["stats"] for k, v in a.items()})
    trainA = unique_rows([a["zl"]["train"], a["zl2"]["train"]])
    fA = feats(trainA, "features_train", ev, Image, ImageFilter, Swin, thr, cols)
    log("train features done", len(trainA), f"{time.time() - t0:.0f}s")
    evalB = unique_rows([a["zl"]["test"], a["zl2"]["test"], a["zl2"]["ood"]])
    evalB = evalB[~evalB.md5.isin(set(trainA.md5))].reset_index(drop=True)
    fB = feats(evalB, "features_eval", ev, Image, ImageFilter, Swin, thr, cols)
    log("test/OOD features done", len(evalB), f"{time.time() - t0:.0f}s")
    allrows = pd.concat([trainA, evalB]).reset_index(drop=True)
    F = {k: np.concatenate([fA[k], fB[k]]) for k in fA}
    F["idx"] = {m: i for i, m in enumerate(allrows.md5)}
    models = ev.load_models()
    F["est"] = ev.prior.forecast(models["ensemble"], F["x"], F["direct"])
    for arm in ("zl", "zl2"):
        fit_arm(arm, a[arm]["train"], a[arm]["test"], a[arm]["ood"], F, ev, models, schema, cols)
    metrics = {"arms_stats": {k: v["stats"] for k, v in a.items()}, "published_context": {
        "zoolake_feature_MLP_macro_f1_mean_4_seeds": 0.75, "zoolake_feature_MLP_best_seed": 0.768, "zoolake_MLP_ensemble_avg": 0.762,
        "zoolake_ensemble_accuracy": 0.927, "BEsT_macro_OOD_f1": 0.610, "BEsT_micro_OOD_f1": 0.761, "BEsT_accuracy_micro_macro": [0.829, 0.832]},
        "library_nan_rate": float(np.isnan(F["L"]).mean()), "noise_gated_share": float(F["gated"].mean())}
    for arm in ("zl", "zl2"):
        metrics[arm] = score_arm(arm, ev)
    jwrite(OUT / "metrics.json", metrics)
    log("DONE", {arm: {m: round(metrics[arm]["test"]["per_model"][m]["macro_f1"], 4) for m in ("V2", "LIB_D", "IMG")} for arm in ("zl", "zl2")},
        "OOD macro-OOD macro-F1", {m: round(metrics["zl2"]["ood"]["per_model"][m]["macro_ood"]["macro_f1"], 4) for m in ("V2", "LIB_D", "IMG")})
    log("chain finished", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    mp.freeze_support()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"manifest": manifest, "pilot": stage_pilot, "smoke": stage_smoke, "all": main}.get(cmd, lambda: print(__doc__))()
