"""Run 110: plankton-only WHOI 2014 temporal benchmark (see AMENDMENT.md, written before any 2014 image is decoded).

  run.py manifest   names + md5 of both zips -> cohort files (no image decoded)
  run.py pilot      training-only timing pilot (front end, library, EBM fit scaling) -> pilot.json
  run.py smoke      50 training crops through the front end (after the amendment)
  run.py all        resumable chain: features(train) -> features(test 2014) -> fit -> score -> report data
Run with -I -B. Earlier run folders are read-only inputs. Every joblib load is of a file this run or the frozen project wrote.
"""

import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ROOT = RUNS.parents[2]
WORK = OUT / "work"
Z14 = ROOT / "external_data/WHOI_Kaggle_2014/whoi_plankton_2014_kaggle.zip"
ZALL = ROOT / "external_data/WHOI_Kaggle_all/whoi_plankton_kaggle_v2.zip"
ZIPS = {"2014": Z14, "all": ZALL}
M100 = RUNS / "100_whoi_crosssite/members.csv"
EV_PATH = RUNS / "097_reserved_test/evaluate.py"
FROZEN097 = RUNS / "097_reserved_test/frozen.json"
R108 = RUNS / "108_lib_r4_v2_freeze"
PROTOCOL = RUNS / "109_phase_c_protocols/PROTOCOL_WHOI2014.md"
LOG = OUT / "run_log.txt"
CHUNK, LIB_CHUNK, WORKERS, AHEAD = 512, 256, 6, 3
NOT_PLANKTON = {"mix", "detritus"}
MIN_TRAIN = 30
BIN_RE = re.compile(r"^(IFCB\d+_(\d{4})_(\d{3})_\d{6})_(\d+)\.png$")
KD = 4
SWAP_NAME = "qc_log_major_px"


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def jwrite(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def jread(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def protocol():
    p = OUT / "protocol.json"
    if not p.exists():
        raise SystemExit("protocol.json missing: the amendment has not fixed the cap yet")
    return jread(p)


# ---------------------------------------------------------------- manifest and cohort (names and byte hashes only)

def scan_train():
    cache = WORK / "train_members.csv"
    if cache.exists():
        return pd.read_csv(cache, keep_default_na=False, dtype=str)
    recs = []
    with zipfile.ZipFile(ZALL) as z:
        for i, info in enumerate(z.infolist()):
            if info.is_dir() or not info.filename.lower().endswith(".png"):
                continue
            parts = info.filename.replace("\\", "/").split("/")
            m = BIN_RE.match(parts[-1])
            if not m or int(m.group(2)) > 2013:
                continue
            with z.open(info) as h:
                md5 = hashlib.md5(h.read()).hexdigest()
            recs.append({"member": info.filename, "folder": parts[-2], "bin": m.group(1), "year": m.group(2),
                         "day": m.group(3), "md5": md5})
            if len(recs) % 50000 == 0:
                log("hashed train members", len(recs))
    df = pd.DataFrame(recs)
    df.to_csv(cache, index=False)
    return df


def build_cohort():
    WORK.mkdir(exist_ok=True)
    done = WORK / "cohort_stats.json"
    if done.exists():
        return
    log("hashing zips (SHA-256)")
    meta = {"zip2014_sha256": sha(Z14), "zipall_sha256": sha(ZALL), "protocol_sha256": sha(PROTOCOL),
            "zip2014_bytes": Z14.stat().st_size, "zipall_bytes": ZALL.stat().st_size}
    jwrite(WORK / "hashes.json", meta)
    log("hashes", meta)
    tr = scan_train()
    te = pd.read_csv(M100, keep_default_na=False, dtype=str)  # run 100 cache: member, folder, file, bin, year, md5 (2014 zip)
    te = te.sort_values("member").reset_index(drop=True)
    assert len(te) == 329832 and set(te.year) == {"2014"}, (len(te), set(te.year))
    te["day"] = te["bin"].str.split("_").str[2]
    st = {"train_members_2006_2013": int(len(tr)), "test_members_2014": int(len(te))}
    # ---- training duplicates (same label keep first by sorted path; conflicting labels drop all)
    tr = tr.sort_values("member").reset_index(drop=True)
    drop = set()
    conflict = same = 0
    for md5, g in tr[tr.duplicated("md5", keep=False)].groupby("md5"):
        if g.folder.nunique() > 1:
            conflict += 1
            drop.update(g.index)
        else:
            same += 1
            drop.update(g.index[1:])
    st.update({"train_dup_same_label_groups": same, "train_dup_conflict_groups": conflict, "train_dropped_dups": len(drop)})
    tr = tr[~tr.index.isin(drop)]
    # ---- training rows whose bytes occur in the 2014 zip (any folder) are dropped from training
    leak = tr.md5.isin(set(te.md5))
    st["train_dropped_hash_in_2014_zip"] = int(leak.sum())
    tr = tr[~leak].reset_index(drop=True)
    # ---- test: plankton only; duplicate handling over the whole 2014 zip
    dropt = set()
    tconf = tsame = 0
    for md5, g in te[te.duplicated("md5", keep=False)].groupby("md5"):
        pl = g[~g.folder.isin(NOT_PLANKTON)]
        if pl.empty:
            continue
        if g.folder.nunique() > 1:
            tconf += 1
            dropt.update(pl.index)
        else:
            tsame += 1
            dropt.update(pl.index[1:])
    st.update({"test_dup_same_label_groups": tsame, "test_dup_conflict_groups": tconf, "test_dropped_dups": len(dropt)})
    tp = te[~te.folder.isin(NOT_PLANKTON) & ~te.index.isin(dropt)].reset_index(drop=True)
    st["test_plankton_after_dedup"] = int(len(tp))
    st["test_mix_detritus_excluded"] = int(te.folder.isin(NOT_PLANKTON).sum())
    # ---- class set
    ntr, nte = tr.folder.value_counts(), tp.folder.value_counts()
    elig = sorted(c for c in ntr.index if ntr[c] >= MIN_TRAIN and nte.get(c, 0) >= 1)
    st["eligible_classes"] = elig
    st["n_eligible_classes"] = len(elig)
    st["train_counts_after_dedup"] = {c: int(ntr[c]) for c in sorted(ntr.index)}
    st["test_counts_after_dedup"] = {c: int(nte[c]) for c in sorted(nte.index)}
    st["classes_train_only_or_below_30"] = sorted(c for c in ntr.index if c not in elig)
    st["unseen_test_folders"] = {c: int(nte[c]) for c in sorted(nte.index) if c not in elig}
    tr[["member", "folder", "bin", "year", "day", "md5"]].to_csv(WORK / "train_clean.csv", index=False)
    tp[["member", "folder", "file", "bin", "year", "day", "md5"]].to_csv(WORK / "test_plankton.csv", index=False)
    jwrite(done, st)
    log("cohort", json.dumps({k: v for k, v in st.items() if not isinstance(v, (list, dict))}), "classes", len(elig))


def train_pool(cap):
    """Seeded per-class cap over eligible classes (pandas.sample, seed 42), sorted by member."""
    st = jread(WORK / "cohort_stats.json")
    tr = pd.read_csv(WORK / "train_clean.csv", keep_default_na=False, dtype=str)
    tr = tr[tr.folder.isin(st["eligible_classes"])].sort_values("member")
    parts = []
    for c, g in tr.groupby("folder", sort=True):
        parts.append(g.sample(cap, random_state=42) if len(g) > cap else g)
    pool = pd.concat(parts).sort_values("member").reset_index(drop=True)
    pool["zip"] = "all"
    return pool


def test_set():
    te = pd.read_csv(WORK / "test_plankton.csv", keep_default_na=False, dtype=str)
    te["zip"] = "2014"
    return te.sort_values("member").reset_index(drop=True)


# ---------------------------------------------------------------- front end and library (same operations as run 100)

def setup():
    import torch  # noqa: F401
    from PIL import Image, ImageFilter
    from torchvision.models import Swin_T_Weights
    spec = importlib.util.spec_from_file_location("ev110", EV_PATH)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev, Image, ImageFilter, Swin_T_Weights


def check_frozen(ev):
    bad = []
    for rel, h in jread(FROZEN097)["files"].items():
        if not rel.startswith("DATA_ROOT/") and ev.sha(ROOT / rel) != h:
            bad.append(rel)
    if bad:
        raise SystemExit(f"frozen 097 files changed: {bad}")
    fr = jread(R108 / "frozen.json")
    bad = [rel for rel, h in fr["files"].items() if sha(ROOT / rel) != h]
    if bad:
        raise SystemExit(f"run 108 frozen files changed: {bad}")
    log("frozen checks ok: 097", len(jread(FROZEN097)["files"]), "108", len(fr["files"]))


def lib_columns(ev):
    b = ev.joblib.load(ev.R096 / "models.joblib")  # frozen project bundle
    return list(b["library_columns"]) + [SWAP_NAME]


def features(rows, folder, ev, Image, ImageFilter, Swin_T_Weights, threshold, cols, workers=WORKERS):
    """Chunked, resumable: Swin features, direct measurements, library columns. Library jobs run ahead in a pool."""
    folder.mkdir(parents=True, exist_ok=True)
    prior = ev.prior
    net = prior.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    smoother = ImageFilter.GaussianBlur(.6)
    n = len(rows)
    starts = list(range(0, n, CHUNK))
    items = list(zip(rows.zip.tolist(), rows.member.tolist()))
    ctx = mp.get_context("spawn")
    sys.path.insert(0, str(OUT))
    import libworker110
    pool = ctx.Pool(workers, initializer=libworker110.init,
                    initargs=(str(ev.LIBRARY), str(ev.STEP3), {k: str(v) for k, v in ZIPS.items()}, cols))
    zs = {k: zipfile.ZipFile(p) for k, p in ZIPS.items()}
    futs = {}

    def submit(c):
        s = starts[c]
        blk = items[s:s + CHUNK]
        futs[c] = [pool.apply_async(libworker110.work, (blk[i:i + LIB_CHUNK],)) for i in range(0, len(blk), LIB_CHUNK)]

    todo = [c for c in range(len(starts)) if not (folder / f"chunk_{c:04d}.npz").exists()]
    nxt = 0
    try:
        for c in todo[:AHEAD]:
            submit(c)
            nxt += 1
        for k, c in enumerate(todo):
            s = starts[c]
            block = rows.iloc[s:s + CHUNK]
            xs, ds, gs, fs = [], [], [], []
            for b in range(0, len(block), 8):
                images, ok = [], []
                for row in block.iloc[b:b + 8].itertuples(index=False):
                    try:
                        with zs[row.zip].open(row.member) as stream, Image.open(stream) as im:
                            images.append(im.convert("L"))
                        ok.append(True)
                    except Exception as e:
                        log("load failure", row.member, repr(e))
                        images.append(Image.new("L", (64, 64), 128))
                        ok.append(False)
                try:
                    xs.append(prior.encode(images, net, transform))
                except Exception as e:
                    log("batch encode failure, retrying singly", repr(e))
                    one = []
                    for j, im in enumerate(images):
                        try:
                            one.append(prior.encode([im], net, transform))
                        except Exception as e2:
                            log("encode failure", block.member.iloc[b + j], repr(e2))
                            ok[j] = False
                            one.append(prior.encode([Image.new("L", (64, 64), 128)], net, transform))
                    xs.append(np.concatenate(one))
                for j, (image, good) in enumerate(zip(images, ok)):
                    try:
                        use = bool(prior.noise_estimate(image) > threshold)
                        tile = image.filter(smoother) if use else image
                        d = np.r_[prior.measure(tile).image_values, prior.symmetry(image)]
                    except Exception as e:
                        log("measurement failure", block.member.iloc[b + j], repr(e))
                        use, good = False, False
                        d = np.zeros(ds[0].shape if ds else 7)
                    ds.append(np.asarray(d, dtype=np.float64))
                    gs.append(use)
                    fs.append(not good)
            L = np.full((len(block), len(cols)), np.nan)
            lf = np.zeros(len(block), bool)
            pos = 0
            for f in futs.pop(c):
                x, fl, msgs = f.get()
                L[pos:pos + len(x)], lf[pos:pos + len(x)] = x, fl
                pos += len(x)
                for m in msgs:
                    log("library failure", m)
            assert pos == len(block)
            if nxt < len(todo):
                submit(todo[nxt])
                nxt += 1
            tmp = folder / f"chunk_{c:04d}.partial.npz"
            np.savez(tmp, member=block.member.to_numpy(dtype=str), x=np.concatenate(xs), direct=np.asarray(ds),
                     gated=np.asarray(gs), failed=np.asarray(fs) | lf, L=L)
            os.replace(tmp, folder / f"chunk_{c:04d}.npz")
            log(f"chunk {c + 1}/{len(starts)} done ({s + len(block)}/{n}) [{folder.name}]")
    finally:
        pool.terminate()
    return load_features(rows, folder)


def load_features(rows, folder):
    parts = []
    for c, s in enumerate(range(0, len(rows), CHUNK)):
        with np.load(folder / f"chunk_{c:04d}.npz", allow_pickle=False) as z:
            if z["member"].tolist() != rows.member.iloc[s:s + CHUNK].tolist():
                raise ValueError(f"chunk {c} does not match the cohort order")
            parts.append({k: z[k] for k in ("x", "direct", "gated", "failed", "L")})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ---------------------------------------------------------------- matrices, heads

def r105():
    """Run 105 module, imported read-only (for `group`, ALLOWED, check_binning)."""
    s = importlib.util.spec_from_file_location("r105_110", RUNS / "105_glass_box_ablation/run.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def weights(y):
    w = pd.Series(y).map(pd.Series(y).value_counts()).to_numpy(float) ** -1
    return w / w.mean()


def build_inputs(kind, est_tr, L_tr, x_tr, est_te, L_te, x_te, schema, lcols, r5):
    """Matrices for one recipe. est_*: 23 columns (16 estimates + 7 direct). L_*: library columns (23 + qc swap column)
    with NaN kept. Fill medians, Ridge(alpha=1) and PCA(4, random_state=42) are fitted on the training pool only."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    L23_tr, L23_te = L_tr[:, :-1], L_te[:, :-1]
    qc_tr, qc_te = L_tr[:, -1], L_te[:, -1]
    med = np.nanmedian(L23_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    mq = float(np.nanmedian(qc_tr))
    f = lambda A, m: np.where(np.isnan(A), m, A)  # noqa: E731
    Ltr, Lte = f(L23_tr, med), f(L23_te, med)
    qtr, qte = f(qc_tr, mq), f(qc_te, mq)
    feret = schema.index("FeretDiameter")
    lnames = list(lcols[:-1])
    if kind == "v2":
        a, b = est_tr.copy(), est_te.copy()
        a[:, feret], b[:, feret] = qtr, qte
        names = [SWAP_NAME if i == feret else n for i, n in enumerate(schema)] + lnames
        N_tr, N_te = np.column_stack((a, Ltr)), np.column_stack((b, Lte))
    elif kind == "r4":
        names = list(schema) + lnames
        N_tr, N_te = np.column_stack((est_tr, Ltr)), np.column_stack((est_te, Lte))
    elif kind == "lib_d":
        names = list(schema[16:]) + lnames
        N_tr, N_te = np.column_stack((est_tr[:, 16:], Ltr)), np.column_stack((est_te[:, 16:], Lte))
    else:
        raise ValueError(kind)
    reg = Ridge(alpha=1.0).fit(N_tr, x_tr)
    pca = PCA(KD, random_state=42).fit(x_tr - reg.predict(N_tr))
    Xtr = np.column_stack((N_tr, pca.transform(x_tr - reg.predict(N_tr))))
    Xte = np.column_stack((N_te, pca.transform(x_te - reg.predict(N_te))))
    names = names + [f"residual_{i}" for i in range(KD)]
    group_of = {c: r5.group(c) for c in names}
    if kind == "v2":
        group_of[SWAP_NAME] = r5.group("FeretDiameter")
    return Xtr, Xte, names, group_of, {"fill_median": med.tolist(), "swap_fill": mq}


def fit_ebm(ref, Xtr, y, names, group_of, r5, restrict):
    from itertools import combinations
    from sklearn.base import clone
    params = {"feature_names": names, "interactions": 3}
    if restrict:
        params["exclude"] = [(i, j) for i, j in combinations(range(len(names)), 2)
                             if {group_of[names[i]], group_of[names[j]]} not in r5.ALLOWED]
    m = clone(ref).set_params(**params)
    m.fit(Xtr, y, sample_weight=weights(y))
    return m


# WHOI counterparts of the declared monotone pairs (AMENDMENT section 6): (measurement, WHOI class, direction)
G1_WHOI = [("skel_end_pts", "Chaetoceros", 1), ("Solidity", "Chaetoceros", -1), ("Eccentricity", "Leptocylindrus", 1),
           ("Eccentricity", "Rhizosolenia", 1), ("FeretDiameter", "Pyramimonas_longicauda", -1)]


def monotonize_whoi(m, names):
    """Run 105 `monotonize` algorithm (weighted isotonic regression over the ordinary bins) on the WHOI pairs."""
    import copy
    from sklearn.isotonic import IsotonicRegression
    m = copy.deepcopy(m)
    classes = list(m.classes_)
    where = {t: i for i, t in enumerate(m.term_features_)}
    applied = []
    for meas, cls, direction in G1_WHOI:
        col = SWAP_NAME if meas == "FeretDiameter" else meas  # estimated Feret is swapped for the measurement
        if col not in names or cls not in classes or (names.index(col),) not in where:
            continue
        i = where[(names.index(col),)]
        T = np.array(m.term_scores_[i])
        s = T[1:-1, classes.index(cls)]
        w = np.asarray(m.bin_weights_[i], float)[1:-1] + 1e-12
        T[1:-1, classes.index(cls)] = IsotonicRegression(increasing=direction > 0).fit_transform(np.arange(len(s)), s, sample_weight=w)
        m.term_scores_[i] = T
        applied.append([meas, cls, direction])
    return m, applied


# ---------------------------------------------------------------- pilot (training images only)

def stage_pilot():
    WORK.mkdir(exist_ok=True)
    log("=== run 110 pilot ===")
    t0 = time.time()
    build_cohort()
    ev, Image, ImageFilter, Swin = setup()
    check_frozen(ev)
    cfg = jread(ev.LEAD / "config.json")
    schema, thr = cfg["schema"], cfg["noise_threshold"]
    cols = lib_columns(ev)
    pool = train_pool(2000)
    rng = np.random.default_rng(7)
    take = lambda per: pd.concat([g.sample(min(per, len(g)), random_state=7) for _, g in pool.groupby("folder")]  # noqa: E731
                                 ).sort_values("member").reset_index(drop=True)
    big = take(45)
    big["zip"] = "all"
    folder = WORK / "pilot_features"
    tf = time.time()
    fe = features(big, folder, ev, Image, ImageFilter, Swin, thr, cols)
    t_feat = time.time() - tf
    n = len(big)
    models = ev.load_models()
    est = ev.prior.forecast(models["ensemble"], fe["x"], fe["direct"])
    y = big.folder.to_numpy()
    r5 = r105()
    ref = models["bundle"]["LIB_R4"]
    out = {"pilot_rows": n, "classes": int(len(set(y))), "features_seconds": round(t_feat), "seconds_per_crop_features": round(t_feat / n, 4),
           "pool_cap2000": int(len(pool)), "test_plankton": int(len(test_set())), "ebm_fits": []}
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    for per in (15, 45):
        sub = np.zeros(n, bool)
        for c in set(y):
            idx = np.flatnonzero(y == c)
            sub[idx[:per]] = True
        a = np.flatnonzero(sub)
        Xtr, _, names, g, _ = build_inputs("v2", est[a], fe["L"][a], fe["x"][a], est[a[:5]], fe["L"][a[:5]], fe["x"][a[:5]], schema, cols, r5)
        t1 = time.time()
        fit_ebm(ref, Xtr, y[a], names, g, r5, True)
        te = time.time() - t1
        t2 = time.time()
        make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42)).fit(fe["x"][a], y[a])
        tl = time.time() - t2
        out["ebm_fits"].append({"rows": int(len(a)), "ebm_seconds": round(te, 1), "logreg_seconds": round(tl, 1)})
        log("pilot fit", out["ebm_fits"][-1])
    (r1, r2) = out["ebm_fits"]
    exp = np.log(r2["ebm_seconds"] / r1["ebm_seconds"]) / np.log(r2["rows"] / r1["rows"])
    exp = float(np.clip(exp, 1.0, 1.5))  # at least linear; cap the extrapolation exponent at 1.5
    lexp = float(np.clip(np.log(max(r2["logreg_seconds"], .1) / max(r1["logreg_seconds"], .1)) / np.log(r2["rows"] / r1["rows"]), 1.0, 1.5))
    out["scaling_exponent_ebm"], out["scaling_exponent_logreg"] = round(exp, 2), round(lexp, 2)
    for cap in (2000, 1000):
        p = len(train_pool(cap))
        n_te = out["test_plankton"]
        feat = (p + n_te) * out["seconds_per_crop_features"]
        ebm1 = r2["ebm_seconds"] * (p / r2["rows"]) ** exp
        lr = r2["logreg_seconds"] * (p / r2["rows"]) ** lexp
        total = feat + 3 * ebm1 + lr  # v2, LIB-R4, LIB-D heads + image-only
        out[f"cap{cap}"] = {"train_rows": int(p), "features_h": round(feat / 3600, 2), "ebm_one_fit_h": round(ebm1 / 3600, 2),
                            "logreg_h": round(lr / 3600, 2), "projected_total_h": round(total / 3600, 2)}
    out["rule"] = "projected_total_h of cap2000 > 6 -> cap 1000"
    out["wall_seconds"] = round(time.time() - t0)
    jwrite(OUT / "pilot.json", out)
    log("PILOT", json.dumps(out))


# ---------------------------------------------------------------- smoke

def stage_smoke():
    log("=== run 110 smoke (training crops only) ===")
    ev, Image, ImageFilter, Swin = setup()
    cfg = jread(ev.LEAD / "config.json")
    pool = train_pool(protocol()["cap"])
    s = pool.sample(50, random_state=0).sort_values("member").reset_index(drop=True)
    fe = features(s, WORK / "smoke_features", ev, Image, ImageFilter, Swin, cfg["noise_threshold"], lib_columns(ev), workers=2)
    rep = {"n": len(s), "failed": int(fe["failed"].sum()), "x_shape": list(fe["x"].shape), "direct_shape": list(fe["direct"].shape),
           "L_shape": list(fe["L"].shape), "library_nan_rate": float(np.isnan(fe["L"]).mean()),
           "finite_x": bool(np.isfinite(fe["x"]).all())}
    jwrite(WORK / "smoke_report.json", rep)
    log("SMOKE OK", json.dumps(rep))


if __name__ == "__main__":
    mp.freeze_support()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "manifest":
        build_cohort()
    elif cmd == "pilot":
        stage_pilot()
    elif cmd == "smoke":
        stage_smoke()
    elif cmd == "all":
        sys.path.insert(0, str(OUT))
        import chain110
        chain110.main()
    else:
        print(__doc__)
