"""Run 100: frozen-model external cross-site test on WHOI-Plankton 2014, MVCO (see AMENDMENT.md, written before any
image was decoded or scored). Adapted from run 099 run.py; scoring code paths are the same.

  run.py --smoke   50 mapped crops through the whole pipeline; no scoring, nothing written except smoke/ files
  run.py --full    the single full pass over the mapped, cleaned, eligible WHOI 2014 set

No model, threshold or library code is changed or refitted. Heavy imports stay inside functions so that spawned
library workers start fast."""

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
ZIP = ROOT / "external_data" / "WHOI_Kaggle_2014" / "whoi_plankton_2014_kaggle.zip"
ZIP_SHA256 = "4c7b540d91213a54ee3ce915d89187b00fd47d3c9b1959047e971aae8ec85f39"
EV_PATH = RUNS / "097_reserved_test" / "evaluate.py"
FROZEN = RUNS / "097_reserved_test" / "frozen.json"
LOG = OUT / "run_log.txt"
CHUNK = 512
LIB_CHUNK = 256
WORKERS = 6

MAPPING = {
    "Asterionellopsis": "Asterionellopsis_cf._glacialis",
    "Chaetoceros": "Chaetoceros_spp",
    "Leptocylindrus": "Leptocylindrus_spp",
    "Thalassionema": "Thalassionema_spp",
    "Rhizosolenia": "Proboscia_spp._Rhizosolenia_spp",
    "Prorocentrum": "Prorocentrum_redfieldii",
    "Pyramimonas_longicauda": "Pyramimonas_spp",
}
JUDGMENT_CALLS = ["Asterionellopsis_cf._glacialis", "Prorocentrum_redfieldii"]  # dropped in S1
YEAR = "2014"
MIN_CROPS = 30
CAP = 6000
FALLBACK_BELOW = 5000
BIN_RE = re.compile(r"^(IFCB\d+_(\d{4})_\d{3}_\d{6})_(\d+)\.png$")


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- cohort (no scoring)

def build_manifest():
    """Hash every PNG member (all folders), parse bins and years."""
    cache = OUT / "members.csv"
    if cache.exists():
        return pd.read_csv(cache, keep_default_na=False, dtype=str)
    recs = []
    with zipfile.ZipFile(ZIP) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".png"):
                continue  # skips the 3 Thumbs.db
            parts = info.filename.split("/")
            with z.open(info) as h:
                md5 = hashlib.md5(h.read()).hexdigest()
            m = BIN_RE.match(parts[-1])
            recs.append({"member": info.filename, "folder": parts[-2], "file": parts[-1],
                         "bin": m.group(1) if m else "", "year": m.group(2) if m else "", "md5": md5})
    df = pd.DataFrame(recs)
    df.to_csv(cache, index=False)
    return df


def clean_cohort(df):
    """Mapped 2014 cohort after exact-duplicate handling, cap, and the 30-crop rule. Returns (rows, below, stats)."""
    df = df.sort_values("member").reset_index(drop=True)
    df["med"] = df.folder.map(MAPPING).fillna("")
    stats = {"archive_images": int(len(df)), "mapped_images": int((df.med != "").sum()),
             "bad_bin_names": int((df.bin == "").sum()),
             "mapped_not_2014": int(((df.med != "") & (df.year != YEAR)).sum()),
             "mapped_by_instrument": {k: int(v) for k, v in
                                      df[df.med != ""].bin.str.split("_").str[0].value_counts().items()}}
    dup = df[df.duplicated("md5", keep=False)]
    drop, conflict_groups, same_groups = set(), 0, 0
    for md5, g in dup.groupby("md5"):
        mapped = g[g.med != ""]
        if mapped.empty:
            continue
        labels = set(g.med)  # "" counts as a distinct (excluded folder) label
        if len(labels) > 1:
            conflict_groups += 1
            drop.update(mapped.index)
        else:
            same_groups += 1
            drop.update(mapped.index[1:])
    keep = df[(df.med != "") & (df.year == YEAR) & ~df.index.isin(drop)].reset_index(drop=True)
    stats.update({"duplicate_groups_touching_mapped": conflict_groups + same_groups,
                  "same_label_groups": same_groups, "conflicting_label_groups": conflict_groups,
                  "mapped_dropped_as_duplicates": int(len(drop)),
                  "dropped_duplicate_members": sorted(df.member[list(drop)].tolist())})
    capped = {}
    parts = []
    for c, g in keep.groupby("med", sort=True):
        if len(g) > CAP:
            capped[c] = int(len(g))
            g = g.sample(CAP, random_state=42)
        parts.append(g)
    keep = pd.concat(parts).sort_values("member").reset_index(drop=True)
    counts = keep.med.value_counts()
    below = {c: int(v) for c, v in counts.items() if v < MIN_CROPS}
    stats.update({"capped_classes_original_size": capped, "cleaned_counts": {c: int(v) for c, v in counts.items()},
                  "classes_below_min_crops_removed": below})
    rows = keep[~keep.med.isin(below)].reset_index(drop=True)
    below_rows = keep[keep.med.isin(below)].reset_index(drop=True)
    stats["eligible_cohort_before_load_check"] = int(len(rows))
    return rows, below_rows, stats


# ---------------------------------------------------------------- front end and library

def front_end(rows, folder, threshold, prior, Swin_T_Weights, Image, ImageFilter):
    """Live Swin features + direct measurements, chunked and resumable (same operations as run 099 / 097 front_end)."""
    folder.mkdir(parents=True, exist_ok=True)
    net = prior.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    smoother = ImageFilter.GaussianBlur(.6)
    parts = []
    with zipfile.ZipFile(ZIP) as archive:
        for c, start in enumerate(range(0, len(rows), CHUNK)):
            path = folder / f"front_{c:03d}.npz"
            block = rows.iloc[start:start + CHUNK]
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    if z["member"].tolist() != block.member.tolist():
                        raise ValueError(f"Chunk {c} does not match the cohort order")
                    parts.append({k: z[k] for k in ("x", "direct", "gated", "failed")})
                continue
            xs, ds, gs, fs = [], [], [], []
            for b in range(0, len(block), 8):
                images, ok = [], []
                for row in block.iloc[b:b + 8].itertuples(index=False):
                    try:
                        with archive.open(row.member) as stream, Image.open(stream) as im:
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
                    for k, im in enumerate(images):
                        try:
                            one.append(prior.encode([im], net, transform))
                        except Exception as e2:
                            log("encode failure", block.member.iloc[b + k], repr(e2))
                            ok[k] = False
                            one.append(prior.encode([Image.new("L", (64, 64), 128)], net, transform))
                    xs.append(np.concatenate(one))
                for k, (image, good) in enumerate(zip(images, ok)):
                    try:
                        use = bool(prior.noise_estimate(image) > threshold)
                        tile = image.filter(smoother) if use else image
                        d = np.r_[prior.measure(tile).image_values, prior.symmetry(image)]
                    except Exception as e:
                        log("measurement failure", block.member.iloc[b + k], repr(e))
                        use, good = False, False
                        d = np.zeros(ds[0].shape if ds else 1)
                    ds.append(np.asarray(d, dtype=np.float64))
                    gs.append(use)
                    fs.append(not good)
            if len({d.shape for d in ds}) != 1:
                width = max(d.shape[0] for d in ds)
                ds = [d if d.shape[0] == width else np.zeros(width) for d in ds]
            part = {"x": np.concatenate(xs), "direct": np.asarray(ds), "gated": np.asarray(gs),
                    "failed": np.asarray(fs)}
            tmp = path.with_name(path.stem + ".partial.npz")
            np.savez(tmp, member=block.member.to_numpy(dtype=str), **part)
            os.replace(tmp, path)
            parts.append(part)
            log(f"front-end chunk {c} done ({start + len(block)}/{len(rows)})")
    return {k: np.concatenate([p[k] for p in parts]) for k in ("x", "direct", "gated", "failed")}


def submit_library(pool, rows):
    names = rows.member.tolist()
    return [pool.apply_async(sys.modules["libworker"].work, (names[i:i + LIB_CHUNK],))
            for i in range(0, len(names), LIB_CHUNK)]


def collect_library(futures, n, ncols):
    X = np.full((n, ncols), np.nan)
    failed = np.zeros(n, bool)
    pos = 0
    for i, f in enumerate(futures):
        x, fl, msgs = f.get()
        X[pos:pos + len(x)] = x
        failed[pos:pos + len(x)] = fl
        pos += len(x)
        for m in msgs:
            log("library failure", m)
        if (i + 1) % 20 == 0:
            log(f"library chunks {i + 1}/{len(futures)}")
    assert pos == n
    return X, failed


# ---------------------------------------------------------------- statistics

def bootstrap_diff(y, after, before, groups, classes, rng_seed=42, draws=2000, point=False):
    """Run 099 local copy of run 042 `interval` with an extra 'other predicted class' label (AMENDMENT 4).
    Returns (lo, hi) as fractions, or the unit-weight point difference when point=True."""
    from sklearn.metrics import confusion_matrix
    labels = list(classes) + ["__other__"]
    k = len(classes)
    inset = set(classes)
    groups = np.asarray(groups)
    masks = [groups == g for g in sorted(set(groups))]
    n = len(masks)
    weights = (np.ones((1, n), dtype=np.int64) if point
               else np.random.default_rng(rng_seed).multinomial(n, np.full(n, 1 / n), size=draws))

    def mapped(p):
        return np.asarray([v if v in inset else "__other__" for v in p], dtype=object)

    def macro(pred):
        pm = mapped(pred)
        blocks = np.stack([confusion_matrix(y[m], pm[m], labels=labels).ravel() for m in masks])
        cm = (weights @ blocks).reshape(-1, k + 1, k + 1)
        den = cm.sum(axis=1) + cm.sum(axis=2)
        f1 = np.divide(2 * np.diagonal(cm, axis1=1, axis2=2), den, out=np.zeros_like(den, dtype=float), where=den > 0)
        return f1[:, :k].mean(axis=1)

    d = macro(after) - macro(before)
    if point:
        return float(d[0])
    return np.quantile(d, [.025, .975]).tolist()


def self_test_interval(prior):
    rng = np.random.default_rng(0)
    classes = ["a", "b", "c"]
    y = rng.choice(classes, 600).astype(object)
    flip = lambda: np.where(rng.random(600) < .2, rng.choice(classes, 600), y).astype(object)  # noqa: E731
    before, after, groups = flip(), flip(), rng.integers(0, 12, 600)
    ours = bootstrap_diff(y, after, before, groups, classes)
    ref = prior.interval(y, before, after, groups, classes)
    if not np.allclose(ours, ref, atol=1e-12):
        raise AssertionError(f"local bootstrap differs from run 042 interval: {ours} vs {ref}")
    log("self-test passed: local bootstrap equals run 042 interval", ours)


def compare(ev, y, after, before, groups, classes):
    assert set(y) <= set(classes), "scored rows must all belong to the scored classes (AMENDMENT 3.4)"
    r = ev.paired(y, after, before, groups, classes)  # point difference, fixes, breaks (097 code)
    local_point = round(100 * bootstrap_diff(y, after, before, groups, classes, point=True), 2)
    if abs(local_point - r["diff_pp"]) > 0.011:
        raise AssertionError(f"local point diff {local_point} != 097 paired {r['diff_pp']}")
    lo, hi = bootstrap_diff(y, after, before, groups, classes)
    return {"diff_pp": r["diff_pp"], "lo_pp": round(100 * lo, 2), "hi_pp": round(100 * hi, 2),
            "fixes": r["fixes"], "breaks": r["breaks"],
            "interval_097_drops_out_of_set_predictions": [r["lo_pp"], r["hi_pp"]]}


def accuracy_diff(y, a, b, groups, draws=2000, seed=42):
    """Run 099 posthoc_accuracy.py method: bins resampled with replacement, 2,000 draws, seed 42."""
    codes = pd.Series(groups).astype("category").cat.codes.to_numpy()
    nb = codes.max() + 1
    rng = np.random.default_rng(seed)
    w = [np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(draws)]
    ca, cb = (a == y).astype(float), (b == y).astype(float)
    na, nbb, n = np.bincount(codes, ca, nb), np.bincount(codes, cb, nb), np.bincount(codes, minlength=nb)
    diffs = [100 * ((x @ na) - (x @ nbb)) / (x @ n) for x in w]
    return {"diff": round(100 * (ca.mean() - cb.mean()), 2), "lo": round(float(np.quantile(diffs, .025)), 2),
            "hi": round(float(np.quantile(diffs, .975)), 2)}


def full_scores(ev, y, p, classes, proba, pclasses, all_classes):
    s = ev.scores(y, p, classes, proba, pclasses)
    pm = np.asarray(p, dtype=object)
    s["predicted_outside_mapped_classes_pct"] = round(100 * float((~np.isin(pm, classes)).mean()), 2)
    ct = pd.crosstab(pd.Series(y, name="true"), pd.Series(pm, name="pred")).reindex(index=classes, columns=all_classes,
                                                                                    fill_value=0)
    s["confusion_15_columns"] = {"rows": classes, "columns": all_classes, "counts": ct.to_numpy().tolist()}
    s.pop("confusion", None)
    return s


def subset(ev, name, mask, y, pred, groups, classes_all, pairs):
    counts = pd.Series(y[mask]).value_counts()
    cls = [c for c in classes_all if counts.get(c, 0) >= MIN_CROPS]
    m = mask & np.isin(y, cls)
    out = {"classes": {c: int(counts[c]) for c in cls},
           "classes_below_min_crops_removed": {c: int(v) for c, v in counts.items() if v < MIN_CROPS},
           "n": int(m.sum()), "bins": int(len(set(groups[m])))}
    out["scores"] = {k: {kk: ev.scores(y[m], p[m], cls)[kk] for kk in ("macro_f1", "accuracy")}
                     for k, p in pred.items()}
    out["comparisons"] = {nm: compare(ev, y[m], pred[a][m], pred[b][m], groups[m], cls) for nm, (a, b) in pairs.items()}
    log(name, json.dumps({k: out[k] for k in ("classes", "n", "bins")}))
    return out


# ---------------------------------------------------------------- main

def setup():
    import torch  # noqa: F401
    from PIL import Image, ImageFilter
    from torchvision.models import Swin_T_Weights
    spec = importlib.util.spec_from_file_location("ev100", EV_PATH)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev, Image, ImageFilter, Swin_T_Weights


def check_frozen(ev):
    frozen = json.loads(FROZEN.read_text())
    bad = []
    for rel, h in frozen["files"].items():
        if rel.startswith("DATA_ROOT/"):
            continue
        if ev.sha(ROOT / rel) != h:
            bad.append(rel)
    if bad:
        raise SystemExit(f"frozen files changed: {bad}")
    n = sum(not k.startswith("DATA_ROOT/") for k in frozen["files"])
    log("frozen.json: all", n, "files match")
    return n


def run(mode):
    t0 = time.time()
    smoke = mode == "smoke"
    work = OUT / ("smoke" if smoke else "work")
    work.mkdir(exist_ok=True)
    log("=== run 100", mode, "===")
    zsha = sha(ZIP)
    if zsha != ZIP_SHA256:
        raise SystemExit(f"archive SHA-256 {zsha} != {ZIP_SHA256}")
    ev, Image, ImageFilter, Swin_T_Weights = setup()
    prior = ev.prior
    n_frozen = check_frozen(ev)
    self_test_interval(prior)
    cfg = json.loads((ev.LEAD / "config.json").read_text())
    schema, threshold = cfg["schema"], cfg["noise_threshold"]

    manifest = build_manifest()
    rows, below_rows, cstats = clean_cohort(manifest)
    log("cohort", json.dumps({k: v for k, v in cstats.items() if k != "dropped_duplicate_members"}))
    if len(rows) < FALLBACK_BELOW:
        raise SystemExit(f"eligible cohort {len(rows)} < {FALLBACK_BELOW}: declared 2013 fallback needed (AMENDMENT 3.5)")
    score_rows = pd.concat([rows, below_rows]).reset_index(drop=True)  # below-threshold rows: predictions reported only
    is_below = np.r_[np.zeros(len(rows), bool), np.ones(len(below_rows), bool)]
    if smoke:
        pick = np.sort(score_rows.sample(50, random_state=0).index.to_numpy())
        score_rows, is_below = score_rows.loc[pick].reset_index(drop=True), is_below[pick]

    models = ev.load_models()
    b = models["bundle"]
    cols = list(b["library_columns"])
    ctx = mp.get_context("spawn")
    sys.path.insert(0, str(OUT))
    import libworker
    pool = ctx.Pool(2 if smoke else WORKERS, initializer=libworker.init,
                    initargs=(str(ev.LIBRARY), str(ev.STEP3), str(ZIP), cols))
    try:
        futures = submit_library(pool, score_rows)
        fe = front_end(score_rows, work / "front", threshold, prior, Swin_T_Weights, Image, ImageFilter)
        Lraw, lib_failed = collect_library(futures, len(score_rows), len(cols))
    finally:
        pool.close()
    L = np.where(np.isnan(Lraw), b["library_fill_median"], Lraw)
    failed = fe["failed"] | lib_failed
    log("load or measurement failures (dropped):", int(failed.sum()), "of", len(score_rows))

    n = len(score_rows)
    pred, proba, est, share, pcls = ev.predict_all(fe, L, np.zeros((n, 16)), np.zeros(n, bool), models, schema)
    pred.pop("LIB_R4_intervened")  # no recorded IFCB features here (AMENDMENT 5)
    all_classes = list(pcls["LIB_R4"])

    if smoke:
        rep = {"n": n, "failed": int(failed.sum()), "library_nan_rate": float(np.isnan(Lraw).mean()),
               "gated": int(fe["gated"].sum()), "x_shape": list(fe["x"].shape), "direct_shape": list(fe["direct"].shape),
               "any_nonfinite_features": bool(~np.isfinite(fe["x"]).all() or ~np.isfinite(fe["direct"]).all()),
               "prediction_counts": {k: pd.Series(v).value_counts().to_dict() for k, v in pred.items()},
               "seconds": round(time.time() - t0)}
        write_json(work / "smoke_report.json", rep)
        log("SMOKE OK", json.dumps(rep))
        return

    pred = {k: np.asarray(v, dtype=object) for k, v in pred.items()}
    # below-threshold classes: prediction distribution only (AMENDMENT 3.4)
    bm = is_below & ~failed
    below_report = {"counts": {c: int(v) for c, v in score_rows.med[bm].value_counts().items()},
                    "predictions": {k: {f: {c: int(v) for c, v in
                                            pd.Series(pred[k][bm & (score_rows.folder == f).to_numpy()]).value_counts().items()}
                                        for f in sorted(set(score_rows.folder[bm]))}
                                    for k in ("LIB_R4", "REF044", "IMG090")}}

    dropped_members = score_rows.member[failed].tolist()
    keep = ~failed & ~is_below
    rows = score_rows[keep].reset_index(drop=True)
    share, Lraw_k, gated = share[keep], Lraw[keep], fe["gated"][keep]
    pred = {k: v[keep] for k, v in pred.items()}
    proba = {k: v[keep] for k, v in proba.items()}
    y = rows.med.to_numpy(dtype=object)
    groups = rows["bin"].to_numpy()
    counts = pd.Series(y).value_counts()
    late_below = {c: int(v) for c, v in counts.items() if v < MIN_CROPS}
    if late_below:  # a class fell below 30 only through load failures: remove it too (same rule)
        log("classes fell below 30 after load failures, removed:", late_below)
        m = ~np.isin(y, list(late_below))
        rows, share, Lraw_k, gated = rows[m].reset_index(drop=True), share[m], Lraw_k[m], gated[m]
        pred = {k: v[m] for k, v in pred.items()}
        proba = {k: v[m] for k, v in proba.items()}
        y, groups = y[m], groups[m]
        counts = pd.Series(y).value_counts()
    classes = [c for c in all_classes if counts.get(c, 0) >= MIN_CROPS]
    assert set(y) <= set(classes)
    log("classes scored:", {c: int(counts[c]) for c in classes}, "removed below 30:",
        {**cstats["classes_below_min_crops_removed"], **late_below}, "bins:", len(set(groups)), "n:", len(y))

    sc = {k: full_scores(ev, y, p, classes, proba[k], pcls[k], all_classes) for k, p in pred.items()}
    pairs = {"LIB_R4_vs_REF044 (primary)": ("LIB_R4", "REF044"), "IMG090_vs_LIB_R4": ("IMG090", "LIB_R4"),
             "IMG092_vs_LIB_R4": ("IMG092", "LIB_R4"), "LIB_R0_vs_REF044": ("LIB_R0", "REF044"),
             "LIB_R4_vs_LIB_R0": ("LIB_R4", "LIB_R0"), "NOGRAY086_vs_REF044": ("NOGRAY086", "REF044")}
    cmp = {name: compare(ev, y, pred[a], pred[bn], groups, classes) for name, (a, bn) in pairs.items()}
    prim = cmp["LIB_R4_vs_REF044 (primary)"]
    acc = {f"{a}_minus_{bn}_accuracy_pp": accuracy_diff(y, pred[a], pred[bn], groups)
           for a, bn in [("LIB_R4", "IMG090"), ("LIB_R4", "IMG092"), ("LIB_R4", "REF044")]}

    all_mask = np.ones(len(y), bool)
    s1 = subset(ev, "S1", np.isin(y, [c for c in classes if c not in JUDGMENT_CALLS]), y, pred, groups,
                [c for c in classes if c not in JUDGMENT_CALLS], pairs)
    s2 = subset(ev, "S2", all_mask & pd.Series(groups).str.startswith("IFCB1_").to_numpy(), y, pred, groups,
                classes, pairs)

    by_folder = {}
    for k in ("LIB_R4", "REF044", "IMG090"):
        ct = pd.crosstab(rows.folder, pd.Series(pred[k], name="pred")).reindex(columns=all_classes, fill_value=0)
        by_folder[k] = {f: {c: int(v) for c, v in r.items() if v} for f, r in ct.iterrows()}

    metrics = {
        "n_scored": int(len(y)), "classes_scored": {c: int(counts[c]) for c in classes},
        "classes_below_threshold_removed": {**cstats["classes_below_min_crops_removed"], **late_below},
        "below_threshold_prediction_report": below_report,
        "bins": int(len(set(groups))),
        "scored_by_instrument": {k: int(v) for k, v in pd.Series(groups).str.split("_").str[0].value_counts().items()},
        "load_or_measure_failures_dropped": int(failed.sum()),
        "cohort_cleaning": {k: v for k, v in cstats.items() if k != "dropped_duplicate_members"},
        "scores": sc, "comparisons": cmp,
        "primary_superiority": bool(prim["lo_pp"] > 0),
        "accuracy_differences_bin_bootstrap": acc,
        "S1_drop_judgment_call_classes": s1,
        "S2_ifcb1_only": s2,
        "predictions_by_whoi_folder": by_folder,
        "residual_share_mean": round(float(share.mean()), 4),
        "residual_share_by_predicted_class": {c: round(float(share[pred["LIB_R4"] == c].mean()), 4)
                                              for c in all_classes if (pred["LIB_R4"] == c).any()},
        "library_nan_rate": round(float(np.isnan(Lraw_k).mean()), 5),
        "noise_gated_share": round(float(gated.mean()), 4),
        "seconds": round(time.time() - t0)}
    write_json(OUT / "metrics.json", metrics)
    pd.DataFrame({"member": rows.member, "folder": rows.folder, "bin": rows["bin"], "med_class": y, **pred,
                  "residual_share": np.round(share, 5), "gated": gated}).to_csv(OUT / "predictions.csv", index=False)
    write_json(OUT / "config.json", {
        "zip": str(ZIP.relative_to(ROOT)), "zip_sha256": zsha,
        "run_py_sha256": sha(Path(__file__)), "libworker_py_sha256": sha(OUT / "libworker.py"),
        "amendment_sha256": sha(OUT / "AMENDMENT.md"),
        "frozen_json_sha256": sha(FROZEN), "evaluate_py_sha256": sha(EV_PATH),
        "library_py_sha256": sha(ev.LIBRARY), "mapping": MAPPING, "judgment_call_classes_S1": JUDGMENT_CALLS,
        "year": YEAR, "min_crops": MIN_CROPS, "cap_per_class": CAP, "cap_seed": 42, "fallback_below": FALLBACK_BELOW,
        "fallback_triggered": False,
        "bootstrap": {"draws": 2000, "seed": 42, "group": "ifcb_bin (IFCBn_YYYY_DDD_HHMMSS)"},
        "cohort_cleaning": cstats, "dropped_unreadable": dropped_members, "noise_threshold": threshold,
        "frozen_files_checked": n_frozen, "frozen_hashes_matched": True})
    log("DONE LIB_R4", sc["LIB_R4"]["macro_f1"], "REF044", sc["REF044"]["macro_f1"], "IMG090", sc["IMG090"]["macro_f1"],
        "primary", {k: prim[k] for k in ("diff_pp", "lo_pp", "hi_pp")})


if __name__ == "__main__":
    mp.freeze_support()
    if "--smoke" in sys.argv:
        run("smoke")
    elif "--full" in sys.argv:
        run("full")
    else:
        print(__doc__)
