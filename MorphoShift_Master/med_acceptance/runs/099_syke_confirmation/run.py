"""Run 099: frozen-model external confirmation on SYKE Utö 2021 (see AMENDMENT.md, written before any image was scored).

  run.py --smoke   50 mapped crops through the whole pipeline; no scoring, nothing written except smoke/ files
  run.py --full    the single full pass over the whole mapped, cleaned Utö 2021 set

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
ZIP = ROOT / "external_data" / "SYKE_Uto2021" / "phytoplankton_Uto_2021_labeled.zip"
ZIP_MD5 = "aaafe8b377ff8a8516ca65858c32440b"
EV_PATH = RUNS / "097_reserved_test" / "evaluate.py"
FROZEN = RUNS / "097_reserved_test" / "frozen.json"
LOG = OUT / "run_log.txt"
CHUNK = 512
LIB_CHUNK = 256
WORKERS = 6

MAPPING = {
    "Chaetoceros_sp": "Chaetoceros_spp",
    "Chaetoceros_sp_single": "Chaetoceros_spp",
    "Pyramimonas_sp": "Pyramimonas_spp",
    "Cryptophyceae-Teleaulax": "Cryptophyceae",
    "Cryptomonadales": "Cryptophyceae",
    "Centrales_sp": "Centric_diatoms",
    "Skeletonema_marinoi": "Centric_diatoms",
    "Thalassiosira_levanderi": "Centric_diatoms",
    "Cyclotella_choctawhatcheeana": "Centric_diatoms",
    "Melosira_arctica": "Centric_diatoms",
}
S1_CLASSES = ["Chaetoceros_spp", "Pyramimonas_spp", "Cryptophyceae"]
MIN_CROPS = 30
BIN_RE = re.compile(r"^(D\d{8}T\d{6}_IFCB\d+)_(\d+)\.png$")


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
    """Hash every image member (all folders), parse bins, apply mapping and the exact-duplicate rule."""
    cache = OUT / "members.csv"
    if cache.exists():
        return pd.read_csv(cache, keep_default_na=False)
    recs = []
    with zipfile.ZipFile(ZIP) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".png"):
                continue
            parts = info.filename.split("/")
            with z.open(info) as h:
                md5 = hashlib.md5(h.read()).hexdigest()
            m = BIN_RE.match(parts[-1])
            recs.append({"member": info.filename, "folder": parts[-2], "file": parts[-1],
                         "bin": m.group(1) if m else "", "md5": md5})
    df = pd.DataFrame(recs)
    df.to_csv(cache, index=False)
    return df


def clean_cohort(df):
    """Mapped cohort after exact-duplicate handling. Returns (rows, stats)."""
    df = df.sort_values("member").reset_index(drop=True)
    df["med"] = df.folder.map(MAPPING).fillna("")
    stats = {"archive_images": int(len(df)), "mapped_images": int((df.med != "").sum()),
             "bad_bin_names": int((df.bin == "").sum())}
    dup = df[df.duplicated("md5", keep=False)]
    drop, conflict_groups, same_groups = set(), 0, 0
    for md5, g in dup.groupby("md5"):
        mapped = g[g.med != ""]
        if mapped.empty:
            continue
        labels = set(g.med)  # "" counts as a distinct (excluded/unclassifiable) label
        if len(labels) > 1:
            conflict_groups += 1
            drop.update(mapped.index)  # label conflict: drop every mapped copy
        else:
            same_groups += 1
            drop.update(mapped.index[1:])  # same label: keep the first path in sorted order
    keep = df[(df.med != "") & ~df.index.isin(drop)].reset_index(drop=True)
    stats.update({"duplicate_groups_touching_mapped": conflict_groups + same_groups,
                  "same_label_groups": same_groups, "conflicting_label_groups": conflict_groups,
                  "mapped_dropped_as_duplicates": int(len(drop)), "cohort_before_load_check": int(len(keep))})
    return keep, stats


# ---------------------------------------------------------------- front end and library

def front_end(rows, folder, threshold, prior, Swin_T_Weights, Image, ImageFilter):
    """Live Swin features + direct measurements, chunked and resumable (same operations as run 097 front_end)."""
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
                except Exception as e:  # fall back crop by crop so only the bad one is dropped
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
                        d = np.zeros(ds[0].shape if ds else 1)  # placeholder, row is dropped
                    ds.append(np.asarray(d, dtype=np.float64))
                    gs.append(use)
                    fs.append(not good)
            if len({d.shape for d in ds}) != 1:  # placeholders from a failed first crop: refit shape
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

def bootstrap_diff(y, after, before, groups, classes, rng_seed=42, draws=2000):
    """Local copy of run 042 `interval` (same seed, same multinomial weights, same quantiles) with one extra
    'other predicted class' label so predictions outside `classes` count as wrong (AMENDMENT 4.1).
    Macro-F1 is averaged over `classes` only. Returns (lo, hi) as fractions."""
    from sklearn.metrics import confusion_matrix
    labels = list(classes) + ["__other__"]
    k = len(classes)
    inset = set(classes)
    groups = np.asarray(groups)
    masks = [groups == g for g in sorted(set(groups))]
    n = len(masks)
    weights = np.random.default_rng(rng_seed).multinomial(n, np.full(n, 1 / n), size=draws)

    def mapped(p):
        return np.asarray([v if v in inset else "__other__" for v in p], dtype=object)

    def macro(pred):
        pm = mapped(pred)
        blocks = np.stack([confusion_matrix(y[m], pm[m], labels=labels).ravel() for m in masks])
        cm = (weights @ blocks).reshape(-1, k + 1, k + 1)
        den = cm.sum(axis=1) + cm.sum(axis=2)
        f1 = np.divide(2 * np.diagonal(cm, axis1=1, axis2=2), den, out=np.zeros_like(den, dtype=float), where=den > 0)
        return f1[:, :k].mean(axis=1)

    return np.quantile(macro(after) - macro(before), [.025, .975]).tolist()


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


def compare(ev, bootstrap, y, after, before, groups, classes):
    r = ev.paired(y, after, before, groups, classes)  # point difference, fixes, breaks (097 code)
    lo, hi = bootstrap(y, after, before, groups, classes)
    out = {"diff_pp": r["diff_pp"], "lo_pp": round(100 * lo, 2), "hi_pp": round(100 * hi, 2),
           "fixes": r["fixes"], "breaks": r["breaks"],
           "interval_097_drops_out_of_set_predictions": [r["lo_pp"], r["hi_pp"]]}
    return out


def full_scores(ev, y, p, classes, proba, pclasses, all_classes):
    s = ev.scores(y, p, classes, proba, pclasses)
    pm = np.asarray(p, dtype=object)
    s["predicted_outside_mapped_classes_pct"] = round(100 * float((~np.isin(pm, classes)).mean()), 2)
    ct = pd.crosstab(pd.Series(y, name="true"), pd.Series(pm, name="pred")).reindex(index=classes, columns=all_classes,
                                                                                    fill_value=0)
    s["confusion_15_columns"] = {"rows": classes, "columns": all_classes, "counts": ct.to_numpy().tolist()}
    s.pop("confusion", None)
    return s


# ---------------------------------------------------------------- main

def setup():
    import torch  # noqa: F401  (loaded before the evaluator so the CUDA state is shared)
    from PIL import Image, ImageFilter
    from torchvision.models import Swin_T_Weights
    spec = importlib.util.spec_from_file_location("ev099", EV_PATH)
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
    log("frozen.json: all", sum(not k.startswith("DATA_ROOT/") for k in frozen["files"]), "files match")
    return frozen


def run(mode):
    t0 = time.time()
    smoke = mode == "smoke"
    work = OUT / ("smoke" if smoke else "work")
    work.mkdir(exist_ok=True)
    log("=== run 099", mode, "===")
    md5 = sha(ZIP, "md5")
    if md5 != ZIP_MD5:
        raise SystemExit(f"archive MD5 {md5} != {ZIP_MD5}")
    ev, Image, ImageFilter, Swin_T_Weights = setup()
    prior = ev.prior
    check_frozen(ev)
    self_test_interval(prior)
    cfg = json.loads((ev.LEAD / "config.json").read_text())
    schema, threshold = cfg["schema"], cfg["noise_threshold"]

    manifest = build_manifest()
    rows, cstats = clean_cohort(manifest)
    log("cohort", json.dumps(cstats))
    if smoke:
        rows = rows.sample(50, random_state=0).sort_values("member").reset_index(drop=True)

    models = ev.load_models()
    b = models["bundle"]
    cols = list(b["library_columns"])
    ctx = mp.get_context("spawn")
    sys.path.insert(0, str(OUT))
    import libworker
    pool = ctx.Pool(2 if smoke else WORKERS, initializer=libworker.init,
                    initargs=(str(ev.LIBRARY), str(ev.STEP3), str(ZIP), cols))
    try:
        futures = submit_library(pool, rows)
        fe = front_end(rows, work / "front", threshold, prior, Swin_T_Weights, Image, ImageFilter)
        Lraw, lib_failed = collect_library(futures, len(rows), len(cols))
    finally:
        pool.close()
    L = np.where(np.isnan(Lraw), b["library_fill_median"], Lraw)
    failed = fe["failed"] | lib_failed
    log("load or measurement failures (dropped):", int(failed.sum()), "of", len(rows))

    n = len(rows)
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

    dropped_members = rows.member[failed].tolist()
    keep = ~failed
    rows, share, Lraw = rows[keep].reset_index(drop=True), share[keep], Lraw[keep]
    gated = fe["gated"][keep]
    pred = {k: np.asarray(v, dtype=object)[keep] for k, v in pred.items()}
    proba = {k: v[keep] for k, v in proba.items()}
    y = rows.med.to_numpy(dtype=object)
    groups = rows["bin"].to_numpy()
    counts = pd.Series(y).value_counts()
    classes = [c for c in all_classes if counts.get(c, 0) >= MIN_CROPS]
    dropped_classes = {c: int(v) for c, v in counts.items() if v < MIN_CROPS}
    log("classes scored:", {c: int(counts[c]) for c in classes}, "below threshold:", dropped_classes,
        "bins:", len(set(groups)))

    boot = lambda y_, a, b_, g, c: bootstrap_diff(y_, a, b_, g, c)  # noqa: E731
    sc = {k: full_scores(ev, y, p, classes, proba[k], pcls[k], all_classes) for k, p in pred.items()}
    pairs = {"LIB_R4_vs_REF044 (primary)": ("LIB_R4", "REF044"), "IMG090_vs_LIB_R4": ("IMG090", "LIB_R4"),
             "LIB_R0_vs_REF044": ("LIB_R0", "REF044"), "LIB_R4_vs_LIB_R0": ("LIB_R4", "LIB_R0"),
             "IMG092_vs_LIB_R4": ("IMG092", "LIB_R4"), "NOGRAY086_vs_REF044": ("NOGRAY086", "REF044")}
    cmp = {name: compare(ev, boot, y, pred[a], pred[bn], groups, classes) for name, (a, bn) in pairs.items()}
    prim = cmp["LIB_R4_vs_REF044 (primary)"]

    # S1: the three genus-level classes only (descriptive)
    s1c = [c for c in S1_CLASSES if counts.get(c, 0) >= MIN_CROPS]
    m1 = np.isin(y, s1c)
    s1 = {"classes": s1c, "n": int(m1.sum()),
          "scores": {k: {"macro_f1": ev.scores(y[m1], p[m1], s1c)["macro_f1"],
                         "accuracy": ev.scores(y[m1], p[m1], s1c)["accuracy"]} for k, p in pred.items()},
          "comparisons": {name: compare(ev, boot, y[m1], pred[a][m1], pred[bn][m1], groups[m1], s1c)
                          for name, (a, bn) in pairs.items()}}

    by_folder = {}
    for k in ("LIB_R4", "REF044", "IMG090"):
        ct = pd.crosstab(rows.folder, pd.Series(pred[k], name="pred")).reindex(columns=all_classes, fill_value=0)
        by_folder[k] = {f: {c: int(v) for c, v in r.items() if v} for f, r in ct.iterrows()}

    metrics = {
        "n_scored": int(n - 0), "classes_scored": {c: int(counts[c]) for c in classes},
        "classes_below_threshold": dropped_classes, "bins": int(len(set(groups))),
        "load_or_measure_failures_dropped": int(failed.sum()),
        "cohort_cleaning": cstats, "scores": sc, "comparisons": cmp,
        "primary_superiority": bool(prim["lo_pp"] > 0),
        "S1_three_genus_classes": s1,
        "predictions_by_syke_folder": by_folder,
        "residual_share_mean": round(float(share.mean()), 4),
        "residual_share_by_predicted_class": {c: round(float(share[pred["LIB_R4"] == c].mean()), 4)
                                              for c in all_classes if (pred["LIB_R4"] == c).any()},
        "library_nan_rate": round(float(np.isnan(Lraw).mean()), 5),
        "noise_gated_share": round(float(gated.mean()), 4),
        "seconds": round(time.time() - t0)}
    write_json(OUT / "metrics.json", metrics)
    pd.DataFrame({"member": rows.member, "folder": rows.folder, "bin": rows["bin"], "med_class": y, **pred,
                  "residual_share": np.round(share, 5), "gated": gated}).to_csv(OUT / "predictions.csv", index=False)
    write_json(OUT / "config.json", {
        "zip": str(ZIP.relative_to(ROOT)), "zip_md5": md5,
        "run_py_sha256": sha(Path(__file__)), "libworker_py_sha256": sha(OUT / "libworker.py"),
        "amendment_sha256": sha(OUT / "AMENDMENT.md"),
        "frozen_json_sha256": sha(FROZEN), "evaluate_py_sha256": sha(EV_PATH),
        "library_py_sha256": sha(ev.LIBRARY), "mapping": MAPPING, "min_crops": MIN_CROPS,
        "bootstrap": {"draws": 2000, "seed": 42, "group": "ifcb_bin"}, "cohort_cleaning": cstats,
        "dropped_unreadable": dropped_members, "noise_threshold": threshold,
        "frozen_files_checked": True})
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
