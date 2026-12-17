"""Run 125: fresh cross-site test of v3 and v3.1 on SYKE-plankton_IFCB_2025 (see AMENDMENT.md).

  run125.py hashes     recompute the frozen-file hashes, the archive MD5 and the MAPPING.csv SHA-256
  run125.py manifest   hash all three archives, remove overlap, write members.csv and config.json (CPU only)
  run125.py check1     pipeline reproduction on the first 512 crops of the run 099 cohort
  run125.py features   x, x8 (GPU), direct measurements with the noise gate, library columns -> work/features/
  run125.py selftest   scoring and report code on synthetic data in memory (reads and writes no result)
  run125.py score      predictions.csv, REPORT.md, metrics.json (refuses to start if metrics.json exists)
  run125.py verify     done-when checks

Run with: prelock/.venv/Scripts/python.exe -I -B run125.py <stage>. Nothing is fitted. Earlier runs are read only.
Nothing is imported or read from the run 097 folder: its evaluate.py is only hashed because the run 108 and 122
frozen.json files list it.
"""

import hashlib
import json
import math
import os
import re
import sys
import time
import zipfile
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = RUNS.parents[1]  # repository
PROJECT = ROOT.parent  # frozen.json paths are relative to this folder
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from morphoshift import io, models, views  # noqa: E402

R092, R099, R108, R117, R122, R123 = (RUNS / n for n in (
    "092_full_training", "099_syke_confirmation", "108_lib_r4_v2_freeze", "117_phase_d_prep", "122_v3_freeze",
    "123_uto2021_v3"))
LEAD = RUNS / "044_noise_robustness"
STEP3 = PROJECT / "research" / "novelty_search" / "step3"
EXT = PROJECT / "external_data"
ZIP = EXT / "SYKE_IFCB_2025" / "Syke-plankton_IFCB_2025.zip"
ZIP_MD5 = "badd9f0db1bd4d6584f8a6125fb11763"
SYKE22 = EXT / "SYKE_2022" / "phytoplankton_labeled.zip"
SYKE22_MD5 = "7fadc894fa922a4e770937c9fb2ac08e"  # run 117 score_syke.SYKE22_MD5
UTO = EXT / "SYKE_Uto2021" / "phytoplankton_Uto_2021_labeled.zip"
MAPPING_CSV = HERE / "MAPPING.csv"
MAPPING_SHA = "7fdc5a18400aefb9e1f886f4d4359a350251f56a239187ee2ecfd3b20ac1c1e0"
PREFIX = "Syke-plankton_IFCB_2025_02/"
BIN_RE = re.compile(r"^(D\d{8}T\d{6}_IFCB\d+)_(\d+)\.png$")
WORK = HERE / "work"
FEAT = WORK / "features"
LOGFILE = HERE / "run_log.txt"
CHUNK, GPU_CROPS, WORKERS, HASH_BLOCK = 512, 16, 2, 500
N_ARCHIVE, N_MAPPED, N_CHECK, MIN_CROPS, NI_MARGIN_PP = 71606, 13837, 512, 30, -1.0
S2_YEARS = ("2020", "2022", "2023", "2024")
S1_CLASSES = ("Chaetoceros_spp", "Pyramimonas_spp", "Cryptophyceae")

ORDER = ("V3", "V3_1", "IMG092_A6", "LIB_R4_v2", "IMG092")
SHOW = {"V3": "v3", "V3_1": "v3.1", "IMG092_A6": "IMG092+A6", "LIB_R4_v2": "LIB-R4 v2", "IMG092": "IMG092"}
PAIRS = [("P1", "V3_1", "LIB_R4_v2", "superiority"), ("P2", "V3_1", "V3", "superiority"),
         ("P3", "V3", "LIB_R4_v2", "superiority"), ("P4", "IMG092_A6", "IMG092", "superiority"),
         ("P5", "V3_1", "IMG092", "non_inferiority")]
LABEL31 = "selected after seeing results"


def log(*a):
    io.log(*a, file=LOGFILE)


def need(ok, msg):
    if not ok:
        raise SystemExit("BLOCKED: " + str(msg))


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_archive():
    """Amendment section 1: the 2025 archive MD5 is recomputed at the start of every stage."""
    need(md5_file(ZIP) == ZIP_MD5, "SYKE 2025 archive MD5")
    need(io.sha256(MAPPING_CSV) == MAPPING_SHA, "MAPPING.csv SHA-256 differs from the amendment")


def r099():
    return models.load_module("run099_for125", R099 / "run.py")  # module level holds constants and functions only


def mapping():
    m = pd.read_csv(MAPPING_CSV, keep_default_na=False)
    mapped = m[m.status == "mapped"]
    need(set(m.status) == {"mapped", "excluded"} and int(mapped.images.sum()) == N_MAPPED
         and int(m.images.sum()) == N_ARCHIVE and m.folder.is_unique, "MAPPING.csv content")
    return m, dict(zip(mapped.folder, mapped.med_class))


# ------------------------------------------------------------------ hashes

def stage_hashes():
    check_archive()
    out = {}
    for name, path, keys in (("run108", R108 / "frozen.json", ("files",)), ("run122", R122 / "frozen.json", ("files", "inputs"))):
        f = io.read_json(path)
        listed = {k: v for key in keys for k, v in f[key].items()}
        bad = [k for k, v in listed.items() if io.sha256(PROJECT / k) != v]
        need(not bad, f"{name} hashes differ: {bad}")
        out[name] = {"checked": len(listed), "mismatches": 0}
    f118 = (RUNS / "118_phase_f_freeze" / "frozen.json").read_text(encoding="utf-8")
    need(io.sha256(R092 / "image_only.joblib") in f118, "run 092 image_only.joblib is not the file recorded in run 118")
    b90 = (RUNS / "090_prelock" / "bundle.json").read_text(encoding="utf-8")
    need(all(io.sha256(LEAD / f"noise_seed{s}.pt") in b90 for s in (42, 43, 44)), "run 044 estimator hashes")
    c99 = io.read_json(R099 / "config.json")
    need(io.sha256(STEP3 / "library.py") == c99["library_py_sha256"], "library.py differs from run 099")
    need(io.sha256(R099 / "run.py") == c99["run_py_sha256"], "run 099 run.py differs")
    need(md5_file(UTO) == c99["zip_md5"], "Utö archive MD5")
    need(md5_file(SYKE22) == SYKE22_MD5, "SYKE 2022 archive MD5")
    mapping()
    out.update({"run092_image_head_matches_run118": True, "run044_estimators_match_run090": True,
                "syke2025_archive_md5_matches": True, "uto_archive_md5_matches": True, "syke2022_archive_md5_matches": True,
                "mapping_csv_sha256_matches_amendment": True, "amendment_sha256": io.sha256(HERE / "AMENDMENT.md")})
    io.write_json(WORK / "hashes.json", out)
    log("hashes ok", out)


# ------------------------------------------------------------------ manifest and overlap

_zip = {}


def hash_init(path):
    _zip["z"] = zipfile.ZipFile(path)


def hash_block(names):
    """(member, md5 of the file bytes, SHA-256 of 'HxW' + grey bytes, error) for each member."""
    import io as stdio

    from PIL import Image
    out = []
    for n in names:
        md5 = pix = err = ""
        try:
            data = _zip["z"].read(n)
            md5 = hashlib.md5(data).hexdigest()
            with Image.open(stdio.BytesIO(data)) as im:
                g = im.convert("L")
            pix = hashlib.sha256(f"{g.height}x{g.width}".encode() + g.tobytes()).hexdigest()
        except Exception as e:
            err = repr(e)
        out.append((n, md5, pix, err))
    return out


def hash_archive(path, cache):
    """Hash table of every PNG member, cached under work/. Nested zips and the class list are never opened."""
    import multiprocessing as mp
    if cache.exists():
        return pd.read_csv(cache, keep_default_na=False, dtype=str)
    t0 = time.time()
    with zipfile.ZipFile(path) as z:
        names = sorted(i.filename for i in z.infolist() if not i.is_dir() and i.filename.lower().endswith(".png"))
    blocks = [names[s:s + HASH_BLOCK] for s in range(0, len(names), HASH_BLOCK)]
    with mp.get_context("spawn").Pool(WORKERS, initializer=hash_init, initargs=(str(path),)) as pool:
        recs = [r for part in pool.imap(hash_block, blocks) for r in part]
    df = pd.DataFrame(recs, columns=["member", "md5", "pixhash", "error"])
    tmp = cache.with_name(cache.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, cache)
    log(f"hashed {len(df)} PNG members of {path.name} in {time.time() - t0:.0f}s, errors {int((df.error != '').sum())}")
    return df


def stage_manifest():
    check_archive()
    need((WORK / "hashes.json").exists(), "run stage hashes first")
    need(not FEAT.exists() and not (HERE / "metrics.json").exists(), "features or metrics already exist")
    table, med_of = mapping()
    new = hash_archive(ZIP, WORK / "hash_syke2025.csv")
    old = {"syke2022": hash_archive(SYKE22, WORK / "hash_syke2022.csv"), "uto2021": hash_archive(UTO, WORK / "hash_uto2021.csv")}
    for k, t in old.items():
        need(not (t.error != "").any(), f"{k}: {int((t.error != '').sum())} members could not be hashed")

    need(len(new) == N_ARCHIVE and new.member.str.startswith(PREFIX).all()
         and (new.member.str.count("/") == 2).all(), "2025 archive layout or PNG count")
    df = new.sort_values("member").reset_index(drop=True)
    df["folder"] = df.member.str.split("/").str[1]
    df["file"] = df.member.str.split("/").str[2]
    counts = df.folder.value_counts()
    need(counts.to_dict() == dict(zip(table.folder, table.images.astype(int))), "folder counts differ from MAPPING.csv")
    parsed = df.file.str.extract(BIN_RE)
    df["bin"] = parsed[0].fillna("")
    df["year"] = df["bin"].str[1:5]
    df["med_class"] = df.folder.map(med_of).fillna("")
    need(not ((df["bin"] == "") & (df.med_class != "")).any(), "mapped file names without a bin id")

    def count(mask):
        return {"all_images": int(mask.sum()), "mapped_images": int((mask & (df.med_class != "")).sum())}

    stats = {"archive_png": count(pd.Series(True, index=df.index)), "file_names_without_bin": int((df["bin"] == "").sum()),
             "hashed_archives": {k: int(len(t)) for k, t in old.items()}}
    alive = pd.Series(True, index=df.index)

    def drop(step, mask, extra=None):
        nonlocal alive
        hit = alive & mask
        stats[step] = {"dropped": count(hit), **(extra or {})}
        alive = alive & ~mask
        stats[step]["remaining"] = count(alive)
        log(step, json.dumps(stats[step]))

    for step, col, valid in (("step1_byte_copies", "md5", df.md5 != ""), ("step2_pixel_copies", "pixhash", df.pixhash != "")):
        per = {k: count(alive & valid & df[col].isin(set(t[col]))) for k, t in old.items()}
        drop(step, valid & df[col].isin(set(old["syke2022"][col]) | set(old["uto2021"][col])), {"matches_by_source": per})

    p99 = pd.read_csv(R099 / "predictions.csv", keep_default_na=False)
    bins99 = set(p99["bin"])
    drop("step3_uto2021_cohort_bins", df["bin"].isin(bins99),
         {"run099_bins": len(bins99), "bins_found_in_2025": int(df.loc[alive & df["bin"].isin(bins99), "bin"].nunique())})

    # step 4, run 099 duplicate rule on the images still present: "" (excluded folder) counts as its own label
    live = df[alive & (df.md5 != "")]
    gone, same, conflict = set(), 0, 0
    for _, g in live[live.duplicated("md5", keep=False)].groupby("md5"):
        mapped = g[g.med_class != ""]
        if mapped.empty:
            continue
        if g.med_class.nunique() > 1:
            conflict += 1
            gone.update(mapped.index)
        else:
            same += 1
            gone.update(mapped.index[1:])
    drop("step4_internal_duplicates", df.index.isin(gone), {"same_label_groups": same, "conflicting_label_groups": conflict})

    drop("step5_load_failures", df.error != "", {"members": df.loc[alive & (df.error != ""), "member"].tolist()})

    cohort = df[alive & (df.med_class != "")].reset_index(drop=True)
    n_by_class = cohort.med_class.value_counts()
    stats["primary_cohort"] = {
        "crops": int(len(cohort)), "bins": int(cohort["bin"].nunique()),
        "by_class": {c: int(v) for c, v in n_by_class.items()},
        "by_folder": {c: int(v) for c, v in cohort.folder.value_counts().sort_index().items()},
        "by_year": {c: int(v) for c, v in cohort.year.value_counts().sort_index().items()},
        "by_ifcb": {c: int(v) for c, v in cohort["bin"].str.split("_").str[1].value_counts().sort_index().items()},
        "eligible_classes": sorted(c for c, v in n_by_class.items() if v >= MIN_CROPS),
        "below_min_crops": {c: int(v) for c, v in n_by_class.items() if v < MIN_CROPS}}
    cohort[["member", "folder", "file", "bin", "year", "md5", "pixhash", "med_class"]].to_csv(HERE / "members.csv", index=False)
    io.write_json(HERE / "config.json", {
        "archive_md5": ZIP_MD5, "mapping_csv_sha256": MAPPING_SHA, "amendment_sha256": io.sha256(HERE / "AMENDMENT.md"),
        "members_csv_sha256": io.sha256(HERE / "members.csv"), "mapping": med_of, "min_crops": MIN_CROPS,
        "noise_threshold": io.read_json(LEAD / "config.json")["noise_threshold"],
        "bootstrap": {"draws": 2000, "seed": 42, "group": "ifcb_bin"}, "overlap": stats})
    log("primary cohort", json.dumps(stats["primary_cohort"]))


def read_members():
    m = pd.read_csv(HERE / "members.csv", keep_default_na=False, dtype=str)
    need(io.sha256(HERE / "members.csv") == io.read_json(HERE / "config.json")["members_csv_sha256"], "members.csv changed")
    return m


# ------------------------------------------------------------------ front end

def lib_columns():
    import joblib
    b3 = joblib.load(R122 / "v3_bundle.joblib")  # project bundle, hash checked in stage hashes
    b2 = joblib.load(R108 / "models.joblib")  # project bundle, hash checked in stage hashes
    need(list(b2["library_columns"]) == list(b3["library_columns"]), "v2 and v3 library columns differ")
    return list(b3["library_columns"]) + ["qc_log_major_px"]


def pilot():
    return models.load_module("blur_125", RUNS / "049_spatial_adapter" / "run.py").pilot


def extract(archive, members, outdir):
    """x and x8 (GPU), direct measurements with the run 044 noise gate (the operations of run 099 `front_end`) and the
    library columns (2 CPU workers). Chunked and resumable."""
    import multiprocessing as mp

    from PIL import Image, ImageFilter
    outdir.mkdir(parents=True, exist_ok=True)
    chunks = [members[s:s + CHUNK] for s in range(0, len(members), CHUNK)]
    todo = [c for c in range(len(chunks)) if not (outdir / f"chunk_{c:04d}.npz").exists()]
    if not todo:
        return
    cols = lib_columns()
    sys.path.insert(0, str(R117))
    import libworker117
    prior = pilot()
    threshold = io.read_json(LEAD / "config.json")["noise_threshold"]
    smoother = ImageFilter.GaussianBlur(.6)
    enc = views.Encoder(prior.prepare, prior.encoder)
    pool = mp.get_context("spawn").Pool(WORKERS, initializer=libworker117.init,
                                        initargs=(str(STEP3 / "library.py"), str(STEP3), {"src": str(archive)}, cols))
    t0, done = time.time(), 0
    try:
        jobs = {c: [pool.apply_async(libworker117.work, ([("src", m) for m in chunks[c][i:i + 128]],))
                    for i in range(0, len(chunks[c]), 128)] for c in todo}
        with zipfile.ZipFile(archive) as z:
            for c in todo:
                sub = chunks[c]
                x1 = np.zeros((len(sub), views.N_EMBED + 2), np.float32)
                x8 = np.zeros_like(x1)
                direct = np.zeros((len(sub), 7))
                gated, failed = np.zeros(len(sub), bool), np.zeros(len(sub), bool)
                for g0 in range(0, len(sub), GPU_CROPS):
                    grays, idx = [], []
                    for k in range(g0, min(g0 + GPU_CROPS, len(sub))):
                        try:
                            with z.open(sub[k]) as h, Image.open(h) as im:
                                image = im.convert("L")
                        except Exception as e:
                            log("load failure", sub[k], repr(e))
                            failed[k] = True
                            continue
                        grays.append(np.asarray(image))
                        idx.append(k)
                        try:
                            use = bool(prior.noise_estimate(image) > threshold)
                            tile = image.filter(smoother) if use else image
                            direct[k] = np.r_[prior.measure(tile).image_values, prior.symmetry(image)]
                            gated[k] = use
                        except Exception as e:
                            log("measurement failure", sub[k], repr(e))
                            failed[k] = True
                    # encoder: the whole batch first, crop by crop if it fails, so only the bad crop is dropped
                    groups = [(grays, idx)]
                    while groups:
                        gs, ks = groups.pop()
                        if not gs:
                            continue
                        try:
                            flat = [v for g in gs for v in views.dihedral_views(g)]
                            e8 = enc.embed(flat).reshape(len(gs), views.N_VIEWS, views.N_EMBED)
                            shapes = [g.shape for g in gs]
                            x8[ks] = views.combine(e8, shapes)
                            x1[ks] = views.combine(e8[:, :1], shapes)
                        except Exception as e:
                            if len(gs) == 1:
                                log("encode failure", sub[ks[0]], repr(e))
                                failed[ks[0]] = True
                            else:
                                log("batch encode failure, retrying singly", repr(e))
                                groups += [([g], [k]) for g, k in zip(gs, ks)]
                res = [j.get() for j in jobs.pop(c)]
                L = np.concatenate([r[0] for r in res])
                failed |= np.concatenate([r[1] for r in res])
                for r in res:
                    for msg in r[2]:
                        log("library failure", msg)
                tmp = outdir / f"chunk_{c:04d}.partial.npz"
                np.savez(tmp, member=sub, x=x1, x8=x8, direct=direct, gated=gated, L=L, failed=failed, columns=np.array(cols))
                os.replace(tmp, outdir / f"chunk_{c:04d}.npz")
                done += len(sub)
                rate = done / (time.time() - t0)
                left = sum(len(chunks[k]) for k in jobs) / rate / 60
                log(f"{outdir.name} chunk {c + 1}/{len(chunks)}  {rate:.1f} crops/s, about {left:.0f} min left")
    finally:
        pool.terminate()
        pool.join()
    log(f"{outdir.name} done in {time.time() - t0:.0f}s")


def load_features(members, outdir):
    parts = []
    for c in range((len(members) + CHUNK - 1) // CHUNK):
        with np.load(outdir / f"chunk_{c:04d}.npz", allow_pickle=False) as z:
            parts.append({k: z[k] for k in ("member", "x", "x8", "direct", "gated", "L", "failed")})
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    need(out["member"].tolist() == list(members), "feature order")
    return out


# ------------------------------------------------------------------ the frozen models

def predict_all(fe):
    """The five frozen models on features with no failed rows. Returns (pred, proba, proba class order, classes15)."""
    import joblib

    from morphoshift import arms, offsets
    blur = models.load_module("blur_125", RUNS / "049_spatial_adapter" / "run.py")
    prior = blur.pilot
    schema = io.read_json(LEAD / "config.json")["schema"]
    ensemble = [blur.restore(LEAD / f"noise_seed{s}.pt", 386, 16) for s in prior.SEEDS]  # project files, hash checked
    sys.path.insert(0, str(R117))
    ss = models.load_module("score_syke_125", R117 / "score_syke.py")  # run 117 input builder (v2_inputs)
    R = models.load_module("run122_for125", R122 / "run.py")  # predict_v3, with_offsets, load_estimator
    r94 = arms.r094()
    # all bundles below are project files whose SHA-256 values are checked in stage hashes
    b2 = joblib.load(R108 / "models.joblib")
    img92 = joblib.load(R092 / "image_only.joblib")
    b3 = joblib.load(R122 / "v3_bundle.joblib")
    head = joblib.load(R122 / "image_head.joblib")
    need(list(b2["schema_23"]) == list(schema) and b3["schema_23"] == schema, "bundle schema differs from run 044")
    classes15 = [str(c) for c in b3["classes"]]
    need(not fe["failed"].any(), "failed rows reached the models")
    L23, qc = fe["L"][:, :-1], fe["L"][:, -1]
    pred, proba, order = {}, {}, {}

    ens3 = [R.load_estimator(R122 / f"v3_estimator_seed{s}.pt", "cuda") for s in r94.SEEDS]
    est16 = np.mean([r94.project(m, fe["x"], "cuda") for m in ens3], axis=0)
    v3, base = R.predict_v3(b3, est16, fe["direct"], qc, L23, fe["x8"])
    z = offsets.logp_from_proba(base) + np.asarray(b3["offsets"], float)
    q = np.exp(z - z.max(1, keepdims=True))
    pred["V3"], proba["V3"], order["V3"] = v3.astype(str), q / q.sum(1, keepdims=True), classes15  # run 121 A5 convention
    pred["V3_1"] = R.with_offsets(b3["classes"], base, np.zeros(len(classes15))).astype(str)
    proba["V3_1"], order["V3_1"] = base.astype(np.float64), classes15
    need(np.array_equal(pred["V3"], np.array(classes15)[proba["V3"].argmax(1)]), "v3 argmax")

    m = head["model"]
    need([str(c) for c in m.classes_] == classes15, "image head class order")
    pred["IMG092_A6"], proba["IMG092_A6"], order["IMG092_A6"] = m.predict(fe["x8"]).astype(str), m.predict_proba(fe["x8"]), classes15

    est = prior.forecast(ensemble, fe["x"], fe["direct"])
    X2 = ss.v2_inputs(b2, est, fe["L"], fe["x"], schema)
    m2 = b2["LIB_R4_v2"]
    need([str(c) for c in m2.classes_] == classes15, "LIB-R4 v2 class order")
    pred["LIB_R4_v2"], proba["LIB_R4_v2"], order["LIB_R4_v2"] = m2.predict(X2).astype(str), m2.predict_proba(X2), classes15

    pred["IMG092"], proba["IMG092"] = img92.predict(fe["x"]).astype(str), img92.predict_proba(fe["x"])
    order["IMG092"] = [str(c) for c in img92.classes_]
    need(sorted(order["IMG092"]) == sorted(classes15), "IMG092 classes")
    return pred, proba, order, classes15


# ------------------------------------------------------------------ statistics

def f1_of(y, pred, c):
    den = int((y == c).sum()) + int((pred == c).sum())
    return 2 * int(((y == c) & (pred == c)).sum()) / den if den else 0.0


def macro(y, pred, classes):
    return float(np.mean([f1_of(y, pred, c) for c in classes]))


def compare(y, after, before, groups, classes):
    """Run 099 bin-paired bootstrap, layout of run 123 `compare`."""
    lo, hi = r099().bootstrap_diff(y.astype(object), after.astype(object), before.astype(object), groups, classes)
    return {"diff_pp": round(100 * (macro(y, after, classes) - macro(y, before, classes)), 2),
            "lo_pp": round(100 * lo, 2), "hi_pp": round(100 * hi, 2),
            "fixes": int(((before != y) & (after == y)).sum()), "breaks": int(((before == y) & (after != y)).sum())}


def verdict(rule, lo, hi, class_diffs):
    """Amendment section 5. Better/worse: interval excludes 0 and the per-class F1 difference has that sign in at least
    75% of the scored classes (rounded up), else inconclusive. Non-inferiority: lower bound above -1.0 point."""
    if rule == "non_inferiority":
        return "non-inferior" if lo > NI_MARGIN_PP else "non-inferiority not shown"
    needed = max(1, math.ceil(0.75 * len(class_diffs)))
    if lo > 0:
        return "better" if sum(d > 0 for d in class_diffs) >= needed else "inconclusive"
    if hi < 0:
        return "worse" if sum(d < 0 for d in class_diffs) >= needed else "inconclusive"
    return "no difference shown"


def comparison_code_check():
    p = pd.read_csv(R099 / "predictions.csv", keep_default_na=False)
    M99 = io.read_json(R099 / "metrics.json")
    got = compare(p.med_class.to_numpy(str), p.IMG092.to_numpy(str), p.LIB_R4.to_numpy(str), p["bin"].to_numpy(str),
                  list(M99["classes_scored"]))
    ref = M99["comparisons"]["IMG092_vs_LIB_R4"]
    need(got == {k: ref[k] for k in got}, f"comparison code differs from run 099: {got} vs {ref}")
    return got


def subset_block(y, pred, groups, mask, classes):
    y, groups = y[mask], groups[mask]
    p = {k: v[mask] for k, v in pred.items()}
    return {"classes": list(classes), "n": int(len(y)), "bins": int(len(set(groups))),
            "crops_by_class": {c: int((y == c).sum()) for c in classes},
            "scores": {k: {"macro_f1": round(100 * macro(y, p[k], classes), 2),
                           "accuracy": round(100 * float((y == p[k]).mean()), 2)} for k in ORDER},
            "comparisons": {n: compare(y, p[a], p[b], groups, classes) for n, a, b, _ in PAIRS}}


def evaluate(rows, pred, proba, order, classes15):
    """rows: member, folder, bin, year, med_class (failed crops already removed). Primary metric rows are those whose
    true class has at least 30 crops (run 117 `score`)."""
    sys.path.insert(0, str(R117))
    import front117
    y_all = rows.med_class.to_numpy(str)
    n_by_class = {c: int((y_all == c).sum()) for c in classes15 if (y_all == c).any()}
    classes = [c for c in classes15 if n_by_class.get(c, 0) >= MIN_CROPS]
    keep = np.isin(y_all, classes)
    y, groups = y_all[keep], rows["bin"].to_numpy(str)[keep]
    P = {k: np.asarray(v, str)[keep] for k, v in pred.items()}
    folders = rows.folder.to_numpy(str)

    scores = {}
    for k in ORDER:
        per = {c: {"support": n_by_class[c], "recall": round(100 * float((P[k][y == c] == c).mean()), 2),
                   "f1": round(100 * f1_of(y, P[k], c), 2)} for c in classes}
        ct = pd.crosstab(pd.Series(y), pd.Series(P[k])).reindex(index=classes, columns=classes15, fill_value=0)
        y_i = np.array([order[k].index(c) for c in y])
        scores[k] = {
            "macro_f1": round(100 * macro(y, P[k], classes), 2), "accuracy": round(100 * float((y == P[k]).mean()), 2),
            "balanced_accuracy": round(100 * float(np.mean([(P[k][y == c] == c).mean() for c in classes])), 2),
            "calibration": front117.calibration(y_i, proba[k][keep], None), "per_class": per,
            "predicted_outside_scored_classes_pct": round(100 * float((~np.isin(P[k], classes)).mean()), 2),
            "confusion_15_columns": {"rows": classes, "columns": classes15, "counts": ct.to_numpy().tolist()}}

    primary = {}
    for name, a, b, rule in PAIRS:
        r = compare(y, P[a], P[b], groups, classes)
        diffs = {c: f1_of(y, P[a], c) - f1_of(y, P[b], c) for c in classes}
        r.update({"a": a, "b": b, "rule": rule, "per_class_f1_diff_pp": {c: round(100 * v, 2) for c, v in diffs.items()},
                  "verdict": verdict(rule, r["lo_pp"], r["hi_pp"], list(diffs.values()))})
        primary[name] = r

    decisions = {
        "P2": ("P2 is better: v3.1 becomes the project's recommended model for sites other than the Med; v3 stays the Med "
               "model, because its offsets were chosen on Med cross-validation."
               if primary["P2"]["verdict"] == "better" else
               f"P2 is not \"better\" ({primary['P2']['verdict']}): v3 stays the only sprint model, and v3.1 is reported as "
               "a diagnostic."),
        "P1": ("P1 is better: the sprint's gain transfers cross-site."
               if primary["P1"]["verdict"] == "better" else
               f"P1 is \"{primary['P1']['verdict']}\": the sprint's gain is not shown to transfer cross-site.")}

    years = rows.year.to_numpy(str)[keep]
    s1c = [c for c in classes if c in S1_CLASSES]
    in_s2 = np.isin(years, S2_YEARS)
    s2c = [c for c in classes if int(((y == c) & in_s2).sum()) >= MIN_CROPS]
    s2 = subset_block(y, P, groups, in_s2 & np.isin(y, s2c), s2c)
    s2.update({"years": list(S2_YEARS), "classes_dropped_below_min": [c for c in classes if c not in s2c]})

    below = {}
    for c, n in n_by_class.items():
        if n < MIN_CROPS:
            m = y_all == c
            below[c] = {"crops": n, "predicted": {k: {str(a): int(b) for a, b in pd.Series(np.asarray(pred[k], str)[m]).value_counts().items()}
                                                  for k in ORDER}}
    by_folder = {}
    for k in ORDER:
        v = np.asarray(pred[k], str)
        by_folder[k] = {f: {str(a): int(b) for a, b in pd.Series(v[folders == f]).value_counts().items()}
                        for f in sorted(set(folders))}

    return {
        "n_predicted": int(len(rows)), "n_scored": int(len(y)), "bins": int(len(set(groups))),
        "classes_scored": {c: n_by_class[c] for c in classes}, "classes_below_min_crops": below,
        "coverage": {k: int((np.asarray(pred[k], str) != "").sum()) for k in ORDER},
        "cohort_by_year": {a: int(b) for a, b in rows.year.value_counts().sort_index().items()},
        "cohort_by_ifcb": {a: int(b) for a, b in rows["bin"].str.split("_").str[1].value_counts().sort_index().items()},
        "cohort_by_folder": {a: int(b) for a, b in rows.folder.value_counts().sort_index().items()},
        "scores": scores, "comparisons": primary, "decisions": decisions,
        "S1_three_genus_classes": subset_block(y, P, groups, np.isin(y, s1c), s1c), "S2_strict_fresh": s2,
        "predictions_by_folder": by_folder,
        "v3_predictions_changed_by_offsets": int((np.asarray(pred["V3"]) != np.asarray(pred["V3_1"])).sum()),
        "bootstrap": {"method": "run 099 bin-paired bootstrap", "draws": 2000, "seed": 42, "group": "ifcb_bin"}}


# ------------------------------------------------------------------ report

def report_text(m):
    sc, cmp = m["scores"], m["comparisons"]
    classes = list(m["classes_scored"])
    iv = lambda v: f"{v['diff_pp']:+.2f} ({v['lo_pp']:+.2f} to {v['hi_pp']:+.2f})"  # noqa: E731
    name = lambda v: f"{SHOW[v['a']]} − {SHOW[v['b']]}"  # noqa: E731
    o, c1, h = m["overlap"], m["checks"]["1_pipeline_reproduction"], m["checks"]["3_hashes"]
    L = ["Fresh cross-site test (first use of this archive)", "",
         "# Run 125: v3 and v3.1 on SYKE-plankton_IFCB_2025", "",
         f"v3.1 (v3 with the offsets set to zero) is a pre-registered candidate labelled **\"{LABEL31}\"**: it was chosen "
         "because runs 123 and 124 on Utö 2021 showed the Med-tuned offsets costing macro-F1 cross-site. No model was "
         "refitted, tuned or calibrated here.", "",
         "## Decisions (fixed in the amendment, applied mechanically)", "",
         f"- {m['decisions']['P2']}", f"- {m['decisions']['P1']}", "",
         "## Primary comparisons (macro-F1, points; bin-paired bootstrap, 2,000 draws, seed 42)", "",
         "| # | Comparison | Difference (95% interval) | Classes up / down | Fixes | Breaks | Verdict |",
         "|---|---|---|---|---|---|---|"]
    for n, v in cmp.items():
        d = list(v["per_class_f1_diff_pp"].values())
        L.append(f"| {n} | {name(v)} | {iv(v)} | {sum(x > 0 for x in d)} / {sum(x < 0 for x in d)} | {v['fixes']:,} | "
                 f"{v['breaks']:,} | {v['verdict']} |")
    L += ["", "P1 to P4: better or worse needs the interval to exclude 0 and the per-class F1 difference to have that sign in "
          f"at least 75% of the {len(classes)} scored classes. P5 is non-inferiority with a margin of −1.0 point. Fixes and "
          "breaks count crops, so they can point the other way from macro-F1.", "",
          "## Scores", "",
          f"Cohort: {m['n_predicted']:,} crops predicted; {m['n_scored']:,} in the {len(classes)} scored classes, "
          f"{m['bins']} IFCB bins. Models predict all 15 Med classes; a prediction outside the scored classes counts as wrong.",
          "",
          "| Model | Macro-F1 | Accuracy | Balanced accuracy | ECE (15 bins) | Brier | Outside the scored classes |",
          "|---|---|---|---|---|---|---|"]
    for k in ORDER:
        s = sc[k]
        L.append(f"| {SHOW[k]}{' (' + LABEL31 + ')' if k == 'V3_1' else ''} | {s['macro_f1']:.2f} | {s['accuracy']:.2f} | "
                 f"{s['balanced_accuracy']:.2f} | {s['calibration']['ece_15']:.4f} | {s['calibration']['brier']:.4f} | "
                 f"{s['predicted_outside_scored_classes_pct']:.2f}% |")
    L += ["", "v3 calibration uses the softmax of the offset-adjusted log-probabilities (run 121 A5 convention).", "",
          "## Per-class F1 / recall", "",
          "| Class | Crops | " + " | ".join(SHOW[k] for k in ORDER) + " |", "|---|---|" + "---|" * len(ORDER)]
    for c in classes:
        L.append(f"| {c} | {m['classes_scored'][c]:,} | "
                 + " | ".join(f"{sc[k]['per_class'][c]['f1']:.2f} / {sc[k]['per_class'][c]['recall']:.2f}" for k in ORDER) + " |")
    for c, b in m["classes_below_min_crops"].items():
        L += ["", f"{c}: {b['crops']} crops, below the 30-crop rule, so kept out of the macro average and of the intervals. "
              "Predictions on them: "
              + "; ".join(f"{SHOW[k]} " + ", ".join(f"{a} {n}" for a, n in b["predicted"][k].items()) for k in ORDER) + "."]
    for key, title in (("S1_three_genus_classes", "Sensitivity S1: genus-level classes, Centric_diatoms dropped"),
                       ("S2_strict_fresh", "Sensitivity S2 (strict-fresh): bins dated 2020 and 2022 to 2024")):
        s = m[key]
        L += ["", f"## {title}", "",
              f"{s['n']:,} crops, {s['bins']} bins; classes: "
              + ", ".join(f"{c} {n:,}" for c, n in s["crops_by_class"].items()) + ". Descriptive."]
        if s.get("classes_dropped_below_min"):
            L.append(f"Classes under 30 crops in this subset, left out: {', '.join(s['classes_dropped_below_min'])}.")
        L += ["", "| Model | Macro-F1 | Accuracy |", "|---|---|---|"]
        L += [f"| {SHOW[k]} | {s['scores'][k]['macro_f1']:.2f} | {s['scores'][k]['accuracy']:.2f} |" for k in ORDER]
        L += ["", "| # | Comparison | Difference (95% interval) |", "|---|---|---|"]
        L += [f"| {n} | {name(cmp[n])} | {iv(v)} |" for n, v in s["comparisons"].items()]
    L += ["", "## Predictions by source folder (three most frequent, % of the folder)", "",
          "| Folder | Crops | " + " | ".join(SHOW[k] for k in ORDER) + " |", "|---|---|" + "---|" * len(ORDER)]
    for f, n in m["cohort_by_folder"].items():
        cells = [", ".join(f"{a} {100 * v / n:.0f}%" for a, v in list(m["predictions_by_folder"][k][f].items())[:3])
                 for k in ORDER]
        L.append(f"| {f} | {n:,} | " + " | ".join(cells) + " |")
    L += ["", "## Cohort and overlap removal", "",
          "| Step | Dropped (all images) | Dropped (mapped) | Mapped remaining |", "|---|---|---|---|",
          f"| Archive PNGs | | | {o['archive_png']['mapped_images']:,} |"]
    for key, title in (("step1_byte_copies", "1. Byte copies of SYKE 2022 / Utö 2021"),
                       ("step2_pixel_copies", "2. Pixel copies"), ("step3_uto2021_cohort_bins", "3. Run 099 Utö 2021 bins"),
                       ("step4_internal_duplicates", "4. Duplicates inside 2025"), ("step5_load_failures", "5. Load failures")):
        s = o[key]
        L.append(f"| {title} | {s['dropped']['all_images']:,} | {s['dropped']['mapped_images']:,} | "
                 f"{s['remaining']['mapped_images']:,} |")
    L += ["", f"Measurement failures at the feature stage: {m['load_or_measure_failures']}.", "",
          "By bin year: " + ", ".join(f"{a} {b:,}" for a, b in m["cohort_by_year"].items()) + ".",
          "By IFCB unit: " + ", ".join(f"{a} {b:,}" for a, b in m["cohort_by_ifcb"].items()) + ".",
          f"Noise-gated share {m['noise_gated_share']:.4f}; library NaN rate {m['library_nan_rate']:.5f}; v3 and v3.1 differ "
          f"on {m['v3_predictions_changed_by_offsets']:,} crops.", "",
          "## Checks", "",
          f"1. **Pipeline reproduction on {c1['n']} Utö 2021 crops: {'passed' if c1['passed'] else 'FAILED'}.** Direct "
          f"measurements differ from the run 099 cache by at most {c1['direct_max_abs_diff']:.1e}; gate flags equal: "
          f"{c1['gate_equal']}. Agreement with run 123: "
          + ", ".join(f"{k} {v:.2f}%" for k, v in c1["agreement_with_run123_pct"].items()) + ".",
          "2. **Coverage:** " + ", ".join(f"{SHOW[k]} {v:,}" for k, v in m["coverage"].items())
          + f" of {m['n_predicted']:,}.",
          f"3. **Hashes: passed.** Run 108 ({h['run108']['checked']} files) and run 122 ({h['run122']['checked']} files) "
          "recompute; the run 092 image head, the run 044 estimators, the three archive MD5 values and the MAPPING.csv "
          "SHA-256 match.",
          "4. **Bootstrap code:** reproduces run 099's stored IMG092 − LIB-R4 comparison.", "",
          "## Limits", "",
          "- Baltic SYKE IFCB data from the same group and instrument type as Utö 2021; fresh images, not an unrelated site.",
          "- SYKE 2022 file names carry no bin, so same-sample siblings of SYKE 2022 images cannot be removed; S2 is the "
          "guard against that.",
          f"- {len(classes)} classes, with a folder mapping made from file names. Keeping Skeletonema and T. levanderi in "
          "Centric_diatoms is a judgment call; S1 drops the class.",
          "- The interval resamples IFCB bins and does not cover site-to-site variation.",
          "- Comparisons across training sets do not isolate method changes: v3, v3.1 and IMG092+A6 were fitted on more "
          "crops than LIB-R4 v2 and IMG092.",
          f"- v3 was selected after seeing results on the Med pool (run 122); v3.1 was {LABEL31} on Utö 2021."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ check 1

def stage_check1():
    check_archive()
    need((HERE / "members.csv").exists(), "run stage manifest first")
    p = pd.read_csv(R099 / "predictions.csv", keep_default_na=False).iloc[:N_CHECK]
    members = p.member.to_numpy(str)
    need(p.member.is_monotonic_increasing, "run 099 cohort is not in member order")
    outdir = WORK / "check1_features"
    extract(UTO, members, outdir)
    fe = load_features(members, outdir)
    with np.load(R099 / "work" / "front" / "front_000.npz", allow_pickle=False) as z:
        f99 = {k: z[k] for k in ("member", "x", "direct", "gated")}
    need(f99["member"].tolist() == members.tolist(), "front_000 order")
    out = {"n": int(len(members)), "failed": int(fe["failed"].sum()),
           "direct_max_abs_diff": float(np.abs(fe["direct"] - f99["direct"]).max()),
           "direct_allclose_atol_1e-6": bool(np.allclose(fe["direct"], f99["direct"], rtol=0, atol=1e-6)),
           "gate_equal": bool(np.array_equal(fe["gated"], f99["gated"])), "gated_crops": int(fe["gated"].sum()),
           "x_min_cosine_vs_run099": float(views.cosine(fe["x"], f99["x"]).min())}
    pred, _, _, _ = predict_all(fe)
    r = pd.read_csv(R123 / "predictions.csv", keep_default_na=False).iloc[:N_CHECK]
    need(r.member.tolist() == members.tolist(), "run 123 prediction order")
    out["agreement_with_run123_pct"] = {
        col: round(100 * float((pred[k] == r[col].to_numpy(str)).mean()), 4)
        for k, col in (("V3", "V3"), ("V3_1", "V3_no_offsets"), ("IMG092_A6", "IMG092_A6"), ("LIB_R4_v2", "LIB_R4_v2"))}
    out["comparison_code_reproduces_run099"] = comparison_code_check()
    out["passed"] = bool(out["failed"] == 0 and out["direct_allclose_atol_1e-6"] and out["gate_equal"]
                         and all(v >= 99.5 for v in out["agreement_with_run123_pct"].values()))
    io.write_json(WORK / "check1.json", out)
    log("check 1", json.dumps(out))
    need(out["passed"], "check 1 failed")


# ------------------------------------------------------------------ features

def stage_features():
    check_archive()
    need(io.read_json(WORK / "check1.json")["passed"], "check 1 has not passed")
    m = read_members()
    lock = WORK / "code_lock.json"
    if not lock.exists():
        io.write_json(lock, {"run125_py_sha256": io.sha256(Path(__file__))})
    need(io.read_json(lock)["run125_py_sha256"] == io.sha256(Path(__file__)), "run125.py changed since features started")
    extract(ZIP, m.member.to_numpy(str), FEAT)


# ------------------------------------------------------------------ score

def stage_score():
    import torch
    need(not (HERE / "metrics.json").exists(), "metrics.json exists: the one-shot pass has already run")
    check_archive()
    c1 = io.read_json(WORK / "check1.json")
    need(c1["passed"], "check 1 has not passed")
    need(io.read_json(WORK / "code_lock.json")["run125_py_sha256"] == io.sha256(Path(__file__)),
         "run125.py changed since features started")
    comparison_code_check()
    m = read_members()
    fe = load_features(m.member.to_numpy(str), FEAT)
    ok = ~fe["failed"]
    rows = m[ok].reset_index(drop=True)
    fe = {k: v[ok] for k, v in fe.items()}
    pred, proba, order, classes15 = predict_all(fe)
    log("predictions done; cuda", torch.cuda.get_device_name())
    cfg = io.read_json(HERE / "config.json")
    metrics = {"run": "125_syke2025_fresh", "status_of_data": "fresh: first use of this archive",
               "v3_1_label": LABEL31, **evaluate(rows, pred, proba, order, classes15),
               "load_or_measure_failures": int((~ok).sum()), "failed_members": m.member[~ok].tolist(),
               "overlap": cfg["overlap"], "noise_gated_share": round(float(fe["gated"].mean()), 4),
               "library_nan_rate": round(float(np.isnan(fe["L"][:, :-1]).mean()), 5),
               "checks": {"1_pipeline_reproduction": c1, "3_hashes": io.read_json(WORK / "hashes.json"),
                          "4_comparison_code_reproduces_run099": True}}
    metrics = json.loads(json.dumps(metrics, allow_nan=False))
    pd.DataFrame({"member": rows.member, "folder": rows.folder, "bin": rows["bin"], "year": rows.year,
                  "med_class": rows.med_class, **{k: pred[k] for k in ORDER}}).to_csv(HERE / "predictions.csv", index=False)
    (HERE / "REPORT.md").write_text(report_text(metrics), encoding="utf-8")
    io.write_json(HERE / "metrics.json", metrics)
    log("scored", {k: metrics["scores"][k]["macro_f1"] for k in ORDER})
    log("comparisons", json.dumps({n: [v["diff_pp"], v["lo_pp"], v["hi_pp"], v["verdict"]]
                                   for n, v in metrics["comparisons"].items()}))


# ------------------------------------------------------------------ selftest (synthetic data only)

def stage_selftest():
    rng = np.random.default_rng(0)
    classes15 = sorted(["Chaetoceros_spp", "Pyramimonas_spp", "Cryptophyceae", "Centric_diatoms", "Thalassionema_spp"]
                       + [f"other_{i}" for i in range(10)])
    y = np.array(["Chaetoceros_spp", "Pyramimonas_spp", "Cryptophyceae", "Centric_diatoms"], dtype="U40")[rng.integers(0, 4, 800)]
    y[:2] = "Thalassionema_spp"
    year = rng.choice(["2018", "2020", "2022"], 800)
    rows = pd.DataFrame({"member": [str(i) for i in range(800)], "folder": y, "med_class": y, "year": year,
                         "bin": [f"D{a}0101T0000{b:02d}_IFCB114" for a, b in zip(year, rng.integers(0, 8, 800))]})
    pred, proba, order = {}, {}, {}
    for k in ORDER:
        p = rng.dirichlet(np.ones(15), 800)
        hit = rng.random(800) < .6
        p[hit, [classes15.index(c) for c in y[hit]]] += 2
        p /= p.sum(1, keepdims=True)
        pred[k], proba[k], order[k] = np.array(classes15)[p.argmax(1)], p, classes15
    m = evaluate(rows, pred, proba, order, classes15)
    stub = {"dropped": {"all_images": 0, "mapped_images": 0}, "remaining": {"all_images": 800, "mapped_images": 800}}
    m.update({"load_or_measure_failures": 0, "noise_gated_share": 0.0, "library_nan_rate": 0.0,
              "overlap": {"archive_png": stub["remaining"], **{k: stub for k in (
                  "step1_byte_copies", "step2_pixel_copies", "step3_uto2021_cohort_bins", "step4_internal_duplicates",
                  "step5_load_failures")}},
              "checks": {"1_pipeline_reproduction": {"n": 512, "passed": True, "direct_max_abs_diff": 0.0, "gate_equal": True,
                                                     "agreement_with_run123_pct": {"V3": 100.0}},
                         "3_hashes": {"run108": {"checked": 1}, "run122": {"checked": 1}}}})
    m = json.loads(json.dumps(m, allow_nan=False))
    text = report_text(m)
    assert text.startswith("Fresh cross-site test (first use of this archive)") and LABEL31 in text
    assert verdict("superiority", .1, 1, [1, 1, 1, -1]) == "better" and verdict("superiority", .1, 1, [1, 1, -1, -1]) == "inconclusive"
    assert verdict("superiority", -2, -.1, [-1, -1, -1, 1]) == "worse" and verdict("non_inferiority", -.9, 1, []) == "non-inferior"
    assert verdict("superiority", -1, 1, [1, 1, 1, 1]) == "no difference shown"
    print("selftest ok: classes", list(m["classes_scored"]), "below", list(m["classes_below_min_crops"]), len(text), "chars")


# ------------------------------------------------------------------ verify

def stage_verify():
    check_archive()
    m = io.read_json(HERE / "metrics.json")
    d = pd.read_csv(HERE / "predictions.csv", keep_default_na=False, dtype=str)
    mem = read_members()
    classes = list(m["classes_scored"])
    s = d[d.med_class.isin(classes)]
    y = s.med_class.to_numpy(str)
    old = pd.concat([pd.read_csv(WORK / f"hash_{k}.csv", keep_default_na=False, dtype=str) for k in ("syke2022", "uto2021")])
    bins99 = set(pd.read_csv(R099 / "predictions.csv", keep_default_na=False)["bin"])
    first_chunk = (FEAT / "chunk_0000.npz").stat().st_mtime
    comparison_code_check()
    out = {
        "check1_passed": io.read_json(WORK / "check1.json")["passed"],
        "coverage_equals_cohort_every_model": len(d) + m["load_or_measure_failures"] == len(mem)
        and all(v == len(d) for v in m["coverage"].values()) and all(int((d[k] != "").sum()) == len(d) for k in ORDER),
        "comparison_code_reproduces_run099": True,
        "predictions_csv_gives_metrics_json": all(round(100 * macro(y, s[k].to_numpy(str), classes), 2)
                                                  == m["scores"][k]["macro_f1"] for k in ORDER),
        "report_matches_metrics_json": (HERE / "REPORT.md").read_text(encoding="utf-8") == report_text(m),
        "no_byte_or_pixel_copy_in_cohort": not (mem.md5.isin(set(old.md5)).any() or mem.pixhash.isin(set(old.pixhash)).any()),
        "no_uto2021_cohort_bin_in_cohort": not mem["bin"].isin(bins99).any(),
        "no_duplicate_bytes_in_cohort": bool(mem.md5.is_unique),
        "members_csv_written_before_first_features": (HERE / "members.csv").stat().st_mtime < first_chunk,
        "amendment_unchanged": io.sha256(HERE / "AMENDMENT.md") == io.read_json(WORK / "hashes.json")["amendment_sha256"],
        "code_unchanged_since_features": io.read_json(WORK / "code_lock.json")["run125_py_sha256"] == io.sha256(Path(__file__))}
    io.write_json(WORK / "verify.json", out)
    log("verify", out)
    need(all(out.values()), out)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    WORK.mkdir(exist_ok=True)
    {"hashes": stage_hashes, "manifest": stage_manifest, "check1": stage_check1, "features": stage_features,
     "selftest": stage_selftest, "score": stage_score, "verify": stage_verify}[sys.argv[1]]()
