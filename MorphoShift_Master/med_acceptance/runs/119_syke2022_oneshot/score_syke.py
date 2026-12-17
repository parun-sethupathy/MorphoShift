"""Phase D one-shot scoring of SYKE-plankton_IFCB_2022 (PROTOCOL_SYKE2022_FINAL.md, run 117).

  score_syke.py --smoke-uto   20 SYKE Utö 2021 crops (run 099 data, already scored there) through the whole pipeline,
                              statistics included (200 draws). Writes only smoke_uto/. Never opens SYKE 2022 images.
  score_syke.py --selftest-f1 the F1 second-pass code path on the same 20 Utö crops, with frozen files standing in
                              for run 118's F1 files (outputs must equal the frozen ones). Writes only smoke_uto/selftest_f1/.
  score_syke.py --full        the single scoring pass over SYKE 2022. Refuses to start unless AMENDMENT.md exists
                              next to this file, the Phase F placeholders are filled, every frozen hash matches, the
                              archive MD5 and the run 117 member lists match, and metrics.json does not exist yet.

Copy this file together with front117.py and libworker117.py into the scoring run's folder. Everything is zero-shot:
nothing is fitted, calibrated or thresholded on SYKE 2022. Use the project venv with -I -B.
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front117 as F  # noqa: E402

RUNS = HERE.parent
ROOT = RUNS.parents[2]
R117 = RUNS / "117_phase_d_prep"
SYKE22 = ROOT / "external_data/SYKE_2022/phytoplankton_labeled.zip"
SYKE22_MD5 = "7fadc894fa922a4e770937c9fb2ac08e"  # recorded at download (datasets_survey.md item 4); re-checked in run 117
UTO21 = ROOT / "external_data/SYKE_Uto2021/phytoplankton_Uto_2021_labeled.zip"
UTO21_MD5 = "aaafe8b377ff8a8516ca65858c32440b"
MEMBERS = R117 / "syke2022_members.csv"
OVERLAP = R117 / "syke2022_overlap_drop.csv"
MEMBERS_SHA = "5702168b1f86b6dbac75cee331aa8cdb3f630cd14decec399366379543ec4fab"
OVERLAP_SHA = "a5c1d3f7397d29c75a181ab55680143f031160c6b5e70b9e62b3244b79cd4109"

# Folder -> Med class (run 099 rule; table and reasons in PROTOCOL_SYKE2022_FINAL.md section 4). All other folders excluded.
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
NI_MARGIN_PP = -1.0  # non-inferiority: lower bound of (model minus comparator) macro-F1 above -1.0 point
TIER_B = 82.0
BLOCK = 100  # second bootstrap: blocks of 100 consecutive file indices within one file-name prefix (wider interval governs)
IDX_RE = re.compile(r"^(.*)_(\d+)\.png$")

# Phase F models, filled from run 118 SCORING_ENTRIES.md (run 119 edit, before the amendment; paths relative to the
# project root). A glass-box entry is a run-108-format bundle (keys LIB_R4_v2 or head, ridge, pca, names,
# library_columns, library_fill_median, swap, kept_input_columns, schema_23); a twin entry is an image-only estimator
# with predict_proba over 386 Swin features. F2 and its twin read the first-pass (frozen) Swin features. F2 has its OWN
# 16-concept estimators (run 118, refitted on clean, noise and blur rows, run 044 format, read by the frozen
# `restore(path, 386, 16)`); its Ridge, PCA and head were fitted on their estimates, so the "estimators" key is required.
# F1 failed adoption in run 116 ("F1 scored: no" in run 118 SCORING_ENTRIES.md), so F1 and F1_TWIN are None.
_R118 = "MorphoShift_Master/med_acceptance/runs/118_phase_f_freeze/"
PHASE_F = {
    "F2": {
        "kind": "glass",
        "path": _R118 + "f2_bundle.joblib",
        "sha256": "c965505ad6bdfb4642c97d46abb280edc384c98afa9b1120d4c14b5c163d7d2b",
        "twin": "F2_TWIN",
        "estimators": [
            {"path": _R118 + "f2_estimator_seed42.pt", "sha256": "25695ba039970c85aab0a05d30969f6486f36ba3b5e8ce548e578ac9414bf4fe"},
            {"path": _R118 + "f2_estimator_seed43.pt", "sha256": "51e5c527d506512b336e3161f78d3832357c6d75fe74cccbd77f6e35fdce510d"},
            {"path": _R118 + "f2_estimator_seed44.pt", "sha256": "86c22feb10a99918be1b9581e6aa3073ebd7d264045e564e299bbdaff2a2715b"},
        ],
    },
    "F2_TWIN": {
        "kind": "twin",
        "path": _R118 + "f2_twin.joblib",
        "sha256": "606ce111e71ab5f7962afbaf5a7718a10733c3f2506ea54b3d14d551de471749",
    },
    "F1": None,
    "F1_TWIN": None,
}
SCORING_ENTRIES = "SCORING_ENTRIES.md"  # in the run 118 folder
F1_LINE = re.compile(r"^\s*F1 scored:\s*(yes|no)\s*$", re.I | re.M)
SIGN_SHARE = 0.75  # a better/worse verdict needs the per-class F1 difference to share its sign in >= 3 of 4 classes
MODEL_ORDER = ["V2", "LIB_R4", "IMG092", "F2", "F2_TWIN", "F1", "F1_TWIN", "REF044", "LIB_R0"]
DESCRIPTIVE = {"REF044", "LIB_R0"}


# ---------------------------------------------------------------- cohort

def cohort(members, overlap):
    """Mapped, cleaned SYKE 2022 cohort (run 099 section 3 plus the overlap drop). Returns (rows, stats)."""
    df = members[members.member.str.lower().str.endswith(".png")].sort_values("member").reset_index(drop=True)
    df["med"] = df.folder.map(MAPPING).fillna("")
    st = {"archive_images": int(len(df)), "mapped_images": int((df.med != "").sum()),
          "mapped_by_folder": df[df.med != ""].folder.value_counts().sort_index().to_dict()}
    drop, conflict, same = set(), 0, 0
    for _, g in df[df.duplicated("md5", keep=False)].groupby("md5"):
        mapped = g[g.med != ""]
        if mapped.empty:
            continue
        if g.med.nunique() > 1:  # "" (excluded folder) counts as its own label
            conflict += 1
            drop.update(mapped.index)
        else:
            same += 1
            drop.update(mapped.index[1:])
    ov = set(overlap.md5)
    ovdrop = set(df.index[(df.med != "") & df.md5.isin(ov)])
    keep = df[(df.med != "") & ~df.index.isin(drop | ovdrop)].reset_index(drop=True)
    st.update({"same_label_dup_groups": same, "conflicting_label_dup_groups": conflict,
               "mapped_dropped_as_duplicates": len(drop), "mapped_dropped_overlap_uto21_or_dap_sea": len(ovdrop - drop),
               "cohort_before_load_check": int(len(keep))})
    m = keep.file.str.extract(IDX_RE)
    keep["block"] = keep.folder + "/" + m[0] + "/" + (m[1].astype(int) // BLOCK).astype(str)
    keep["src"] = "syke22"
    return keep, st


# ---------------------------------------------------------------- prediction

def v2_inputs(b, est, Lfull, x, schema):
    """Zero-shot inputs of a run-108-format bundle: estimates with FeretDiameter swapped for qc_log_major_px, library
    columns filled with the bundle medians, residual PCs from the bundle's Ridge and PCA (run 108 full_matrices, applied)."""
    L23, qc = Lfull[:, :-1], Lfull[:, -1]
    Lk = np.where(np.isnan(L23), b["library_fill_median"], L23)
    a = est.copy()
    (orig, sw), = b["swap"].items()
    j = list(schema).index(orig)
    a[:, j] = np.where(np.isnan(qc), sw["fill_median"], qc)
    keep = [list(b["schema_23"]).index(c) for c in b["kept_input_columns"]]
    N = np.column_stack((a[:, keep], Lk))
    X = np.column_stack((N, b["pca"].transform(x - b["ridge"].predict(N))))
    assert X.shape[1] == len(b["names"]), (X.shape, len(b["names"]))
    return X


def residual_share(m, X, kd):
    extra = set(range(X.shape[1] - kd, X.shape[1]))
    c = np.abs(m.eval_terms(X))
    c = c.sum(axis=2) if c.ndim == 3 else c
    mask = np.array([any(f in extra for f in t) for t in m.term_features_])
    return c[:, mask].sum(1) / np.maximum(c.sum(1), 1e-12)


def spec_hashes(spec):
    """Every (path, sha256) a Phase F entry depends on."""
    out = [(spec["path"], spec["sha256"])]
    if spec.get("encoder"):
        out.append((spec["encoder"]["path"], spec["encoder"]["sha256"]))
    out += [(e["path"], e["sha256"]) for e in spec.get("estimators", [])]
    return out


def f1_listed():
    """Reads run 118's SCORING_ENTRIES.md. Returns (True/False/None, text): None when run 118 has not written it."""
    folders = sorted(RUNS.glob("118_*"))
    if len(folders) != 1 or not (folders[0] / SCORING_ENTRIES).exists():
        return None, ""
    text = (folders[0] / SCORING_ENTRIES).read_text(encoding="utf-8")
    m = F1_LINE.findall(text)
    if len(m) != 1:
        raise SystemExit(f"{SCORING_ENTRIES} must contain exactly one line 'F1 scored: yes' or 'F1 scored: no'")
    return m[0].lower() == "yes", text


def phase_f_entries(for_full):
    flag, text = f1_listed()
    if for_full and flag is None:
        raise SystemExit(f"run 118 {SCORING_ENTRIES} missing")
    out = {}
    for k, spec in PHASE_F.items():
        if spec is None:
            continue
        unfilled = "<run 118>" in json.dumps(spec)
        if k.startswith("F1"):
            if not flag:  # "F1 scored: no", or no run 118 file yet: the F1 path does not run
                continue
            if unfilled:
                raise SystemExit(f"{SCORING_ENTRIES} says F1 is scored but {k} still has run 118 placeholders")
            missing = [h for _, h in spec_hashes(spec) if h not in text]
            if missing:
                raise SystemExit(f"{k}: SHA-256 not listed in {SCORING_ENTRIES}: {missing}")
        elif unfilled:
            if for_full:
                raise SystemExit(f"Phase F entry {k} still has run 118 placeholders")
            continue
        out[k] = spec
    return out


def f1_features(rows, folder, ev, Image, Swin_T_Weights, enc_path, sources):
    """Second Swin pass for a fine-tuned encoder: the frozen features[:6] with features[4:6] replaced by run 118's
    blocks, pooled by the frozen `prior.encode` (same preparation, fp16 rounding and image-size columns as the first
    pass). Chunked and resumable. Returns (x [n, 386], failed [n])."""
    import torch
    folder.mkdir(parents=True, exist_ok=True)
    prior = ev.prior
    net = prior.encoder().features[:6].eval()
    st = torch.load(enc_path, map_location="cpu", weights_only=True)
    net[4:6].load_state_dict(st["blocks"])
    net.eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    import zipfile
    src = {k: (zipfile.ZipFile(p) if str(p).lower().endswith(".zip") else str(p)) for k, p in sources.items()}
    xs, fs = [], []
    for c, s0 in enumerate(range(0, len(rows), F.CHUNK)):
        path = folder / f"chunk_{c:04d}.npz"
        block = rows.iloc[s0:s0 + F.CHUNK]
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if z["member"].tolist() != block.member.tolist():
                    raise ValueError(f"F1 chunk {c} does not match the cohort order")
                xs.append(z["x"])
                fs.append(z["failed"])
            continue
        bx, bf = [], []
        for b in range(0, len(block), 8):
            images, ok = [], []
            for row in block.iloc[b:b + 8].itertuples(index=False):
                try:
                    with F._open(src, row.src, row.member, Image) as im:
                        images.append(im.convert("L"))
                    ok.append(True)
                except Exception as e:
                    F.log("F1 load failure", row.member, repr(e))
                    images.append(Image.new("L", (64, 64), 128))
                    ok.append(False)
            bx.append(prior.encode(images, net, transform))
            bf += [not o for o in ok]
        tmp = folder / f"chunk_{c:04d}.partial.npz"
        np.savez(tmp, member=block.member.to_numpy(dtype=str), x=np.concatenate(bx), failed=np.asarray(bf))
        import os as _os
        _os.replace(tmp, path)
        xs.append(np.concatenate(bx))
        fs.append(np.asarray(bf))
        F.log(f"F1 chunk {c + 1} done [{folder.name}]")
    return np.concatenate(xs), np.concatenate(fs)


def add_f1_passes(rows, work, ev, Image, Swin, fe, fentries, sources):
    """Runs one second pass per distinct F1 encoder and stores x_<entry> in fe; failures join fe['failed']."""
    done = {}
    for k, spec in fentries.items():
        if not spec.get("encoder"):
            continue
        enc = ROOT / spec["encoder"]["path"]
        if F.sha(enc) != spec["encoder"]["sha256"]:
            raise SystemExit(f"{k}: encoder SHA-256 differs from run 118")
        key = spec["encoder"]["sha256"]
        if key not in done:
            done[key] = f1_features(rows, work / f"f1_{key[:12]}", ev, Image, Swin, enc, sources)
        fe[f"x_{k}"] = done[key][0]
        fe["failed"] = fe["failed"] | done[key][1]
    return fe


def predict(ev, models, fe, schema, fentries):
    import joblib
    est = ev.prior.forecast(models["ensemble"], fe["x"], fe["direct"])
    b96 = models["bundle"]
    L23 = fe["L"][:, :-1]
    L96 = np.where(np.isnan(L23), b96["library_fill_median"], L23)
    pred, proba, pcls = {}, {}, {}
    p, pr, _, share96, pc = ev.predict_all(fe, L96, np.zeros((len(L96), 16)), np.zeros(len(L96), bool), models, schema)
    for k in ("LIB_R4", "IMG092", "REF044", "LIB_R0"):
        pred[k], proba[k], pcls[k] = np.asarray(p[k], dtype=object), pr[k], list(pc[k])
    # run 108 bundle: written by run 108 stage_fit (project file, hash-locked in its frozen.json), so trusted and local
    b2 = joblib.load(F.R108 / "models.joblib")
    X2 = v2_inputs(b2, est, fe["L"], fe["x"], schema)
    m2 = b2["LIB_R4_v2"]
    pred["V2"], proba["V2"], pcls["V2"] = np.asarray(m2.predict(X2), dtype=object), m2.predict_proba(X2), list(m2.classes_)
    shares = {"V2": residual_share(m2, X2, 4), "LIB_R4": share96}
    for k, spec in fentries.items():
        path = ROOT / spec["path"]
        if F.sha(path) != spec["sha256"]:
            raise SystemExit(f"{k}: SHA-256 differs from run 118")
        obj = joblib.load(path)  # run 118 project bundle, hash-checked above
        xk = fe.get(f"x_{k}", fe["x"])  # F1: features of its own encoder (second pass)
        if spec["kind"] == "glass":
            m = obj.get("LIB_R4_v2", obj.get("head"))
            if spec.get("estimators"):
                ens = []
                for e in spec["estimators"]:
                    if F.sha(ROOT / e["path"]) != e["sha256"]:
                        raise SystemExit(f"{k}: estimator SHA-256 differs from run 118")
                    ens.append(ev.blur.restore(ROOT / e["path"], 386, 16))  # frozen loader; run 118 project files
                estk = ev.prior.forecast(ens, xk, fe["direct"])
            else:
                estk = est
            X = v2_inputs(obj, estk, fe["L"], xk, schema)
            shares[k] = residual_share(m, X, 4)
        else:
            m, X = obj, xk
        pred[k], proba[k], pcls[k] = np.asarray(m.predict(X), dtype=object), m.predict_proba(X), list(m.classes_)
    return pred, proba, pcls, shares, est


# ---------------------------------------------------------------- scoring

def verdict(rule, lo, hi, class_diffs):
    """Verdict from the governing interval (pp) and the per-class F1 differences. A "better" or "worse" verdict also
    needs the per-class differences to share its sign in at least 75% of the scored classes (3 of 4), else
    "inconclusive". Non-inferiority shown is not a better/worse verdict and needs no sign check."""
    import math
    need = max(1, math.ceil(SIGN_SHARE * len(class_diffs)))
    pos, neg = sum(d > 0 for d in class_diffs), sum(d < 0 for d in class_diffs)
    if rule == "descriptive":
        return None
    if rule == "non_inferiority":
        if lo > NI_MARGIN_PP:
            return "non-inferior"
        return "worse" if neg >= need else "inconclusive"
    if lo > 0:
        return "better" if pos >= need else "inconclusive"
    if hi < 0:
        return "worse" if neg >= need else "inconclusive"
    return "no difference shown"


def score(rows, pred, proba, pcls, shares, fe_kept, draws, fentries):
    y = rows.med.to_numpy(dtype=object)
    counts = pd.Series(y).value_counts()
    all_cls = list(pcls["V2"])
    for k in pcls:
        assert sorted(pcls[k]) == sorted(all_cls), k
    scored = [c for c in all_cls if counts.get(c, 0) >= MIN_CROPS]
    order = scored + [c for c in all_cls if c not in scored]
    ci_ = {c: i for i, c in enumerate(order)}
    keepy = np.isin(y, scored)
    k, C = len(scored), len(order)
    y_i = np.array([ci_[c] for c in y[keepy]])
    P = {m: np.array([ci_[c] for c in pred[m][keepy]]) for m in pred}
    res = {"classes_scored": {c: int(counts[c]) for c in scored},
           "classes_below_min": {c: int(v) for c, v in counts.items() if v < MIN_CROPS}, "n_scored": int(keepy.sum()),
           "models": {}}
    for m in pred:
        K = F.confusion(y_i, P[m], C)
        st = F.stat_set(K, k)
        tp, t, pp = np.diag(K)[:k], K.sum(1)[:k], K.sum(0)[:k]
        cols = [pcls[m].index(c) for c in order]
        pb = proba[m][keepy][:, cols]
        st.update(F.calibration(y_i, pb, k))
        st.update({"bray_curtis": F.bray_curtis(y_i, P[m], C),
                   "per_class": {c: {"support": int(t[i]), "recall": round(float(tp[i] / max(t[i], 1)), 4),
                                     "f1": round(float(2 * tp[i] / max(t[i] + pp[i], 1)), 4)} for i, c in enumerate(scored)},
                   "predicted_outside_scored_pct": round(100 * float((P[m] >= k).mean()), 2),
                   "confusion": {"rows": scored, "columns": order, "counts": K[:k].astype(int).tolist()},
                   "descriptive_only": m in DESCRIPTIVE})
        res["models"][m] = st
    pairs = [("V2", "IMG092", "non_inferiority"), ("V2", "LIB_R4", "superiority")]
    for f_, spec in fentries.items():
        if spec["kind"] == "glass":
            pairs += [(f_, spec["twin"], "non_inferiority"), (f_, "V2", "superiority")]
    pairs += [("LIB_R4", "IMG092", "descriptive"), ("V2", "REF044", "descriptive"), ("V2", "LIB_R0", "descriptive")]
    pairs = [p for p in pairs if p[0] in P and p[1] in P]
    boots = {"image": F.boot_paired(y_i, P, C, k, None, draws),
             "block": F.boot_paired(y_i, P, C, k, rows.block.to_numpy()[keepy], draws)}
    for name, bt in boots.items():
        for m in P:
            res["models"][m][f"ci_{name}"] = {s: F.ci(bt[m][s]) for s in F.STATS}
    res["comparisons"] = {}
    for a, b_, rule in pairs:
        d = 100 * (res["models"][a]["macro_f1"] - res["models"][b_]["macro_f1"])
        r = {"diff_pp": round(d, 2), "rule": rule}
        for name, bt in boots.items():
            lo, hi = F.ci(100 * (bt[a]["macro_f1"] - bt[b_]["macro_f1"]))
            r[f"ci_pp_{name}"] = [round(lo, 2), round(hi, 2)]
        lo = min(r["ci_pp_image"][0], r["ci_pp_block"][0])  # the wider interval governs
        hi = max(r["ci_pp_image"][1], r["ci_pp_block"][1])
        r["governing_interval_pp"] = [lo, hi]
        cd = {c: round(res["models"][a]["per_class"][c]["f1"] - res["models"][b_]["per_class"][c]["f1"], 4) for c in scored}
        r["per_class_f1_diff"] = cd
        r["verdict"] = verdict(rule, lo, hi, list(cd.values()))
        r["passes"] = {"non_inferiority": r["verdict"] == "non-inferior", "superiority": r["verdict"] == "better",
                       "descriptive": None}[rule]
        r["accuracy_diff_pp"] = round(100 * (res["models"][a]["accuracy"] - res["models"][b_]["accuracy"]), 2)
        res["comparisons"][f"{a}_minus_{b_}"] = r
    res["tier_b"] = {m: {"macro_f1_pct": round(100 * res["models"][m]["macro_f1"], 2),
                         "meets_0.82": bool(100 * res["models"][m]["macro_f1"] >= TIER_B)}
                     for m in pred if m == "V2" or (m in fentries and fentries[m]["kind"] == "glass")}
    # S1: the three genus-level classes (descriptive)
    s1 = [c for c in S1_CLASSES if c in scored]
    m1 = np.isin(y[keepy], s1)
    o1 = s1 + [c for c in order if c not in s1]
    c1 = {c: i for i, c in enumerate(o1)}
    y1 = np.array([c1[c] for c in y[keepy][m1]])
    P1 = {m: np.array([c1[c] for c in pred[m][keepy][m1]]) for m in pred}
    res["S1_three_genus_classes"] = {"classes": s1, "n": int(m1.sum()), "macro_f1": {
        m: round(F.stat_set(F.confusion(y1, P1[m], len(o1)), len(s1))["macro_f1"], 4) for m in P1}}
    res["predictions_by_folder"] = {m: {f: g.value_counts().to_dict() for f, g in
                                        pd.Series(pred[m][keepy], index=rows.folder[keepy].to_numpy()).groupby(level=0)}
                                    for m in pred}
    res["residual_share_mean"] = {m: round(float(s[keepy].mean()), 4) for m, s in shares.items()}
    res["library_nan_rate"] = round(float(np.isnan(fe_kept["L"]).mean()), 5)
    res["noise_gated_share"] = round(float(fe_kept["gated"].mean()), 4)
    res["bootstrap"] = {"draws": draws, "seed": 42, "first": "paired image bootstrap (no sample ids in SYKE 2022)",
                        "second": f"paired block bootstrap, blocks of {BLOCK} consecutive file indices per name prefix", "rule": "a comparison passes only if the lower bound of both intervals clears its threshold",
                        "sign_rule": "better/worse verdicts need the per-class F1 difference to share the sign in >= 3 of 4 classes, else inconclusive",
                        "caveat": "about 114 samples lie behind SYKE 2022 and crops are not independent; both intervals are optimistic"}
    return res


# ---------------------------------------------------------------- main

def run_smoke():
    out = HERE / "smoke_uto"
    out.mkdir(exist_ok=True)
    F.LOG[0] = out / "smoke_log.txt"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # smoke runs are CPU-only
    t0 = time.time()
    F.log("=== score_syke smoke on 20 Utö 2021 crops (run 099 data) ===")
    if F.sha(UTO21, "md5") != UTO21_MD5:
        raise SystemExit("Utö 2021 archive MD5 differs")
    ev, Image, ImageFilter, Swin = F.setup()
    frozen = F.check_frozen(ev)
    import cpu_shim117  # smoke only: frozen CUDA functions replaced in memory by CPU copies
    frozen["cpu_shim"] = cpu_shim117.apply(ev)
    cfg = F.jread(ev.LEAD / "config.json")
    schema, thr = cfg["schema"], cfg["noise_threshold"]
    p99 = pd.read_csv(RUNS / "099_syke_confirmation/predictions.csv", keep_default_na=False)
    rows = p99.sample(20, random_state=0).sort_values("member").reset_index(drop=True)
    rows = rows.rename(columns={"med_class": "med"})
    rows["src"] = "uto21"
    m = rows.member.str.split("/").str[-1].str.extract(r"^(D\d{8}T\d{6}_IFCB\d+)_(\d+)\.png$")
    rows["block"] = m[0]
    fe = F.features(rows, out / "features", ev, Image, ImageFilter, Swin, thr, F.lib_columns(ev), {"uto21": UTO21}, workers=1)
    fentries = phase_f_entries(False)  # Phase F entries once run 118 has filled them (F1 only if SCORING_ENTRIES says yes)
    fe = add_f1_passes(rows, out, ev, Image, Swin, fe, fentries, {"uto21": UTO21})
    models = ev.load_models()  # project bundles listed in run 097 frozen.json, hash-checked above
    pred, proba, pcls, shares, _ = predict(ev, models, fe, schema, fentries)
    agree = {k: int((pred[k] == rows[k].to_numpy(dtype=object)).sum()) for k in ("LIB_R4", "IMG092", "REF044", "LIB_R0")}
    # 20 crops are too few for the 30-crop class rule; the smoke run lowers it to 1 to exercise the code path only
    global MIN_CROPS
    MIN_CROPS = 1
    res = score(rows, pred, proba, pcls, shares, fe, 200, fentries)
    rep = {"n": len(rows), "phase_f_entries": sorted(fentries), "f1_second_pass": sorted(k for k in fe if k.startswith("x_")), "failed": int(fe["failed"].sum()), "x_shape": list(fe["x"].shape), "L_shape": list(fe["L"].shape),
           "library_nan_rate": float(np.isnan(fe["L"]).mean()), "finite_x": bool(np.isfinite(fe["x"]).all()),
           "agreement_with_run099_predictions_of_20": agree, "v2_predictions": pd.Series(pred["V2"]).value_counts().to_dict(),
           "statistics_path_ran": sorted(res["comparisons"]), "frozen": frozen, "device": "cpu",
           "seconds": round(time.time() - t0), "note": "smoke test on run 099 Utö 2021 crops; not a result"}
    F.jwrite(out / "smoke_report.json", rep)
    F.log("SMOKE OK", json.dumps(rep, default=str))


def run_full():
    F.LOG[0] = HERE / "run_log.txt"
    if not (HERE / "AMENDMENT.md").exists():
        raise SystemExit("AMENDMENT.md missing next to score_syke.py")
    if (HERE / "metrics.json").exists():
        raise SystemExit("metrics.json exists: the one-shot pass has already run")
    fentries = phase_f_entries(True)
    t0 = time.time()
    F.log("=== SYKE 2022 one-shot pass ===")
    md5 = F.sha(SYKE22, "md5")
    if md5 != SYKE22_MD5:
        raise SystemExit(f"archive MD5 {md5} != {SYKE22_MD5}")
    for p, h in ((MEMBERS, MEMBERS_SHA), (OVERLAP, OVERLAP_SHA)):
        if F.sha(p) != h:
            raise SystemExit(f"{p.name} SHA-256 differs from run 117")
    ev, Image, ImageFilter, Swin = F.setup()
    frozen = F.check_frozen(ev)
    cfg = F.jread(ev.LEAD / "config.json")
    schema, thr = cfg["schema"], cfg["noise_threshold"]
    rows, cst = cohort(pd.read_csv(MEMBERS, keep_default_na=False, dtype=str), pd.read_csv(OVERLAP, keep_default_na=False, dtype=str))
    F.log("cohort", json.dumps(cst))
    workers = int(os.environ.get("SCORE_WORKERS", "2"))
    fe = F.features(rows, HERE / "work" / "features", ev, Image, ImageFilter, Swin, thr, F.lib_columns(ev), {"syke22": SYKE22}, workers)
    fe = add_f1_passes(rows, HERE / "work", ev, Image, Swin, fe, fentries, {"syke22": SYKE22})  # F1 only, if listed
    models = ev.load_models()  # project bundles listed in run 097 frozen.json, hash-checked above
    pred, proba, pcls, shares, _ = predict(ev, models, fe, schema, fentries)
    ok = ~fe["failed"]
    dropped = rows.member[~ok].tolist()
    rows = rows[ok].reset_index(drop=True)
    pred = {k: v[ok] for k, v in pred.items()}
    proba = {k: v[ok] for k, v in proba.items()}
    shares = {k: v[ok] for k, v in shares.items()}
    fek = {k: v[ok] for k, v in fe.items()}
    # run 119 edit (order only): every prediction is written to disk before any metric is computed
    pd.DataFrame({"member": rows.member, "folder": rows.folder, "med_class": rows.med, **{k: v for k, v in pred.items()},
                  **{f"residual_share_{k}": np.round(v, 5) for k, v in shares.items()}, "gated": fek["gated"]}).to_csv(
        HERE / "predictions.csv", index=False)
    F.log("predictions.csv written", len(rows), "rows; computing metrics")
    res = score(rows, pred, proba, pcls, shares, fek, 2000, fentries)
    res.update({"cohort_cleaning": cst, "load_or_measure_failures_dropped": len(dropped), "dropped_members": dropped,
                "frozen": frozen, "archive_md5": md5, "seconds": round(time.time() - t0),
                "published_context": {"kraft_2022_test_weighted_f1": 0.95,
                                      "note": "within-dataset stratified 60/20/20 split, weighted F1, test set half unclassifiable images; split not published; context only"}})
    F.jwrite(HERE / "metrics.json", res)
    F.jwrite(HERE / "config.json", {"score_syke_py_sha256": F.sha(Path(__file__)), "front117_py_sha256": F.sha(HERE / "front117.py"),
                                    "libworker117_py_sha256": F.sha(HERE / "libworker117.py"), "amendment_sha256": F.sha(HERE / "AMENDMENT.md"),
                                    "mapping": MAPPING, "min_crops": MIN_CROPS, "ni_margin_pp": NI_MARGIN_PP, "tier_b": TIER_B,
                                    "phase_f": PHASE_F, "workers": workers})
    F.log("DONE", {m: round(100 * res["models"][m]["macro_f1"], 2) for m in res["models"]},
          {k: (v["diff_pp"], v["governing_interval_pp"], v["verdict"]) for k, v in res["comparisons"].items()})


def run_selftest_f1():
    """Exercises the F1 code path before run 118 exists, on the 20 smoke crops (CPU): the "F1 encoder" is the frozen
    encoder's own features[4:6] blocks, the "F1 estimators" are the frozen run 044 files, the "F1 glass-box bundle" is
    run 108 and the "F1 twin" is the run 092 head. The second pass must then reproduce the first exactly, and F1 and
    F1_TWIN must predict as V2 and IMG092. Writes only smoke_uto/selftest_f1/. Bypasses the SCORING_ENTRIES gate."""
    import torch
    out = HERE / "smoke_uto"
    sd = out / "selftest_f1"
    sd.mkdir(parents=True, exist_ok=True)
    F.LOG[0] = sd / "selftest_log.txt"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    ev, Image, ImageFilter, Swin = F.setup()
    frozen = F.check_frozen(ev)
    import cpu_shim117
    frozen["cpu_shim"] = cpu_shim117.apply(ev)
    cfg = F.jread(ev.LEAD / "config.json")
    schema, thr = cfg["schema"], cfg["noise_threshold"]
    p99 = pd.read_csv(RUNS / "099_syke_confirmation/predictions.csv", keep_default_na=False)
    rows = p99.sample(20, random_state=0).sort_values("member").reset_index(drop=True).rename(columns={"med_class": "med"})
    rows["src"] = "uto21"
    rows["block"] = rows.member.str.split("/").str[-1].str.extract(r"^(D\d{8}T\d{6}_IFCB\d+)_")[0]
    fe = F.features(rows, out / "features", ev, Image, ImageFilter, Swin, thr, F.lib_columns(ev), {"uto21": UTO21}, workers=1)
    enc = sd / "frozen_blocks_as_f1_encoder.pt"
    net = ev.prior.encoder().features[:6]
    torch.save({"blocks": {k: v.cpu() for k, v in net[4:6].state_dict().items()}}, enc)
    rel = lambda p: os.path.relpath(p, ROOT)  # noqa: E731
    est = [{"path": rel(ev.LEAD / f"noise_seed{s_}.pt"), "sha256": F.sha(ev.LEAD / f"noise_seed{s_}.pt")} for s_ in ev.prior.SEEDS]
    e = {"path": rel(enc), "sha256": F.sha(enc)}
    entries = {"F1": {"kind": "glass", "path": rel(F.R108 / "models.joblib"), "sha256": F.sha(F.R108 / "models.joblib"),
                      "twin": "F1_TWIN", "encoder": e, "estimators": est},
               "F1_TWIN": {"kind": "twin", "path": rel(RUNS / "092_full_training/image_only.joblib"),
                           "sha256": F.sha(RUNS / "092_full_training/image_only.joblib"), "encoder": e}}
    fe = add_f1_passes(rows, sd, ev, Image, Swin, fe, entries, {"uto21": UTO21})
    models = ev.load_models()
    pred, proba, pcls, shares, _ = predict(ev, models, fe, schema, entries)
    global MIN_CROPS
    MIN_CROPS = 1
    res = score(rows, pred, proba, pcls, shares, fe, 200, entries)
    rep = {"x_F1_max_abs_diff": float(np.abs(fe["x_F1"] - fe["x"]).max()),
           "x_F1_TWIN_max_abs_diff": float(np.abs(fe["x_F1_TWIN"] - fe["x"]).max()),
           "F1_equals_V2": bool((pred["F1"] == pred["V2"]).all()), "F1_TWIN_equals_IMG092": bool((pred["F1_TWIN"] == pred["IMG092"]).all()),
           "F1_proba_max_abs_diff_vs_V2": float(np.abs(proba["F1"] - proba["V2"]).max()),
           "comparisons_ran": sorted(res["comparisons"]), "verdicts": {k: v["verdict"] for k, v in res["comparisons"].items()},
           "frozen": frozen, "note": "self-test of the F1 code path with frozen files standing in for F1; not a result"}
    ok = rep["x_F1_max_abs_diff"] == 0 and rep["F1_equals_V2"] and rep["F1_TWIN_equals_IMG092"]
    rep["passed"] = bool(ok)
    F.jwrite(sd / "selftest_report.json", rep)
    F.log("SELFTEST F1 PATH", "OK" if ok else "FAILED", json.dumps(rep, default=str))
    if not ok:
        raise SystemExit("F1 path self-test failed")


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    if "--smoke-uto" in sys.argv:
        run_smoke()
    elif "--selftest-f1" in sys.argv:
        run_selftest_f1()
    elif "--full" in sys.argv:
        run_full()
    else:
        print(__doc__)
