"""Run 112: exact WHOI22 (Sosik & Olson 2007 supplement split), Track A. See AMENDMENT.md (written before any image is decoded).

  run112.py smoke   50 training crops through the front end
  run112.py all     resumable chain: features(6,600) -> fits (both directions) -> one scoring pass -> metrics.json
Run with -I -B. Front end and head code of runs 110/111 are imported unchanged (read-only).
"""

import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ROOT = RUNS.parents[2]
WORK = OUT / "work"
LOG = OUT / "run_log.txt"
ZIPS = {"s2": ROOT / "external_data/WHOI22/lom320075204-sup-0002.zip", "s3": ROOT / "external_data/WHOI22/lom320075204-sup-0003.zip"}
PROTOCOL = RUNS / "109_phase_c_protocols/PROTOCOL_WHOI22.md"


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


Z = load("run111", RUNS / "111_zoolake/run111.py")  # imports run 110 as Z.R
R = Z.R
R.ZIPS = dict(ZIPS)
R.LOG = LOG
Z.WORK = WORK  # Z.feats writes its chunk folders under this
log = R.log
jread, jwrite, sha = R.jread, R.jwrite, R.sha

# G1 descriptive variant: only the two WHOI22 classes with a clear counterpart (declared in the amendment)
G1_PAIRS = [("skel_end_pts", "Chaetoceros", 1), ("Solidity", "Chaetoceros", -1), ("Eccentricity", "Rhizosolenia", 1)]
R.G1_WHOI = G1_PAIRS

DIRECTIONS = {"A_s3train_s2test": ("s3", "s2"), "B_s2train_s3test": ("s2", "s3")}
SPECS = [("V2", "v2", True, 4), ("LIB_D", "lib_d", True, 4), ("R4", "r4", False, 4), ("IMG", None, None, 4),
         ("V2_k0", "v2", True, 0), ("LIB_D_k0", "lib_d", True, 0), ("R4_k0", "r4", False, 0)]
PAIRS = [("V2", "IMG"), ("V2", "R4"), ("V2_G1", "V2"), ("R4", "IMG"), ("LIB_D", "IMG"), ("V2", "LIB_D"), ("V2_k0", "V2"), ("V2_k0", "IMG")]


def rows_clean():
    """Hash-based cleaning per direction. Unreadable members (CRC failure) are already dropped by the manifest."""
    df = pd.read_csv(WORK / "members.csv", keep_default_na=False, dtype=str)
    df = df[df.bad == ""].reset_index(drop=True)
    out = {}
    for name, (trk, tek) in DIRECTIONS.items():
        tr, te = df[df.zip == trk], df[df.zip == tek]
        st = {"train_members": len(tr), "test_members": len(te)}
        tr, c = Z.clean_dups(tr)
        st["train_dups"] = c
        te, c = Z.clean_dups(te)
        st["test_dups"] = c
        leak = tr.md5.isin(set(te.md5))
        st["train_dropped_hash_in_test"] = int(leak.sum())
        tr = tr[~leak].reset_index(drop=True)
        st["train_after"], st["test_after"] = len(tr), len(te)
        st["train_counts"] = tr.cls.value_counts().sort_index().to_dict()
        st["test_counts"] = te.cls.value_counts().sort_index().to_dict()
        out[name] = (tr, te, st)
    return out


def all_images():
    df = pd.read_csv(WORK / "members.csv", keep_default_na=False, dtype=str)
    df = df[df.bad == ""]
    return df.sort_values(["zip", "member"]).drop_duplicates(["md5"]).reset_index(drop=True)[["zip", "member", "md5"]]


def stage_smoke():
    log("=== run 112 smoke (training crops only) ===")
    ev, Image, ImageFilter, Swin = R.setup()
    cfg = jread(ev.LEAD / "config.json")
    tr = rows_clean()["A_s3train_s2test"][0]
    s = tr.sample(50, random_state=0).sort_values("member").reset_index(drop=True)
    fe = R.features(s, WORK / "smoke_features", ev, Image, ImageFilter, Swin, cfg["noise_threshold"], R.lib_columns(ev), workers=2)
    rep = {"n": len(s), "failed": int(fe["failed"].sum()), "x_shape": list(fe["x"].shape), "L_shape": list(fe["L"].shape),
           "library_nan_rate": float(np.isnan(fe["L"]).mean()), "finite_x": bool(np.isfinite(fe["x"]).all())}
    jwrite(WORK / "smoke_report.json", rep)
    log("SMOKE OK", json.dumps(rep))


def fit_direction(name, tr, te, F, ev, models, schema, cols):
    import joblib
    pf = WORK / f"preds_{name}.npz"
    if pf.exists():
        return
    r5 = R.r105()
    ref = models["bundle"]["LIB_R4"]
    (WORK / "models").mkdir(exist_ok=True)
    ix = lambda df: np.array([F["idx"][m] for m in df.md5])  # noqa: E731
    itr, ite = ix(tr), ix(te)
    ok = ~F["failed"]
    log(name, "failed dropped from training", int((~ok[itr]).sum()), "test", int((~ok[ite]).sum()))
    tr, itr = tr[ok[itr]].reset_index(drop=True), itr[ok[itr]]
    te, ite = te[ok[ite]].reset_index(drop=True), ite[ok[ite]]
    y = tr.cls.to_numpy()
    classes = sorted(set(y))
    probas, extra = {}, {}
    for tag, kind, restrict, k in SPECS:
        t0 = time.time()
        if kind is None:
            lr = Z.fit_img(F["x"][itr], y, 1)
            assert list(lr.classes_) == classes
            joblib.dump(lr, WORK / "models" / f"{name}_{tag}.joblib", compress=3)
            probas[tag] = lr.predict_proba(F["x"][ite])
        else:
            Xtr, Xte, names, g, aux = R.build_inputs(kind, F["est"][itr], F["L"][itr], F["x"][itr], F["est"][ite], F["L"][ite], F["x"][ite], schema, cols, r5)
            if k == 0:  # drop the 4 residual columns (fill medians stay as fitted)
                Xtr, Xte, names = Xtr[:, :-R.KD], Xte[:, :-R.KD], names[:-R.KD]
            m = Z.fit_ebm(ref, Xtr, y, names, g, r5, restrict, 1)
            r5.check_binning(m, Xtr)
            assert list(m.classes_) == classes
            joblib.dump({"model": m, "names": names, "aux": aux}, WORK / "models" / f"{name}_{tag}.joblib", compress=3)
            probas[tag] = m.predict_proba(Xte)
            extra[f"terms_{tag}"] = np.array([len(m.term_features_)])
            log(name, tag, "terms", len(m.term_features_), "columns", len(names))
            if tag == "V2":
                m2, applied = R.monotonize_whoi(m, names)
                probas["V2_G1"] = m2.predict_proba(Xte)
                extra["g1_applied"] = np.array(json.dumps(applied))
                log(name, "G1 variant applied", applied)
        log(f"{name} fit {tag} done in {time.time() - t0:.0f}s")
    np.savez(WORK / f"preds_{name}.partial.npz", classes=np.array(classes), **{f"proba_{k}": v.astype(np.float32) for k, v in probas.items()}, **extra)
    os.replace(WORK / f"preds_{name}.partial.npz", pf)
    te.to_csv(WORK / f"{name}_test_rows.csv", index=False)
    tr[["member", "cls", "md5"]].to_csv(WORK / f"{name}_train_rows_used.csv", index=False)


def score_direction(name, ev):
    log(f"=== scoring {name} ===")
    P = np.load(WORK / f"preds_{name}.npz", allow_pickle=False)
    classes = P["classes"].tolist()
    C = len(classes)
    cidx = {c: i for i, c in enumerate(classes)}
    te = pd.read_csv(WORK / f"{name}_test_rows.csv", keep_default_na=False, dtype=str)
    names = [k[6:] for k in P.files if k.startswith("proba_")]
    y_i = np.array([cidx[c] for c in te.cls])
    pr = {m: P[f"proba_{m}"].astype(np.float64) for m in names}
    pi = {m: pr[m].argmax(1) for m in names}
    res = {"n_test": int(len(te)), "classes": classes, "models": {}, "test_counts": te.cls.value_counts().sort_index().to_dict()}
    for m in names:
        K = Z.confusion(y_i, pi[m], C)
        s, f1, rec = Z.cm_stats(K)
        s.update(ev.calibration(te.cls.to_numpy(), pr[m], classes))
        s["per_class_f1"] = {c: round(float(f1[i]), 4) for i, c in enumerate(classes)}
        s["per_class_recall"] = {c: round(float(rec[i]), 4) for i, c in enumerate(classes)}
        s["confusion"] = K.astype(int).tolist()
        if f"terms_{m}" in P.files:
            s["terms"] = int(P[f"terms_{m}"][0])
        res["models"][m] = s
        log(name, m, {k: round(s[k], 4) for k in ("macro_f1", "accuracy", "balanced_accuracy", "ece_15")})
    boot = Z.boot_id(y_i, pi, C)
    one, diff = Z.summarise(boot, names, [p for p in PAIRS if p[0] in names and p[1] in names])
    for m in names:
        res["models"][m]["image_bootstrap_ci"] = one[m]
    res["paired"] = {k: {"point": {s: res["models"][k.split("_minus_")[0]][s] - res["models"][k.split("_minus_")[1]][s] for s in Z.METRICS},
                         "image_bootstrap_ci": v, "same_sign_macro_f1_accuracy": bool(
                             np.sign(res["models"][k.split("_minus_")[0]]["macro_f1"] - res["models"][k.split("_minus_")[1]]["macro_f1"])
                             == np.sign(res["models"][k.split("_minus_")[0]]["accuracy"] - res["models"][k.split("_minus_")[1]]["accuracy"]))}
                     for k, v in diff.items()}
    out = te[["member", "cls"]].copy()
    for m in names:
        out[f"pred_{m}"] = np.asarray(classes)[pi[m]]
    out.to_csv(OUT / f"predictions_{name}.csv", index=False)
    res["g1_pairs_applied"] = json.loads(str(P["g1_applied"]))
    return res


def main():
    t0 = time.time()
    WORK.mkdir(exist_ok=True)
    if not (OUT / "AMENDMENT.md").exists():
        raise SystemExit("AMENDMENT.md missing")
    log("=== run 112 chain ===")
    cfgp = OUT / "config.json"
    if not cfgp.exists():
        jwrite(cfgp, {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": 42, "run112_py_sha256": sha(OUT / "run112.py"),
                      "amendment_sha256": sha(OUT / "AMENDMENT.md"), "protocol_sha256": sha(PROTOCOL),
                      "zip_sha256": {k: sha(v) for k, v in ZIPS.items()}, "manifest": jread(WORK / "manifest_stats.json")})
    ev, Image, ImageFilter, Swin = R.setup()
    R.check_frozen(ev)
    cfg = jread(ev.LEAD / "config.json")
    schema, thr = cfg["schema"], cfg["noise_threshold"]
    cols = R.lib_columns(ev)
    cl = rows_clean()
    jwrite(WORK / "clean_stats.json", {k: v[2] for k, v in cl.items()})
    imgs = all_images()
    f = Z.feats(imgs, "features_all", ev, Image, ImageFilter, Swin, thr, cols)
    log("features done", len(imgs), f"{time.time() - t0:.0f}s")
    models = ev.load_models()
    F = dict(f)
    F["idx"] = {m: i for i, m in enumerate(imgs.md5)}
    F["est"] = ev.prior.forecast(models["ensemble"], F["x"], F["direct"])
    for name, (tr, te, _) in cl.items():
        fit_direction(name, tr, te, F, ev, models, schema, cols)
    metrics = {"cleaning": {k: v[2] for k, v in cl.items()}, "directions": {}, "library_nan_rate": float(np.isnan(F["L"]).mean()),
               "noise_gated_share": float(F["gated"].mean()),
               "published_context": {"sosik_olson_accuracy": 0.88, "zheng_2017_F": 0.900, "vit_ensemble_f1": 0.966, "edeit_f1": 0.995}}
    for name in DIRECTIONS:
        metrics["directions"][name] = score_direction(name, ev)
    jwrite(OUT / "metrics.json", metrics)
    a = metrics["directions"]["A_s3train_s2test"]["models"]
    log("DONE primary direction macro-F1", {m: round(a[m]["macro_f1"], 4) for m in a})
    log("chain finished", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    mp.freeze_support()
    {"smoke": stage_smoke, "all": main}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
