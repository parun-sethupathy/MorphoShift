"""Run 121 (metrics sprint), stage 1. Protocol: AMENDMENT.md.

  run.py folds     55 days: seed 42 StratifiedGroupKFold(5); seed 44 random day split (Addendum A) -> folds.json
  run.py gate      reproduce run 106 (baseline 91.44, drop 1.62; combo_ns 91.52) on run 105's folds, 42 training days
  run.py measure   16 recorded-type inputs from pixels for the 36,983 train+development crops, agreement check

Run with: prelock/.venv/Scripts/python.exe -I -B run.py <stage>. Earlier runs are imported read-only.
Only train and development crops are loaded; the reserved ROI set is asserted disjoint.
"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from morphoshift import arms, data, folds, io, measure, metrics, models  # noqa: E402

WORK = HERE / "work"
LOGFILE = HERE / "run_log.txt"
BASE_F1, BASE_DROP, COMBO_F1, TOL = 91.44, 1.62, 91.52, 0.05
SEEDS = (42, 44)
CHECKS = WORK / "checks.json"


def log(*a):
    io.log(*a, file=LOGFILE)


def update_checks(**kw):
    c = io.read_json(CHECKS) if CHECKS.exists() else {}
    c.update(kw)
    io.write_json(CHECKS, c)


def stage_folds():
    pool, reserved = data.load_pool()
    out = {"split_sha256": data.SPLIT_SHA, "n_rois": len(pool), "n_days": int(pool.day_group.nunique()),
           "roles": list(data.POOL_ROLES), "seeds": {}}
    assert not set(pool.ROI) & reserved
    for seed in SEEDS:
        if seed == 42:  # primary: StratifiedGroupKFold, unchanged
            f, method, draw = folds.make_folds(pool["class"], pool.day_group, seed), "StratifiedGroupKFold(5, shuffle)", None
        else:  # Addendum A: run 094 random day split, 5 folds, 12-28% of crops each
            f, draw = folds.random_day_folds(pool["class"], pool.day_group, seed)
            method = "random_day_split (Addendum A)"
        out["seeds"][str(seed)] = {"method": method, "draw": draw, "fold_of": dict(zip(pool.ROI, map(int, f))),
                                   "folds": folds.summarise(pool["class"], pool.day_group, f)}
    assert all(len(v["fold_of"]) == 36983 for v in out["seeds"].values())
    a, b = (out["seeds"][str(s)]["fold_of"] for s in SEEDS)
    out["seed_assignments_identical"] = bool(a == b)  # sklearn only shuffles ties between days, so seeds can coincide
    io.write_json(HERE / "folds.json", out)
    h = io.sha256(HERE / "folds.json")
    update_checks(seed_assignments_identical=out["seed_assignments_identical"], folds_json_sha256=h, folds_seeds=list(SEEDS), reserved_in_folds=False)
    log("folds written", h, {s: [v["n"] for v in out["seeds"][str(s)]["folds"].values()] for s in SEEDS})


def stage_gate():
    r105 = models.load_run105(HERE, WORK)
    copied = models.copy_g8_inputs(WORK)
    D = r105.Data()
    assert len(D.y) == 27385 and len(set(D.days)) == 42
    base = r105.run_config(D, "base", models.baseline_spec(r105))
    combo = r105.run_config(D, "combo_ns", models.lib_r4_spec(r105), D.candidates())
    ok = {"baseline_f1": abs(base["cv_macro_f1"] - BASE_F1) <= TOL,
          "baseline_drop": abs(base["noise03_drop"] - BASE_DROP) <= TOL,
          "combo_ns_f1": abs(combo["cv_macro_f1"] - COMBO_F1) <= TOL}
    g = {"baseline": {"cv_macro_f1": base["cv_macro_f1"], "expected": BASE_F1, "noise03_drop": base["noise03_drop"],
                      "expected_drop": BASE_DROP},
         "combo_ns": {"cv_macro_f1": combo["cv_macro_f1"], "expected": COMBO_F1, "noise03_drop": combo["noise03_drop"]},
         "tolerance": TOL, "checks": ok, "passed": bool(all(ok.values())), "copied_from_run105": copied,
         "folds": "run 105 GroupKFold(5), 42 training days"}
    io.write_json(WORK / "gate.json", g)
    log("gate", g)
    if not g["passed"]:
        raise SystemExit("GATE FAILED")


def stage_measure(limit=None):
    pool, reserved = data.load_pool()
    rois = pool.ROI.tolist()[:limit]
    path = WORK / "measured_inputs.npz"
    part = WORK / "measure_parts"
    part.mkdir(exist_ok=True)
    chunk = 400
    jobs = [(i, rois[i:i + chunk]) for i in range(0, len(rois), chunk)]
    todo = [j for j in jobs if not (part / f"{j[0]:06d}.npz").exists()]
    t0, done = time.time(), 0
    log("measure", len(rois), "crops,", len(todo), "of", len(jobs), "chunks to do")
    workers = 8
    with Pool(workers, initializer=measure.init_worker, initargs=(pool, reserved)) as p:
        for (i, chunk_rois), res in zip(todo, p.imap(measure.measure_batch, [j[1] for j in todo])):
            assert [r[0] for r in res] == chunk_rois
            tmp = part / f"{i:06d}.partial.npz"
            np.savez(tmp, roi=np.array(chunk_rois), x=np.array([r[1] for r in res]), raw=np.array([r[2] for r in res]),
                     extra=np.array([r[3] for r in res]), err=np.array([r[4] for r in res]))
            tmp.replace(part / f"{i:06d}.npz")
            done += len(res)
            rate = done / (time.time() - t0)
            if (i // chunk) % 10 == 0:
                log(f"measured {done}/{sum(len(j[1]) for j in todo)}  {rate:.1f} crops/s, "
                    f"projected {(len(rois) - done) / rate / 60:.0f} min left")
    R, X, RAW, E, EX = [], [], [], [], []
    for i, _ in jobs:
        with np.load(part / f"{i:06d}.npz", allow_pickle=False) as z:
            R.append(z["roi"]); X.append(z["x"]); RAW.append(z["raw"]); E.append(z["err"]); EX.append(z["extra"])
    R, X, RAW, E, EX = (np.concatenate(v) for v in (R, X, RAW, E, EX))
    assert R.tolist() == rois
    data.assert_no_reserved(R, reserved)
    if limit is None:
        np.savez(path, roi=R, x=X, raw=RAW, extra=EX, extra_names=np.array(measure.EXTRA), err=E, names=np.array(measure.NAMES16), day_group=pool.day_group.to_numpy(str),
                 role=pool.role.to_numpy(str))
    log("measure done", X.shape, "failures", int((E != "").sum()), f"{time.time() - t0:.0f}s")
    return R, X, E


def stage_noise():
    """The 16 inputs measured on the noise03 version of every training crop (needed by A1a and A1b under noise03)."""
    pool, reserved = data.load_pool()
    rois = pool.ROI[pool.role.eq("train")].tolist()
    assert len(rois) == 27385
    part = WORK / "noise_parts"
    part.mkdir(exist_ok=True)
    chunk = 400
    jobs = [(i, rois[i:i + chunk]) for i in range(0, len(rois), chunk)]
    todo = [j for j in jobs if not (part / f"{j[0]:06d}.npz").exists()]
    t0, done = time.time(), 0
    log("noise measure", len(rois), "crops,", len(todo), "of", len(jobs), "chunks to do")
    with Pool(8, initializer=measure.init_worker, initargs=(pool, reserved)) as p:
        for (i, chunk_rois), res in zip(todo, p.imap(measure.measure_batch_noise03, [j[1] for j in todo])):
            assert [r[0] for r in res] == chunk_rois
            tmp = part / f"{i:06d}.partial.npz"
            np.savez(tmp, roi=np.array(chunk_rois), x=np.array([r[1] for r in res]), err=np.array([r[4] for r in res]))
            tmp.replace(part / f"{i:06d}.npz")
            done += len(res)
            if (i // chunk) % 10 == 0:
                rate = done / (time.time() - t0)
                log(f"noise measured {done}/{sum(len(j[1]) for j in todo)} {rate:.1f}/s, {(len(rois) - done) / rate / 60:.0f} min left")
    R, X, E = [], [], []
    for i, _ in jobs:
        with np.load(part / f"{i:06d}.npz", allow_pickle=False) as z:
            R.append(z["roi"]); X.append(z["x"]); E.append(z["err"])
    R, X, E = (np.concatenate(v) for v in (R, X, E))
    assert R.tolist() == rois
    data.assert_no_reserved(R, reserved)
    np.savez(WORK / "measured_noise03.npz", roi=R, x=X, err=E, names=np.array(measure.NAMES16))
    log("noise measure done", X.shape, "failures", int((E != "").sum()), "nan rows", int((~np.isfinite(X).all(1)).sum()),
        f"{time.time() - t0:.0f}s")


def noise_check(n=200):
    """200 development-panel crops: regenerate noise03 with the measure.noise03 recipe, encode with the project's Swin
    path (run 044 `encode`) and compare with the archived run 092 noise03 features. Needs max |diff| <= 1e-4 or cosine >= 0.9999."""
    import torch
    from PIL import Image
    from torchvision.models import Swin_T_Weights
    pool, reserved = data.load_pool()
    store = data.ImageStore(pool, reserved)
    blur = models.load_module("blur_121", data.RUNS / "049_spatial_adapter" / "run.py")
    prior = blur.pilot
    with np.load(data.RUNS / "092_full_training" / "noise03_inputs.npz", allow_pickle=False) as z:
        roi, ref = z["ROI"].astype(str), z["x"]
    pick = np.arange(0, len(roi), len(roi) // n)[:n]
    assert len(pick) == n
    data.assert_no_reserved(roi[pick], reserved)
    net = prior.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    new, same_pixels = [], 0
    for s in range(0, n, 8):
        imgs = []
        for i in pick[s:s + 8]:
            g = store.read_gray(roi[i])
            noisy = measure.noise03(g, roi[i])
            same_pixels += int(np.array_equal(noisy, np.asarray(prior.corrupted(Image.fromarray(g), roi[i], "noise03"))))
            imgs.append(Image.fromarray(noisy))
        new.append(prior.encode(imgs, net, transform))
    new = np.concatenate(new)
    r = ref[pick].astype(np.float64)
    maxabs = float(np.abs(new - r).max())
    cos = (new * r).sum(1) / (np.linalg.norm(new, axis=1) * np.linalg.norm(r, axis=1))
    res = {"n": n, "max_abs_diff": maxabs, "min_cosine": float(cos.min()), "pixels_equal_to_run044_corrupted": same_pixels,
           "passed": bool(maxabs <= 1e-4 or cos.min() >= 0.9999)}
    update_checks(noise_regeneration_check=res)
    log("noise check", res)
    if not res["passed"]:
        raise SystemExit("BLOCKED: noise regeneration check failed " + str(res))


CACHE = WORK / "cache"
ARM_LIST = ("A0", "A1a", "A1b", "IMG090", "IMG092")
_D = None


def inputs():
    global _D
    if _D is None:
        pool, reserved = data.load_pool()
        _D = arms.Inputs(pool, reserved, WORK)
        assert not set(_D.roi) & reserved
    return _D


def fold_sets(seed):
    fj = io.read_json(HERE / "folds.json")
    assert io.sha256(HERE / "folds.json") == io.read_json(CHECKS)["folds_json_sha256"]
    D = inputs()
    f = np.array([fj["seeds"][str(seed)]["fold_of"][r] for r in D.roi])
    folds.check_day_integrity(D.days, f)
    return f


def get_estimates(D, seed, k, a, b):
    path = CACHE / f"est_{seed}_{k}.npz"
    if not path.exists():
        t0 = time.time()
        fp = arms.torch_fit_predict(D.x, D.rec[:, :16])
        assess, fit = arms.estimate_fold(D.x, D.rec[:, :16], D.days, D.y, a, b, fp)
        tmp = path.with_name(path.stem + ".partial.npz")
        np.savez_compressed(tmp, a=a, b=b, assess=assess, fit=fit)
        tmp.replace(path)
        log(f"estimates seed {seed} fold {k}: {time.time() - t0:.0f}s")
    with np.load(path, allow_pickle=False) as z:
        assert np.array_equal(z["a"], a) and np.array_equal(z["b"], b)
        return {"assess": z["assess"], "fit": z["fit"]}


def stage_score(which=ARM_LIST, seeds=SEEDS):
    CACHE.mkdir(exist_ok=True)
    r105 = models.load_run105(HERE, WORK)
    D = inputs()
    if any(a in which for a in ("A1a", "A1b")) and not D.have_meas_n:
        raise SystemExit("measured_noise03.npz missing: run `run.py noise` first")
    t_first = None
    for seed in seeds:
        fold = fold_sets(seed)
        for k in range(5):
            a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            arms.assert_fold_isolation(a, b, D.days, D.roi)
            E = None
            for arm in which:
                path = CACHE / f"{arm}_{seed}_{k}.npz"
                if path.exists():
                    continue
                t0 = time.time()
                if arm in arms.IMAGE_HEADS:
                    res = arms.run_image_fold(arm, D, a, b)
                    meta = {"aug_views": res["aug_views"]}
                else:
                    if arm != "A1b" and E is None:
                        E = get_estimates(D, seed, k, a, b)
                    res = arms.run_arm_fold(arm, D, a, b, E if arm != "A1b" else {"fit": None, "assess": None}, r105, log)
                    meta = {"n_terms": res["n_terms"], "violations": res["violations"], "seconds": res["seconds"]}
                arms.save_fold(path, res, meta)
                f1c = metrics.macro_f1(D.y[b], res["clean"]["pred"], D.classes)
                log(f"{arm} seed {seed} fold {k}: macro-F1 {f1c:.2f} ({time.time() - t0:.0f}s)")
                if arm == "A0" and seed == seeds[0] and k == 0 and t_first is None:
                    t_first = time.time() - t0


def stage_estimates(seeds):
    D = inputs()
    for seed in seeds:
        fold = fold_sets(seed)
        for k in range(5):
            a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            get_estimates(D, seed, k, a, b)


def stage_assemble(seed):
    """Pool fold files for every arm: oof_<seed>.csv and the per-fold macro-F1 table."""
    D = inputs()
    out = {"ROI": D.roi, "day_group": D.days, "class": D.y}
    per_fold, extra = {}, {}
    for arm in ARM_LIST:
        files = [arms.load_fold(CACHE / f"{arm}_{seed}_{k}.npz") for k in range(5)]
        c = arms.collect(files, len(D.y))
        out["fold"] = c["fold"]
        out[arm] = c["pred"]
        out[arm + "_noise03"] = np.where(c["pred_n"] == "", "", c["pred_n"])
        per_fold[arm] = [round(metrics.macro_f1(D.y[c["fold"] == k], c["pred"][c["fold"] == k], D.classes), 2) for k in range(5)]
        extra[arm] = c
    df = pd.DataFrame(out)
    cols = ["ROI", "day_group", "fold", "class"] + [c for a in ARM_LIST for c in (a, a + "_noise03")]
    df[cols].to_csv(WORK / f"oof_{seed}.csv", index=False)
    return per_fold, extra


def arm_scores(D, c, arm):
    """Scores of one arm on one seed's pooled predictions."""
    y, classes = D.y, D.classes
    p = c["pred"].astype(str)
    yi = pd.Series(np.arange(len(classes)), index=classes).loc[y].to_numpy()
    f1 = metrics.macro_f1(y, p, classes)
    out = {"macro_f1": f1, "accuracy": metrics.accuracy(y, p), "ece": metrics.ece(c["proba"], yi),
           "per_class_f1": dict(zip(classes, map(float, metrics.per_class_f1(y, p, classes))))}
    nz = c["pred_n"] != ""
    pn = c["pred_n"][nz].astype(str)
    clean_cov = metrics.macro_f1(y[nz], p[nz], classes)
    noise = metrics.macro_f1(y[nz], pn, classes)
    out["noise03"] = {"n_covered": int(nz.sum()), "coverage": float(nz.mean()), "clean_macro_f1_covered": clean_cov,
                      "noise03_macro_f1": noise, "drop": clean_cov - noise}
    if np.isfinite(c["share"]).any():
        sh = c["share"]
        out["residual_share"] = {"mean": float(sh.mean()),
                                 "by_predicted_class": {k: float(sh[p == k].mean()) for k in classes if (p == k).any()}}
    out["per_fold_macro_f1"] = [metrics.macro_f1(y[c["fold"] == k], p[c["fold"] == k], classes) for k in range(5)]
    return out


def stage_report():
    D = inputs()
    out = {"seeds": {}, "comparisons": {}, "image_gap": {}, "rules": {}, "bootstrap": {"n_boot": 2000, "seed": 42}}
    pooled = {}
    per_fold_all = {}
    for seed in SEEDS:
        per_fold, extra = stage_assemble(seed)
        per_fold_all[str(seed)] = per_fold
        pooled[seed] = extra
        out["seeds"][str(seed)] = {arm: arm_scores(D, extra[arm], arm) for arm in ARM_LIST}
        out["seeds"][str(seed)]["image_aug_views_used"] = {
            str(k): arms.load_fold(CACHE / f"IMG092_{seed}_{k}.npz")["meta"]["aug_views"] for k in range(5)}
        out["seeds"][str(seed)]["head_info"] = {arm: [arms.load_fold(CACHE / f"{arm}_{seed}_{k}.npz")["meta"] for k in range(5)]
                                                for arm in ARMS_EBM}
        cmp_ = {}
        for new in ("A1a", "A1b"):
            cmp_[new + "_vs_A0"] = paired(D, pooled[seed]["A0"], pooled[seed][new])
        for arm in ARMS_EBM:
            g = paired(D, pooled[seed][arm], pooled[seed]["IMG090"])
            g["note"] = "IMG090 minus arm"
            out["image_gap"].setdefault(str(seed), {})[arm] = g
        out["comparisons"][str(seed)] = cmp_
    out["rules"] = adoption(out)
    io.write_json(HERE / "metrics.json", out)
    io.write_json(WORK / "per_fold.json", per_fold_all)
    write_report(out)
    log("report written; decision", out["rules"]["decision"])


ARMS_EBM = ("A0", "A1a", "A1b")


def paired(D, ref, new):
    r = metrics.paired_bootstrap(D.y, ref["pred"].astype(str), new["pred"].astype(str), D.days, D.classes, 2000, 42)
    return r


def adoption(out):
    s42, s44 = out["seeds"]["42"], out["seeds"]["44"]
    res = {"candidates": {}}
    for new in ("A1a", "A1b"):
        c42, c44 = out["comparisons"]["42"][new + "_vs_A0"], out["comparisons"]["44"][new + "_vs_A0"]
        drop_rise = s42[new]["noise03"]["drop"] - s42["A0"]["noise03"]["drop"]
        share = s42[new]["residual_share"]["mean"]
        rules = {"1_seed42_gain_ge_0.30": bool(c42["diff_pp"] >= 0.30),
                 "2_seed44_gain_gt_0": bool(c44["diff_pp"] > 0),
                 "3_seed42_lower_bound_gt_-0.25": bool(c42["lo"] > -0.25),
                 "4_fixes_gt_breaks_seed42": bool(c42["fixes"] > c42["breaks"]),
                 "5_noise03_drop_rise_le_0.50": bool(drop_rise <= 0.50),
                 "6_residual_share_le_10pct": bool(share <= 0.10)}
        res["candidates"][new] = {"rules": rules, "passes": all(rules.values()), "seed42_gain_pp": c42["diff_pp"],
                                  "seed42_ci": [c42["lo"], c42["hi"]], "seed44_gain_pp": c44["diff_pp"],
                                  "fixes": c42["fixes"], "breaks": c42["breaks"], "noise03_drop_rise_pp": drop_rise,
                                  "residual_share_seed42": share, "seed44_noise03_drop_rise_pp":
                                  s44[new]["noise03"]["drop"] - s44["A0"]["noise03"]["drop"],
                                  "seed44_residual_share": s44[new]["residual_share"]["mean"]}
    a, b = res["candidates"]["A1a"], res["candidates"]["A1b"]
    margin = s42["A1a"]["macro_f1"] - s42["A1b"]["macro_f1"]
    res["a1a_minus_a1b_seed42_pp"] = margin
    if a["passes"] and b["passes"]:
        res["decision"] = "A1a" if margin > 0.30 else "A1b"
        res["decision_reason"] = ("both pass; A1b preferred unless its seed-42 macro-F1 is more than 0.30 below A1a "
                                  f"(A1a minus A1b = {margin:+.2f})")
    elif a["passes"] or b["passes"]:
        res["decision"] = "A1a" if a["passes"] else "A1b"
        res["decision_reason"] = "only this sub-arm passes the section 5 rule"
    else:
        res["decision"] = "none"
        res["decision_reason"] = "neither sub-arm passes the section 5 rule; A1 is not adopted"
    return res


def write_report(m):
    f = lambda v, d=2: f"{v:.{d}f}"  # noqa: E731
    s42, s44, r = m["seeds"]["42"], m["seeds"]["44"], m["rules"]
    dec = r["decision"]
    lines = ["# Run 121 stage 2: A0, A1a and A1b in 55-day cross-validation", ""]
    head = {"A1a": "**A1a is adopted.**", "A1b": "**A1b is adopted.**", "none": "**A1 is not adopted.**"}[dec]
    lines += [f"{head} {r['decision_reason'][0].upper() + r['decision_reason'][1:]}.", ""]
    for new in ("A1a", "A1b"):
        c = r["candidates"][new]
        failed = [k for k, v in c["rules"].items() if not v]
        lines.append(f"- {new} against A0: seed-42 gain {c['seed42_gain_pp']:+.2f} points (95% interval {f(c['seed42_ci'][0])} to "
                     f"{f(c['seed42_ci'][1])}), seed-44 gain {c['seed44_gain_pp']:+.2f}, fixes {c['fixes']} against breaks "
                     f"{c['breaks']}. " + ("It passes all six rules." if not failed else "It fails: " + ", ".join(failed) + "."))
    lines += ["", "Scores are macro-F1 over 15 classes on pooled out-of-fold predictions of the 55 development-pool days "
              "(27,385 training plus 9,598 development crops). Seed 42 is the StratifiedGroupKFold assignment (primary); seed 44 is the "
              "random day split (Addendum A). Folds, rule and bootstrap follow `AMENDMENT.md`.", "",
              "## Arms", "", "| Arm | Seed | Macro-F1 | Accuracy | ECE | noise03 drop | Residual share |", "|---|---|---|---|---|---|---|"]
    for seed, s in (("42", s42), ("44", s44)):
        for arm in ARM_LIST:
            a = s[arm]
            share = f(100 * a["residual_share"]["mean"], 1) + "%" if "residual_share" in a else "n/a"
            drop = f(a["noise03"]["drop"]) + (f" (n={a['noise03']['n_covered']})" if arm.startswith("IMG") else "")
            lines.append(f"| {arm} | {seed} | {f(a['macro_f1'])} | {f(a['accuracy'])} | {f(a['ece'], 3)} | {drop} | {share} |")
    n_cov = s42["A0"]["noise03"]["n_covered"]
    lines += ["", f"The noise03 drop is clean minus noise03 macro-F1 on the crops that have a noise03 view: {n_cov:,} training crops "
              f"for A0, A1a and A1b ({f(100 * s42['A0']['noise03']['coverage'], 1)}% of the pool), and the 1,000-crop development panel of run 092 "
              f"for the image heads. The two are not comparable with each other.", "",
              "## Comparisons with A0", "", "| Comparison | Seed | Gain | 95% interval | Fixes | Breaks |", "|---|---|---|---|---|---|"]
    for seed in ("42", "44"):
        for k, c in m["comparisons"][seed].items():
            lines.append(f"| {k} | {seed} | {c['diff_pp']:+.2f} | {f(c['lo'])} to {f(c['hi'])} | {c['fixes']} | {c['breaks']} |")
    lines += ["", "## Rule outcomes (section 5, seed 42 unless stated)", "", "| Rule | A1a | A1b |", "|---|---|---|"]
    for k in r["candidates"]["A1a"]["rules"]:
        lines.append(f"| {k} | {'pass' if r['candidates']['A1a']['rules'][k] else 'fail'} | "
                     f"{'pass' if r['candidates']['A1b']['rules'][k] else 'fail'} |")
    ca, cb = r["candidates"]["A1a"], r["candidates"]["A1b"]
    lines += ["", f"The noise03 drop rises by {ca['noise03_drop_rise_pp']:+.2f} points for A1a and {cb['noise03_drop_rise_pp']:+.2f} for A1b "
              f"(seed 44: {ca['seed44_noise03_drop_rise_pp']:+.2f} and {cb['seed44_noise03_drop_rise_pp']:+.2f}). "
              f"A1a minus A1b at seed 42 is {r['a1a_minus_a1b_seed42_pp']:+.2f} points.", "",
              "## A0 per-class F1", "", "| Class | Seed 42 | Seed 44 |", "|---|---|---|"]
    for k in s42["A0"]["per_class_f1"]:
        lines.append(f"| {k} | {f(s42['A0']['per_class_f1'][k])} | {f(s44['A0']['per_class_f1'][k])} |")
    chosen = dec if dec != "none" else "A0"
    lines += ["", f"## Image heads and the gap", "",
              f"The A1 choice is {dec}. IMG090 scores {f(s42['IMG090']['macro_f1'])} (seed 42) and {f(s44['IMG090']['macro_f1'])} (seed 44); "
              f"IMG092 scores {f(s42['IMG092']['macro_f1'])} and {f(s44['IMG092']['macro_f1'])}. The image heads do not enter the A1 decision.", "",
              "| Arm | Gap to IMG090, seed 42 (95% interval) | Gap, seed 44 |", "|---|---|---|"]
    for arm in ARMS_EBM:
        g42, g44 = m["image_gap"]["42"][arm], m["image_gap"]["44"][arm]
        lines.append(f"| {arm} | {g42['diff_pp']:+.2f} ({f(g42['lo'])} to {f(g42['hi'])}) | {g44['diff_pp']:+.2f} |")
    lines += ["", f"Reference: the chosen configuration for the later arms is {chosen}.", "", "## Limits", "",
              "- noise03 views exist only for training crops (arms) and for the 1,000-crop development panel (image heads); the "
              "development crops have no noise03 library, so the arms' noise03 numbers cover 74% of the pool.",
              "- As in run 105, the noise03 view perturbs the library columns, the Feret swap column and, for A1a and A1b, the measured inputs; the "
              "concept estimates and the Swin residual input stay clean.",
              "- The noise03 comparison is asymmetric by inheritance from run 105: A0's concept estimates stay clean under noise03, while A1a and A1b "
              "re-measure their inputs on the noisy pixels (255 of 27,385 noisy crops had no blob and take the fitting-row median). Part of A1's larger "
              "drop is therefore that A0 is not exposed to noise on those inputs. The rule is applied as written regardless.",
              "- IMG092 here uses the run 044 noisy training views of the fitting crops that have one (a subset of the 5,000), since development "
              "crops have no such views. It is not the exact run 092 recipe. Views used per fold: "
              + ", ".join(str(v) for v in s42["image_aug_views_used"].values()) + " (seed 42).",
              "- No multiplicity correction; both A1 sub-arms were pre-declared (Addendum B). A1b's measured inputs follow the `ifcb-features` v1.0.0 "
              "definitions in `morphoshift/measure.py`, which match the recorded values for 7 of 16 inputs only.",
              "- Seed 44 is a different fold assignment, not a different fitting seed; all fits use the fixed seeds of the reference recipe.",
              "- No reserved, SYKE 2022, DAPlankton or WHOI crop was read."]
    (HERE / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def stage_agreement():
    """Median |measured - recorded| as % of the training IQR of the recorded value; recorded = run 094's `rec`."""
    r094 = models.load_module("r094_morphoshift", data.RUNS / "094_concept_information" / "run.py")
    d = r094.data()  # train role only
    rec = d["rec"][:, :16]
    assert list(d["schema"][:16]) == measure.NAMES16
    with np.load(WORK / "measured_inputs.npz", allow_pickle=False) as z:
        roi, x = z["roi"].astype(str), z["x"]
    pos = {r: i for i, r in enumerate(roi)}
    rows = np.array([pos[r] for r in d["roi"]])
    xm = x[rows]
    iqr = np.subtract(*np.quantile(rec, [.75, .25], axis=0))
    out = {}
    for j, n in enumerate(measure.NAMES16):
        ok = np.isfinite(xm[:, j])
        diff = np.abs(xm[ok, j] - rec[ok, j])
        pct = 100 * float(np.median(diff)) / float(iqr[j])
        out[n] = {"median_abs_diff_pct_of_iqr": round(pct, 4), "iqr": float(iqr[j]), "n_compared": int(ok.sum()),
                  "n_missing": int((~ok).sum()), "passed": bool(pct <= 2.0)}
    res = {"threshold_pct": 2.0, "n_training_crops": len(rec), "space": "model-input space (log1p where run 020 applies it)",
           "inputs": out, "n_passed": sum(v["passed"] for v in out.values())}
    io.write_json(WORK / "agreement.json", res)
    log("agreement", {n: (v["median_abs_diff_pct_of_iqr"], v["passed"]) for n, v in out.items()})


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    stage = sys.argv[1]
    if stage == "report":
        stage_report()
    elif stage == "estimates":
        stage_estimates(tuple(int(v) for v in sys.argv[2].split(",")))
    elif stage == "score":
        stage_score(tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ARM_LIST,
                    tuple(int(v) for v in sys.argv[3].split(",")) if len(sys.argv) > 3 else SEEDS)
    elif stage == "measure":
        stage_measure(int(sys.argv[2]) if len(sys.argv) > 2 else None)
        if len(sys.argv) == 2:
            stage_agreement()
    else:
        {"folds": stage_folds, "gate": stage_gate, "agreement": stage_agreement, "noise": stage_noise, "noisecheck": noise_check}[stage]()
