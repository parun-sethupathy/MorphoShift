"""Run 121 stage 3: arm A2 (outside training crops). Protocol: AMENDMENT.md section 4 (A2), section 5, Addendum C.

  run_a2.py checks_a2                 cache checks on 50 crops per source, and the IMG090 reproduction (sample-weight form)
  run_a2.py estout <seeds>            run 094 estimators fitted on each fold's Med fitting rows -> estimates of the outside rows
  run_a2.py score_a2 <arms> <seeds>   arms among A2p,A2r,A2pr and IMG090+A2p, ... (comma separated)
  run_a2.py report_a2                 oof_a2_<seed>.csv, metrics_a2.json, REPORT_A2.md

Run with: prelock/.venv/Scripts/python.exe -I -B run_a2.py <stage>. Stage 2 code and caches are reused read-only; outside crops are
training rows only and are never scored.
"""

import importlib.util
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from morphoshift import arms, data, folds, io, metrics, models, outside  # noqa: E402

_spec = importlib.util.spec_from_file_location("run121_stage1", HERE / "run.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

WORK, CACHE = S.WORK, S.CACHE
LOGFILE = HERE / "run_log.txt"
SEEDS = S.SEEDS
CHECKS_A2 = WORK / "checks_a2.json"
EXT = ROOT.parent / "external_data"
ZIP_WHOI = EXT / "WHOI_Kaggle_all" / "whoi_plankton_kaggle_v2.zip"
ZIP_SYKE = EXT / "SYKE_2022" / "phytoplankton_labeled.zip"
TARGETS = ("Pyramimonas_spp", "Proboscia_spp._Rhizosolenia_spp")
SUBS = ("A2p", "A2r", "A2pr")
HEADS = ("IMG090", "IMG092")
_O = None


def log(*a):
    io.log(*a, file=LOGFILE)


def outside_rows():
    global _O
    if _O is None:
        D = S.inputs()
        _O = outside.load_outside(D.lnames)
    return _O


def sub_of(arm):
    return arm.split("+")[-1]


def sub_rows(O, sub):
    """Outside rows of a sub-arm (A2p, A2r or A2pr) as a dict of arrays."""
    mask = outside.subset(O, sub[2:])
    return {k: (v[mask] if isinstance(v, np.ndarray) and len(v) == len(mask) else v) for k, v in O.items()}


# ------------------------------------------------------------------ cache checks

def _cos(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else 1.0


def _agree(new, old):
    """Per-crop agreement: max |difference| (NaN matches NaN) and cosine over finite entries."""
    new, old = np.asarray(new, float), np.asarray(old, float)
    nn_, no = ~np.isfinite(new), ~np.isfinite(old)
    if (nn_ != no).any():
        return np.inf, 0.0
    ok = ~nn_
    if not ok.any():
        return 0.0, 1.0
    return float(np.abs(new[ok] - old[ok]).max()), _cos(new[ok], old[ok])


def stage_checks_a2():
    import torch  # noqa: F401
    from PIL import Image, ImageFilter
    from torchvision.models import Swin_T_Weights
    D = S.inputs()
    O = outside_rows()
    blur = models.load_module("blur_121_a2", data.RUNS / "049_spatial_adapter" / "run.py")
    prior = blur.pilot
    thr = io.read_json(data.RUNS / "044_noise_robustness" / "config.json")["noise_threshold"]
    net = prior.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    smoother = ImageFilter.GaussianBlur(.6)
    lib_path = data.ROOT.parent / "research" / "novelty_search" / "step3" / "library.py"
    sys.path.insert(0, str(lib_path.parent))
    spec = importlib.util.spec_from_file_location("lib121_a2", lib_path)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    zips = {"whoi": zipfile.ZipFile(ZIP_WHOI), "syke": zipfile.ZipFile(ZIP_SYKE)}
    rng = np.random.default_rng(42)
    res = {"n_per_source": 50, "sample_seed": 42, "tolerance": {"max_abs_diff": 1e-4, "min_cosine": 0.9999}, "sources": {}}
    names = O["lib_names"]
    for key, *_ in outside.SOURCES:
        idx = np.flatnonzero(O["source"] == key)
        pick = np.sort(rng.choice(idx, 50, replace=False))
        zf = zips["syke" if key == "syke2022" else "whoi"]
        stats = {k: {"max_abs": 0.0, "min_cos": 1.0, "n_fail": 0} for k in ("x", "direct", "L")}
        gate_mismatch = 0
        for s in range(0, 50, 8):
            ids = pick[s:s + 8]
            images = []
            for i in ids:
                with zf.open(str(O["member"][i])) as h, Image.open(h) as im:
                    images.append(im.convert("L"))
            xs = prior.encode(images, net, transform)
            for j, i in enumerate(ids):
                image = images[j]
                use = bool(prior.noise_estimate(image) > thr)
                gate_mismatch += int(use != bool(O["gated"][i]))
                tile = image.filter(smoother) if use else image
                d = np.r_[prior.measure(tile).image_values, prior.symmetry(image)]
                m = lib.measure(np.asarray(image))
                L = np.array([m[c] for c in names], float)
                Lc = np.r_[O["L"][i], O["qc"][i]]
                for k, new, old in (("x", xs[j], O["x"][i]), ("direct", d, O["direct"][i]), ("L", L, Lc)):
                    mx, cs = _agree(new, old)
                    stats[k]["max_abs"] = max(stats[k]["max_abs"], mx)
                    stats[k]["min_cos"] = min(stats[k]["min_cos"], cs)
                    stats[k]["n_fail"] += int(not (mx <= 1e-4 or cs >= 0.9999))
        res["sources"][key] = {**stats, "gate_flag_mismatches": gate_mismatch, "n": 50,
                               "passed": bool(all(v["n_fail"] == 0 for v in stats.values()) and gate_mismatch == 0)}
        log("cache check", key, res["sources"][key])
    res["library_names_equal_A0"] = True  # load_outside asserts it
    res["lib_names"] = names
    res["passed_cache"] = bool(all(v["passed"] for v in res["sources"].values()))
    # IMG090 reproduction: sample-weight form, no outside rows, seed 42 fold 0
    fold = S.fold_sets(42)
    a, b = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
    rep = {}
    for head in HEADS:
        new = arms.run_image_fold(head, D, a, b, O=None, weighted=True)
        old = arms.load_fold(CACHE / f"{head}_42_0.npz")
        same = (np.array_equal(new["clean"]["rows"], old["rows"]) and np.array_equal(new["clean"]["pred"].astype(str), old["pred"])
                and np.array_equal(np.asarray(new["noise03"]["pred"]).astype(str), old["pred_n"]))
        rep[head] = {"predictions_identical": bool(same), "n_clean": int(len(old["rows"])), "n_noise03": int(len(old["pred_n"])),
                     "n_different": int((new["clean"]["pred"].astype(str) != old["pred"]).sum()),
                     "max_abs_proba_diff": float(np.abs(new["clean"]["proba"] - old["proba"]).max()),
                     "required": head == "IMG090"}
        log("reproduction", head, rep[head])
    res["image_head_reproduction_seed42_fold0"] = rep
    res["passed_reproduction"] = rep["IMG090"]["predictions_identical"]
    res["all_passed"] = bool(res["passed_cache"] and res["passed_reproduction"])
    io.write_json(CHECKS_A2, res)
    if not res["all_passed"]:
        raise SystemExit("BLOCKED: A2 checks failed; see work/checks_a2.json")


# ------------------------------------------------------------------ estimates for outside rows

def estout_path(seed, k):
    return CACHE / f"estout_{seed}_{k}.npz"


def stage_estout(seeds):
    D = S.inputs()
    O = outside_rows()
    n, m = len(D.x), len(O["x"])
    x_all = np.concatenate((D.x, O["x"].astype(np.float32)))
    rec_all = np.concatenate((D.rec[:, :16], np.zeros((m, 16))))  # outside `rec` is never used: they are never in rows_fit
    fp = arms.torch_fit_predict(x_all, rec_all)
    for seed in seeds:
        fold = S.fold_sets(seed)
        for k in range(5):
            path = estout_path(seed, k)
            if path.exists():
                continue
            t0 = time.time()
            a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            arms.assert_fold_isolation(a, b, D.days, D.roi)
            pred = fp(a, np.concatenate((b, n + np.arange(m))))
            assert np.isfinite(pred).all()
            cached = S.get_estimates(D, seed, k, a, b)["assess"]
            diff = float(np.abs(pred[:len(b)] - cached).max())
            tmp = path.with_name(path.stem + ".partial.npz")
            np.savez_compressed(tmp, a=a, b=b, out=pred[len(b):], assess_repeat_max_abs_diff=diff, members=O["member"])
            tmp.replace(path)
            log(f"estout seed {seed} fold {k}: {time.time() - t0:.0f}s; max |assessment estimate - cached| = {diff:.3g}")


def get_estout(seed, k, a, b):
    with np.load(estout_path(seed, k), allow_pickle=False) as z:
        assert np.array_equal(z["a"], a) and np.array_equal(z["b"], b)
        assert z["members"].astype(str).tolist() == outside_rows()["member"].tolist()
        return z["out"], float(z["assess_repeat_max_abs_diff"])


# ------------------------------------------------------------------ scoring

def stage_score_a2(which, seeds):
    CACHE.mkdir(exist_ok=True)
    chk = io.read_json(CHECKS_A2)
    if not chk["all_passed"]:
        raise SystemExit("BLOCKED: checks_a2 did not pass")
    r105 = models.load_run105(HERE, WORK)
    D = S.inputs()
    O = outside_rows()
    first = None
    for seed in seeds:
        fold = S.fold_sets(seed)
        for k in range(5):
            a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            arms.assert_fold_isolation(a, b, D.days, D.roi)
            E = None
            for arm in which:
                path = CACHE / f"{arm}_{seed}_{k}.npz"
                if path.exists():
                    continue
                t0 = time.time()
                sub = sub_of(arm)
                mask = outside.subset(O, sub[2:])
                Os = sub_rows(O, sub)
                assert (Os["label"] != "").all() and len(Os["x"]) == int(mask.sum())
                if arm.startswith("IMG"):
                    res = arms.run_image_fold(arm.split("+")[0], D, a, b, O=Os)
                    meta = {"aug_views": res["aug_views"], "n_outside": int(mask.sum())}
                else:
                    E = E or S.get_estimates(D, seed, k, a, b)
                    E_out, _ = get_estout(seed, k, a, b)
                    res = arms.run_arm_fold("A0", D, a, b, E, r105, log, O=Os, E_out=E_out[mask])
                    meta = {"n_terms": res["n_terms"], "violations": res["violations"], "seconds": res["seconds"], "n_outside": int(mask.sum())}
                arms.save_fold(path, res, meta)
                f1c = metrics.macro_f1(D.y[b], res["clean"]["pred"], D.classes)
                log(f"{arm} seed {seed} fold {k}: macro-F1 {f1c:.2f} ({time.time() - t0:.0f}s)")
                if arm == "A2p" and first is None:
                    first = time.time() - t0
                    # 2 seeds x 5 folds x (A2p, A2r) EBM fits, plus A2pr and the image heads
                    proj = first * 10 * 2 / 3600 * 1.3
                    log(f"PROJECTION: first A2p fold {first:.0f}s -> about {proj:.1f} h for A2p and A2r on both seeds (one process)")


# ------------------------------------------------------------------ report

def have(arm, seed):
    return all((CACHE / f"{arm}_{seed}_{k}.npz").exists() for k in range(5))


def rule_outcomes(s42, s44, c42, c44, new, ref, ebm):
    drop_rise = s42[new]["noise03"]["drop"] - s42[ref]["noise03"]["drop"]
    rules = {"1_seed42_gain_ge_0.30": bool(c42["diff_pp"] >= 0.30),
             "2_seed44_gain_gt_0": bool(c44["diff_pp"] > 0),
             "3_seed42_lower_bound_gt_-0.25": bool(c42["lo"] > -0.25),
             "4_fixes_gt_breaks_seed42": bool(c42["fixes"] > c42["breaks"]),
             "5_noise03_drop_rise_le_0.50": bool(drop_rise <= 0.50)}
    share = s42[new]["residual_share"]["mean"] if ebm else None
    if ebm:
        rules["6_residual_share_le_10pct"] = bool(share <= 0.10)
    return {"rules": rules, "passes": all(rules.values()), "seed42_gain_pp": c42["diff_pp"], "seed42_ci": [c42["lo"], c42["hi"]],
            "seed44_gain_pp": c44["diff_pp"], "seed44_ci": [c44["lo"], c44["hi"]], "fixes_seed42": c42["fixes"],
            "breaks_seed42": c42["breaks"], "fixes_seed44": c44["fixes"], "breaks_seed44": c44["breaks"],
            "noise03_drop_rise_pp": drop_rise, "seed44_noise03_drop_rise_pp": s44[new]["noise03"]["drop"] - s44[ref]["noise03"]["drop"],
            "residual_share_seed42": share, "rule_6": "applies" if ebm else "does not apply to image heads (Addendum C)"}


def decide(cand):
    """Addendum C judgement for one head: cand = {'A2p': outcome, 'A2r': outcome, 'A2pr': outcome or None}."""
    p, r = cand["A2p"], cand["A2r"]
    if not p["passes"] and not r["passes"]:
        return "none", "neither A2p nor A2r passes the section 5 rule; A2 is not adopted"
    if p["passes"] != r["passes"]:
        return ("A2p" if p["passes"] else "A2r"), "only this sub-arm passes the section 5 rule"
    pr = cand.get("A2pr")
    if pr is None:
        return "pending", "both sub-arms pass; A2pr must be scored"
    if pr["passes"]:
        return "A2pr", "both sub-arms pass and A2pr passes the rule against the reference"
    pick = "A2p" if p["seed42_gain_pp"] >= r["seed42_gain_pp"] else "A2r"
    return pick, f"both sub-arms pass but A2pr fails the rule; the sub-arm with the larger seed-42 gain ({pick}) is adopted"


def pairs_needed(rep):
    return rep["need_pr"]


def stage_report_a2(final=True):
    D = S.inputs()
    O = outside_rows()
    chk = io.read_json(CHECKS_A2)
    classes = D.classes
    ebm_arms = ["A0"] + [s for s in SUBS if have(s, 42) and have(s, 44)]
    img_arms = list(HEADS) + [f"{h}+{s}" for h in HEADS for s in SUBS if have(f"{h}+{s}", 42) and have(f"{h}+{s}", 44)]
    all_arms = ebm_arms + img_arms
    out = {"seeds": {}, "comparisons": {}, "rules": {}, "gaps": {}, "outside": O["counts"], "arms_scored": all_arms,
           "checks_a2": chk, "bootstrap": {"n_boot": 2000, "seed": 42}}
    pooled = {}
    for seed in SEEDS:
        c = {}
        for arm in all_arms:
            # stage 2 wrote A0, IMG090 and IMG092 under their own names; A2 arms use the same file layout
            files = [arms.load_fold(CACHE / f"{arm}_{seed}_{k}.npz") for k in range(5)]
            c[arm] = arms.collect(files, len(D.y))
        pooled[seed] = c
        out["seeds"][str(seed)] = {arm: S.arm_scores(D, c[arm], arm) for arm in all_arms}
        # oof table
        df = {"ROI": D.roi, "day_group": D.days, "fold": c["A0"]["fold"], "class": D.y}
        for arm in all_arms:
            assert (c[arm]["fold"] == c["A0"]["fold"]).all()
            df[arm] = c[arm]["pred"]
            df[arm + "_noise03"] = c[arm]["pred_n"]
        pd.DataFrame(df).to_csv(WORK / f"oof_a2_{seed}.csv", index=False)
        out["seeds"][str(seed)]["estimate_repeat_max_abs_diff"] = {
            str(k): float(np.load(estout_path(seed, k), allow_pickle=False)["assess_repeat_max_abs_diff"]) for k in range(5)}
    pr_ok = {}
    for head in ("A0",) + HEADS:
        ref = head
        cand = {}
        for sub in SUBS:
            arm = sub if head == "A0" else f"{head}+{sub}"
            if arm not in all_arms:
                continue
            c42 = S.paired(D, pooled[42][ref], pooled[42][arm])
            c44 = S.paired(D, pooled[44][ref], pooled[44][arm])
            out["comparisons"].setdefault(head, {})[arm + "_vs_" + ref] = {"42": c42, "44": c44}
            cand[sub] = rule_outcomes(out["seeds"]["42"], out["seeds"]["44"], c42, c44, arm, ref, head == "A0")
        dec, why = decide(cand)
        out["rules"][head] = {"reference": ref, "candidates": cand, "decision": dec, "decision_reason": why,
                              "adopted_arm": ("A0" if head == "A0" else head) if dec == "none" else
                              (dec if head == "A0" else f"{head}+{dec}")}
    need = [h for h, r in out["rules"].items() if r["decision"] == "pending"]
    out["pending_A2pr"] = need
    if need:
        io.write_json(WORK / "metrics_a2_partial.json", out)
        log("report: A2pr must be scored for", need)
        return out
    # gaps to the image heads (image head minus EBM arm), matched pairs and adopted pair
    def gap(e, i):
        return {"42": S.paired(D, pooled[42][e], pooled[42][i]), "44": S.paired(D, pooled[44][e], pooled[44][i])}
    for h in HEADS:
        for suffix in ("",) + SUBS:
            e = "A0" if not suffix else suffix
            i = h if not suffix else f"{h}+{suffix}"
            if e in all_arms and i in all_arms:
                out["gaps"][f"{e} vs {i}"] = gap(e, i)
        e, i = out["rules"]["A0"]["adopted_arm"], out["rules"][h]["adopted_arm"]
        out["gaps"][f"adopted: {e} vs {i}"] = gap(e, i)
    io.write_json(HERE / "metrics_a2.json", out)
    write_report_a2(out, classes)
    log("report_a2 written; decisions", {h: r["decision"] for h, r in out["rules"].items()})
    verify_oof(D)
    return out


def verify_oof(D):
    fj = io.read_json(HERE / "folds.json")
    reserved = D.reserved
    res = {}
    for seed in SEEDS:
        df = pd.read_csv(WORK / f"oof_a2_{seed}.csv", dtype=str, keep_default_na=False)
        fo = np.array([fj["seeds"][str(seed)]["fold_of"][r] for r in df.ROI])
        res[str(seed)] = {"rows": int(len(df)), "reserved_rois": int(df.ROI.isin(reserved).sum()),
                          "folds_equal_folds_json": bool((df.fold.astype(int).to_numpy() == fo).all())}
    log("oof verification", res)
    return res


def write_report_a2(m, classes):
    f = lambda v, d=2: f"{v:.{d}f}"  # noqa: E731
    s42, s44, R = m["seeds"]["42"], m["seeds"]["44"], m["rules"]
    L = ["# Run 121 stage 3: arm A2 (outside training crops)", ""]
    for head in ("A0", *HEADS):
        r = R[head]
        what = "our model (LIB-R4 v2)" if head == "A0" else head
        adopted = r["decision"]
        L.append(f"- **{what}:** " + ("A2 is not adopted. " if adopted == "none" else f"**{adopted} is adopted.** ") + r["decision_reason"][0].upper() + r["decision_reason"][1:] + ".")
    L += ["", "Outside crops enter every training fold at 0.5 times their class weight and are never scored. Scores are macro-F1 over 15 classes "
          "on pooled out-of-fold predictions of the 55-day pool (36,983 crops). Seed 42 is the StratifiedGroupKFold assignment (primary); seed 44 is the "
          "random day split (Addendum A). The reference for our model is A0 (stage 2); for the image heads it is IMG090 and IMG092. "
          "Rule 6 (residual share) does not apply to the image heads (Addendum C).", "",
          "## Outside rows used", "", "| Source | Mapped to | Sub-arm | In cache | `failed` dropped | Used | `gated` among used |", "|---|---|---|---|---|---|---|"]
    for k, c in m["outside"].items():
        L.append(f"| {k} | {c['label']} | A2{c['arm']} | {c['rows_in_cache']:,} | {c['failed_dropped']} | {c['used']:,} | {c['gated_kept']:,} |")
    L += ["", "Run 110 kept `gated` rows for training (the flag only records that the 0.6-sigma smoothing was applied before the grid measurements) and dropped "
          "`failed` rows; the same is done here. Totals: "
          f"A2p {sum(c['used'] for c in m['outside'].values() if c['arm'] == 'p'):,} rows, A2r {sum(c['used'] for c in m['outside'].values() if c['arm'] == 'r'):,} rows.", ""]
    ck = m["checks_a2"]
    L += ["## Checks before scoring (`work/checks_a2.json`)", "", "| Source | x max abs | direct max abs | L max abs | min cosine (x, direct, L) | gate flags differing | Passed |", "|---|---|---|---|---|---|---|"]
    for k, v in ck["sources"].items():
        L.append(f"| {k} | {v['x']['max_abs']:.2g} | {v['direct']['max_abs']:.2g} | {v['L']['max_abs']:.2g} | "
                 f"{v['x']['min_cos']:.6f}, {v['direct']['min_cos']:.6f}, {v['L']['min_cos']:.6f} | {v['gate_flag_mismatches']} | {'yes' if v['passed'] else 'NO'} |")
    rp = ck["image_head_reproduction_seed42_fold0"]
    L += ["", f"Fifty crops per source (seed 42), recomputed with the project functions. The IMG090 sample-weight form reproduced the stage-2 predictions on "
          f"seed 42 fold 0 for all {rp['IMG090']['n_clean']:,} crops: {'identical' if rp['IMG090']['predictions_identical'] else 'NOT identical'} "
          f"(max probability difference {rp['IMG090']['max_abs_proba_diff']:.2g}). IMG092 in the same form: "
          f"{'identical' if rp['IMG092']['predictions_identical'] else str(rp['IMG092']['n_different']) + ' predictions differ'}.", ""]
    L += ["## Arms", "", "| Arm | Seed | Macro-F1 | Accuracy | ECE | noise03 drop | Residual share |", "|---|---|---|---|---|---|---|"]
    for seed, s in (("42", s42), ("44", s44)):
        for arm in m["arms_scored"]:
            a = s[arm]
            share = f(100 * a["residual_share"]["mean"], 1) + "%" if "residual_share" in a else "n/a"
            L.append(f"| {arm} | {seed} | {f(a['macro_f1'])} | {f(a['accuracy'])} | {f(a['ece'], 3)} | {f(a['noise03']['drop'])} | {share} |")
    L += ["", f"The noise03 drop is clean minus noise03 macro-F1 on the crops that have a noise03 view: {s42['A0']['noise03']['n_covered']:,} training crops for our "
          "model, and the 1,000-crop development panel of run 092 for the image heads. The two are not comparable with each other.", "",
          "## Rule outcomes (section 5)", ""]
    for head in ("A0", *HEADS):
        r = R[head]
        L += [f"### {'Our model' if head == 'A0' else head} against {r['reference']}", ""]
        subs = list(r["candidates"])
        L += ["| Rule | " + " | ".join(subs) + " |", "|---|" + "---|" * len(subs)]
        keys = list(r["candidates"][subs[0]]["rules"])
        for k in keys:
            L.append(f"| {k} | " + " | ".join("pass" if r["candidates"][s]["rules"][k] else "fail" for s in subs) + " |")
        L.append("| all rules | " + " | ".join("**pass**" if r["candidates"][s]["passes"] else "**fail**" for s in subs) + " |")
        L += ["", "| Sub-arm | Seed-42 gain (95% interval) | Seed-44 gain (95% interval) | Fixes / breaks, seed 42 | Fixes / breaks, seed 44 | noise03 drop rise (42 / 44) |",
              "|---|---|---|---|---|---|"]
        for s in subs:
            c = r["candidates"][s]
            L.append(f"| {s} | {c['seed42_gain_pp']:+.2f} ({f(c['seed42_ci'][0])} to {f(c['seed42_ci'][1])}) | {c['seed44_gain_pp']:+.2f} "
                     f"({f(c['seed44_ci'][0])} to {f(c['seed44_ci'][1])}) | {c['fixes_seed42']} / {c['breaks_seed42']} | {c['fixes_seed44']} / {c['breaks_seed44']} | "
                     f"{c['noise03_drop_rise_pp']:+.2f} / {c['seed44_noise03_drop_rise_pp']:+.2f} |")
        L += ["", f"Decision: **{r['decision']}**. {r['decision_reason'][0].upper() + r['decision_reason'][1:]}.", ""]
    L += ["## Per-class F1 of the two target classes (interpretation only)", "",
          "| Arm | Seed | " + " | ".join(TARGETS) + " |", "|---|---|" + "---|" * len(TARGETS)]
    for seed, s in (("42", s42), ("44", s44)):
        for arm in m["arms_scored"]:
            L.append(f"| {arm} | {seed} | " + " | ".join(f(s[arm]["per_class_f1"][c]) for c in TARGETS) + " |")
    L += ["", "## Residual decision share", "", "| Arm | Seed 42 mean share | Seed 44 mean share |", "|---|---|---|"]
    for arm in m["arms_scored"]:
        if "residual_share" in s42[arm]:
            L.append(f"| {arm} | {f(100 * s42[arm]['residual_share']['mean'], 2)}% | {f(100 * s44[arm]['residual_share']['mean'], 2)}% |")
    L += ["", "## Gap to the image heads (image head minus our model; positive favours the image head)", "",
          "| Pair | Gap, seed 42 (95% interval) | Gap, seed 44 (95% interval) |", "|---|---|---|"]
    for k, g in m["gaps"].items():
        g42, g44 = g["42"], g["44"]
        L.append(f"| {k} | {g42['diff_pp']:+.2f} ({f(g42['lo'])} to {f(g42['hi'])}) | {g44['diff_pp']:+.2f} ({f(g44['lo'])} to {f(g44['hi'])}) |")
    L += ["", f"Max absolute difference between the assessment estimates re-predicted for this stage and the stage-2 cached `est_*` values "
          f"(not a gate): seed 42 {max(s42['estimate_repeat_max_abs_diff'].values()):.3g}, seed 44 {max(s44['estimate_repeat_max_abs_diff'].values()):.3g}. "
          "Stage 3 scored with the stage-2 cached assessment estimates, so the reference comparison is unchanged.", "",
          "## Limits", "",
          "- **No rescaling.** No pixels-per-micron value is recorded for the Med, WHOI or SYKE instruments, so outside crops enter at their native pixel scale. "
          "The IFCB instruments differ in optics and the library's pixel-size measures (for example `qc_log_major_px`) are in native pixels, so a shift in scale "
          "between sources is a possible confound for any effect, in either direction.",
          "- Outside rows carry estimated schema inputs (assessment treatment), not measured ones; Med fitting rows keep their recorded values. "
          "The head therefore learns from two input regimes.",
          "- Outside rows come from other sites and years (WHOI 2006 to 2013, SYKE 2022) and, for Pyramimonas, from two label sets mapped to one Med class "
          "(`Pyramimonas_longicauda`, `Pyramimonas_sp` to `Pyramimonas_spp`); Rhizosolenia maps to the Proboscia/Rhizosolenia class.",
          "- The image heads were refitted with per-row sample weights (class_weight=None). The standard scaler of the head is fitted on Med and outside rows together, unweighted; "
          "stage 2 had no outside rows. With no outside rows the form reproduces stage 2 exactly (check above).",
          "- IMG092 uses the same partial set of run 044 noisy views as stage 2, with no noisy views for outside rows.",
          "- The 15-class scope, folds, rule and bootstrap are those of stage 2; no multiplicity correction. Seed 44 is a different fold assignment, not a different fitting seed.",
          "- No reserved crop, WHOI 2014 crop or Utö 2021 crop was read, and no outside crop was scored."]
    (HERE / "REPORT_A2.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    st = sys.argv[1]
    if st == "checks_a2":
        stage_checks_a2()
    elif st == "estout":
        stage_estout(tuple(int(v) for v in sys.argv[2].split(",")))
    elif st == "score_a2":
        stage_score_a2(tuple(sys.argv[2].split(",")), tuple(int(v) for v in sys.argv[3].split(",")))
    elif st == "report_a2":
        stage_report_a2()
    else:
        raise SystemExit("unknown stage " + st)
