"""Run 103: ablation of the candidate measurement families on the 42 training days. See AMENDMENT.md (5 December 2026).

  run.py gate            baseline only; stops unless clean CV macro-F1 is 91.44 +/- 0.02
  run.py ablate          every declared configuration, then the selected set `v2` (resumable per fold)
  run.py report          metrics.json and REPORT.md from work/

The fold loop copies run 101 `stage_budget` (config k4). Development, reserved and external crops are never loaded.
"""

import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
WORK = HERE / "work"
BASE_F1 = 91.44
KD = 4
CACHES = {"clean": "library_v3_train.npz", "noise03": "library_v3_noise03.npz"}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = load("ev103", RUNS / "097_reserved_test" / "evaluate.py")
sys.path.insert(0, str(ev.STEP3))
v3 = load("library_v3", HERE / "library_v3.py")
log = v3.log

CHAETO = ["Chaetoceros_curvisetus_Chaetoceros_pseudocurvisetus", "Chaetoceros_spp"]
CHAINS = ["Asterionellopsis_cf._glacialis", *CHAETO, "Hemiaulus_hauckii_Hemiaulus_sinensis", "Leptocylindrus_spp",
          "Tenuicylindrus_belgicus", "Thalassionema_spp", "Thalassiosira_gravida"]
FAMS = ("F1", "F2", "F3", "F4")
CONFIGS = {"base": ()}
CONFIGS.update({f: (f,) for f in FAMS})
CONFIGS["all"] = FAMS
CONFIGS.update({f"all_minus_{f}": tuple(g for g in FAMS if g != f) for f in FAMS})


def f1(y, p, classes):
    return round(100 * f1_score(y, p, labels=classes, average="macro", zero_division=0), 2)


class Data:
    def __init__(self):
        models = ev.load_models()
        pilots = load("pilots_103", ev.STEP3 / "pilots.py")
        r094 = pilots.r094
        d = r094.data()
        with np.load(r094.CACHE / "estimates.npz", allow_pickle=False) as z:
            E = {k: z[k] for k in z.files}
        n1, L1 = pilots.load_library(d)
        self.lnames = list(models["bundle"]["library_columns"])
        cols = [n1.index(c) for c in self.lnames]
        self.L = L1[:, cols]
        self.est = r094.inputs(d, E, None, "E", np.arange(len(d["roi"])), "assess")
        self.pilots, self.d = pilots, d
        self.y, self.days, self.classes = d["label"], d["day"], d["classes"]
        self.F = list(GroupKFold(5).split(d["x"], d["label"], d["day"]))
        roi = np.asarray(d["roi"], dtype=str)
        assert len(roi) == 27385 and len(set(self.days)) == 42
        self.new, self.nan = {}, {}
        for tag in ("clean", "noise03"):
            path = WORK / CACHES[tag]
            if not path.exists():
                self.new[tag] = None
                continue
            with np.load(path, allow_pickle=False) as z:
                r = pd.Series(np.arange(len(z["roi"])), index=z["roi"].astype(str)).loc[roi].to_numpy()
                names = [str(s) for s in z["names"]]
                X = z["X"][r].astype(np.float64)
                self.new[tag] = {n: X[:, i] for i, n in enumerate(names)}
                self.nan[tag] = {n: round(float(np.mean(~np.isfinite(X[:, i]))), 4) for i, n in enumerate(names)}
                if tag == "noise03":
                    v1n = [str(s) for s in z["v1_names"]]
                    V1 = z["V1"][r].astype(np.float64)
                    Ln = V1[:, [v1n.index(c) for c in self.lnames]]
                    self.Ln = np.where(np.isfinite(Ln), Ln, np.nan)

    def matrix(self, fams, tag):
        """Library block of a configuration: the 23 columns (F4: replaced by their robust versions) + new columns."""
        names = list(self.lnames)
        base = self.L if tag == "clean" else self.Ln
        if "F4" in fams:
            names = ["rob_" + n for n in self.lnames]
            base = np.column_stack([self.new[tag][n] for n in names])
        extra = [n for f in ("F1", "F2", "F3") if f in fams for n in v3.FAMILIES[f]]
        M = np.column_stack([base] + [self.new[tag][n] for n in extra]) if extra else base
        return np.where(np.isfinite(M), M, np.nan), names + extra


def fit_config(D, tag, fams):
    path = WORK / f"cfg_{tag}.npz"
    if path.exists():
        return
    Lc, lnames = D.matrix(fams, "clean")
    Ln, _ = D.matrix(fams, "noise03")
    d, y, est = D.d, D.y, D.est
    t0 = time.time()
    for k, (a, bb) in enumerate(D.F):
        fp = WORK / f"fold_{tag}_{k}.npz"
        if fp.exists():
            continue
        med = np.nanmedian(Lc[a], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Lk, Lnk = np.where(np.isnan(Lc), med, Lc), np.where(np.isnan(Ln), med, Ln)
        Nf = np.column_stack((est[a], Lk[a]))
        reg = Ridge(alpha=1.0).fit(Nf, d["x"][a])
        pca = PCA(KD, random_state=42).fit(d["x"][a] - reg.predict(Nf))
        rf = pca.transform(d["x"][a] - reg.predict(Nf))
        names = list(d["schema"]) + lnames + [f"residual_{i}" for i in range(KD)]
        m = D.pilots.ebm(d, np.column_stack((d["rec"][a], Lk[a], rf)), y[a], names)
        out = {"rows": bb}
        for view, L in (("clean", Lk), ("noise03", Lnk)):
            N = np.column_stack((est[bb], L[bb]))
            X = np.column_stack((N, pca.transform(d["x"][bb] - reg.predict(N))))
            out[view] = np.asarray(m.predict(X), dtype=str)
            c = np.abs(m.eval_terms(X))
            c = c.sum(axis=2) if c.ndim == 3 else c
            extra = set(range(X.shape[1] - KD, X.shape[1]))
            mask = np.array([any(f in extra for f in t) for t in m.term_features_])
            out[f"share_{view}"] = c[:, mask].sum(1) / np.maximum(c.sum(1), 1e-12)
        out["terms"] = np.array(m.term_names_, dtype=str)
        tmp = fp.with_name(fp.stem + ".partial.npz")
        np.savez(tmp, **out)
        os.replace(tmp, fp)
        log(tag, "fold", k, f"{time.time() - t0:.0f}s clean", f1(y[bb], out["clean"], D.classes),
            "noise03", f1(y[bb], out["noise03"], D.classes))
        del m, X, N, Lk, Lnk
        gc.collect()
    n = len(y)
    res = {v: np.empty(n, dtype=object) for v in ("clean", "noise03")}
    share = {v: np.full(n, np.nan) for v in res}
    for k in range(len(D.F)):
        with np.load(WORK / f"fold_{tag}_{k}.npz", allow_pickle=False) as z:
            for v in res:
                res[v][z["rows"]] = z[v]
                share[v][z["rows"]] = z[f"share_{v}"]
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez(tmp, columns=np.array(lnames, dtype=str), **{v: res[v].astype(str) for v in res},
             **{f"share_{v}": share[v] for v in res})
    os.replace(tmp, path)
    log(tag, "done: clean", f1(y, res["clean"], D.classes), "noise03", f1(y, res["noise03"], D.classes))


def read(tag):
    with np.load(WORK / f"cfg_{tag}.npz", allow_pickle=False) as z:
        return {k: (z[k].astype(object) if k in ("clean", "noise03") else z[k]) for k in z.files}


def summary(D, tag, base):
    y, days, classes, F = D.y, D.days, D.classes, D.F
    r = read(tag)
    c, n = r["clean"], r["noise03"]
    per = f1_score(y, c, labels=classes, average=None, zero_division=0)
    pern = f1_score(y, n, labels=classes, average=None, zero_division=0)
    pc = {k: round(100 * float(v), 2) for k, v in zip(classes, per)}
    o = {"columns": [str(s) for s in r["columns"]], "n_library_columns": int(len(r["columns"])),
         "cv_macro_f1": f1(y, c, classes), "accuracy": round(100 * float((c == y).mean()), 2),
         "noise03_macro_f1": f1(y, n, classes), "noise03_accuracy": round(100 * float((n == y).mean()), 2),
         "mean_residual_share": round(float(r["share_clean"].mean()), 4),
         "mean_residual_share_noise03": round(float(r["share_noise03"].mean()), 4),
         "per_class_f1": pc, "per_class_f1_noise03": {k: round(100 * float(v), 2) for k, v in zip(classes, pern)},
         "chaetoceros_f1": {k: pc[k] for k in CHAETO}, "leptocylindrus_f1": pc["Leptocylindrus_spp"],
         "skeletonema_f1": None, "chain_formers_mean_f1": round(float(np.mean([pc[k] for k in CHAINS])), 2)}
    o["noise03_drop"] = round(o["cv_macro_f1"] - o["noise03_macro_f1"], 2)
    if tag != "base":
        o["gain_vs_base"] = ev.paired(y, c, base["clean"], days, classes)
        o["gain_vs_base"]["per_fold_pp"] = [round(f1(y[b], c[b], classes) - f1(y[b], base["clean"][b], classes), 2)
                                            for _, b in F]
        o["noise03_gain_vs_base"] = ev.paired(y, n, base["noise03"], days, classes)
        o["drop_change_vs_base"] = drop_interval(D, c, n, base["clean"], base["noise03"])
        base_drop = f1(y, base["clean"], classes) - f1(y, base["noise03"], classes)
        o["helps_under_noise"] = bool(o["noise03_drop"] < round(base_drop, 2))
    return o


def drop_interval(D, c, n, bc, bn):
    """Day-clustered interval (2,000 draws, seed 42) of drop(config) - drop(base)."""
    from sklearn.metrics import confusion_matrix
    y, days, classes = D.y, D.days, D.classes
    masks = [days == g for g in sorted(set(days))]
    w = np.random.default_rng(42).multinomial(len(masks), np.full(len(masks), 1 / len(masks)), size=2000)
    k = len(classes)

    def draws(p):
        blocks = np.stack([confusion_matrix(y[m], p[m], labels=classes).ravel() for m in masks])
        cm = (w @ blocks).reshape(-1, k, k)
        den = cm.sum(1) + cm.sum(2)
        return np.divide(2 * np.diagonal(cm, axis1=1, axis2=2), den, out=np.zeros_like(den, dtype=float),
                         where=den > 0).mean(1)
    diff = (draws(c) - draws(n)) - (draws(bc) - draws(bn))
    lo, hi = np.quantile(diff, [.025, .975])
    point = (f1(y, c, classes) - f1(y, n, classes)) - (f1(y, bc, classes) - f1(y, bn, classes))
    return {"diff_pp": round(point, 2), "lo_pp": round(100 * float(lo), 2), "hi_pp": round(100 * float(hi), 2)}


def passes(o, base):
    g = o["gain_vs_base"]
    a = g["diff_pp"] >= 0.3 and sum(v > 0 for v in g["per_fold_pp"]) >= 4
    b = round(base["noise03_drop"] - o["noise03_drop"], 2) >= 0.3 and g["diff_pp"] >= -0.1
    return {"rule_a_clean_gain": bool(a), "rule_b_noise": bool(b), "passes": bool(a or b)}


def selection(D):
    base = read("base")
    b = summary(D, "base", base)
    table = {f: passes(summary(D, f, base), b) for f in FAMS}
    chosen = tuple(f for f in FAMS if table[f]["passes"])
    return chosen, table


def v2_tag(chosen):
    if not chosen:
        return None
    for tag, fams in CONFIGS.items():
        if fams == chosen:
            return tag
    return "v2"


def stage_gate(D):
    fit_config(D, "base", ())
    got = f1(D.y, read("base")["clean"], D.classes)
    ref = RUNS / "101_residual_audit/work/budget_k4.npz"
    with np.load(ref, allow_pickle=False) as z:
        agree = float((z["pred"].astype(object) == read("base")["clean"]).mean())
    log("gate: baseline CV macro-F1", got, "expected", BASE_F1, "prediction agreement with run 101 k4", agree)
    ev.write_json(WORK / "gate.json", {"cv_macro_f1": got, "expected": BASE_F1, "agreement_run101_k4": agree,
                                       "passed": bool(abs(got - BASE_F1) <= .02)})
    if abs(got - BASE_F1) > .02:
        raise SystemExit("GATE FAILED: baseline not reproduced")


def stage_ablate(D):
    stage_gate(D)
    for tag, fams in CONFIGS.items():
        fit_config(D, tag, fams)
    chosen, table = selection(D)
    tag = v2_tag(chosen)
    log("selected families", list(chosen), "v2 config", tag, table)
    ev.write_json(WORK / "selection.json", {"families": list(chosen), "config": tag, "table": table})
    if tag == "v2":
        fit_config(D, "v2", chosen)


def stage_report(D):
    base = read("base")
    chosen, table = selection(D)
    tag = v2_tag(chosen)
    tags = list(CONFIGS) + (["v2"] if tag == "v2" else [])
    res = {t: summary(D, t, base) for t in tags}
    b = res["base"]
    if tag:
        v = res[tag]
        gain_ok = v["gain_vs_base"]["diff_pp"] >= 1.0
        noise_ok = v["noise03_drop"] <= b["noise03_drop"]
    else:
        gain_ok = noise_ok = False
    verdict = {"selected_families": list(chosen), "v2_config": tag, "family_rules": table,
               "gain_ge_1.0": bool(gain_ok), "noise_drop_not_worse": bool(noise_ok),
               "W1_passed": bool(gain_ok and noise_ok)}
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    metrics = {"run": "103_measurement_repair", "status": "exploratory, training days only", "amendment": "AMENDMENT.md",
               "folds": "GroupKFold(5) over the 42 training days, 27,385 crops",
               "baseline_gate": json.loads((WORK / "gate.json").read_text()), "configs": res, "verdict": verdict,
               "nan_rate": D.nan, "hashes": {p: sha(HERE / p) for p in ("AMENDMENT.md", "library_v3.py", "run.py")},
               "cache_sha256": {t: sha(WORK / p) for t, p in CACHES.items()},
               "development_scored": False, "reserved_accessed": False}
    ev.write_json(HERE / "metrics.json", metrics)

    def iv(g):
        return f"{g['diff_pp']:+.2f} [{g['lo_pp']:+.2f}, {g['hi_pp']:+.2f}]"
    lines = ["# Run 103: measurement-set repair (training days only)", "",
             "Exploratory. Rules and configurations were declared in `AMENDMENT.md` before any number. "
             "27,385 crops, 42 days, `GroupKFold(5)`. Intervals: day-clustered bootstrap, 2,000 draws, seed 42.", "",
             f"Baseline gate: reproduced {b['cv_macro_f1']} (expected {BASE_F1}).", "",
             "## Configurations", "",
             "| Config | Cols | CV macro-F1 | Accuracy | Δ vs base [95%] | noise03 F1 | noise03 drop | Drop change [95%] | Residual share |",
             "|---|---|---|---|---|---|---|---|---|"]
    for t in tags:
        o = res[t]
        lines.append(f"| {t} | {o['n_library_columns']} | {o['cv_macro_f1']} | {o['accuracy']} | "
                     f"{iv(o['gain_vs_base']) if t != 'base' else '—'} | {o['noise03_macro_f1']} | {o['noise03_drop']} | "
                     f"{iv(o['drop_change_vs_base']) if t != 'base' else '—'} | {100 * o['mean_residual_share']:.1f}% |")
    lines += ["", "## Per-class F1 (clean / noise03)", "",
              "Skeletonema is not a Med class, so it has no F1 here.", "",
              "| Config | Chaetoceros curvisetus group | Chaetoceros spp | Leptocylindrus | Chain formers (mean of 8) |",
              "|---|---|---|---|---|"]
    for t in tags:
        o = res[t]
        pn = o["per_class_f1_noise03"]
        cells = [f"{o['per_class_f1'][c]} / {pn[c]}" for c in (*CHAETO, "Leptocylindrus_spp")]
        chain_n = np.mean([pn[c] for c in CHAINS])
        lines.append(f"| {t} | " + " | ".join(cells) + f" | {o['chain_formers_mean_f1']} / {chain_n:.2f} |")
    lines += ["", "## Family selection", "",
              "| Family | Clean gain | Positive folds | noise03 drop (base " + str(b["noise03_drop"]) + ") | Rule a | Rule b | Passes |",
              "|---|---|---|---|---|---|---|"]
    for f in FAMS:
        o, r = res[f], table[f]
        lines.append(f"| {f} | {o['gain_vs_base']['diff_pp']:+.2f} | {sum(v > 0 for v in o['gain_vs_base']['per_fold_pp'])}/5 | "
                     f"{o['noise03_drop']} | {r['rule_a_clean_gain']} | {r['rule_b_noise']} | {r['passes']} |")
    lines += ["", "## Verdict", ""]
    if tag:
        v = res[tag]
        lines.append(f"Selected set: {', '.join(chosen)} (config `{tag}`). Clean gain {iv(v['gain_vs_base'])} "
                     f"(needs >= +1.0); noise03 drop {v['noise03_drop']} against the baseline's {b['noise03_drop']} "
                     "(must not be larger).")
    else:
        lines.append("No family passed the selection rule, so there is no LIB-R4 v2 set.")
    lines.append("")
    lines.append("**W1 PASSED its kill rule.** Selection used the same folds that report the gain, so it carries mild "
                 "selection optimism." if verdict["W1_passed"] else
                 "**W1 FAILED its kill rule.** The result is negative; LIB-R4 stays the model of record.")
    lines += ["", "## Limits", "",
              "- noise03 here perturbs the measurement library only; Swin features and the 16 estimates stay clean.",
              "- F4 replaces the 23 columns with robust re-measurements (see AMENDMENT).", ""]
    (HERE / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    log("report written", verdict)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    D = Data()
    {"gate": stage_gate, "ablate": stage_ablate, "report": stage_report}[sys.argv[1]](D)
