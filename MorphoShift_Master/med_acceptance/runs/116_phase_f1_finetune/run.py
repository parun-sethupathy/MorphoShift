"""Run 116: Phase F step 3, F1 last-stage fine-tuning on the 42 training days. See AMENDMENT.md (7 December 2026).

  run.py check              reload run 115 baseline predictions (must give 91.52 and 95.88)
  run.py backbone ARM K     fine-tune one backbone (ARM glass|twin, run 094 outer fold K); glass 0 runs the sanity step
  run.py features ARM       features of all crops, views clean/noise03f/defocus/motion, from the held-out fold backbones
  run.py fits               estimators, 5-fold glass-box head, twin head, predictions
  run.py score              metrics.json
Run 115's run.py is imported read-only (-B) for its matrix, fit, prediction and scoring code; its WORK and MODELS globals
are pointed at this run, and its view_x / library_view are replaced so features come from this run and the library from
run 115. Every file loaded here was written by this run, run 115 or earlier runs of this project (trusted, local).
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
R115 = RUNS / "115_phase_f2_augmentation"
WORK = HERE / "work"
BB = WORK / "backbones"
ENC = ("clean", "noise03f", "defocus", "motion")
sys.path.insert(0, str(HERE))
import ftlib  # noqa: E402

_s = importlib.util.spec_from_file_location("r115_116", R115 / "run.py")
r115 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(r115)
ARM = {"name": "glass"}


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(HERE / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def setup():
    S = r115.setup()          # Data, candidates, layout (reads run 105 G8 inputs already copied into run 115 work/)
    S["log"] = log
    S["r105"].HERE = HERE     # run 105 log() now writes here
    r115.WORK, r115.MODELS = WORK, WORK / "models"
    WORK.mkdir(exist_ok=True)
    (WORK / "models").mkdir(exist_ok=True)
    return S


def view_x(D, v):
    """Features of this run's fold backbones (arm in ARM). noise03h uses the clean features (harness)."""
    v = "clean" if v == "noise03h" else v
    z = np.load(WORK / f"x_{ARM['name']}_{v}.npz")
    pos = pd.Series(np.arange(len(z["roi"])), index=z["roi"].astype(str)).loc[np.asarray(D.d["roi"], dtype=str)].to_numpy()
    return z["x"][pos]


_lib115 = r115.library_view


def library_view(v):
    """Library values: run 103 caches (clean, noise03) or run 115's view caches (defocus, motion)."""
    old = r115.WORK
    r115.WORK = R115 / "work"
    try:
        return _lib115(v)
    finally:
        r115.WORK = old


r115.view_x, r115.library_view = view_x, library_view


def jwrite(p, v):
    r115.jwrite(p, v)


# ------------------------------------------------------------------ checks

def stage_check():
    setup()
    sc = r115.Scorer()
    out = {}
    for tag, want in (("base", 91.52), ("imgbase", 95.88)):
        p = np.load(R115 / "work" / f"pred_{tag}_clean.npz")["proba"]
        out[tag] = sc.point(p)[0]["macro_f1"]
        assert abs(out[tag] - want) < 1e-9, (tag, out[tag])
    log("baseline reload check ok", out)
    jwrite(HERE / "baseline_check.json", {"date": time.strftime("%Y-%m-%d %H:%M"), "macro_f1": out, "ok": True})


# ------------------------------------------------------------------ fine-tuning

def outer():
    D = setup()["D"]
    return D, D.pilots.r094.folds(D.d)


def rows_paths(D):
    return r115.image_paths(D)


def build(arm):
    import torch
    sys.path.insert(0, str(RUNS / "023_grid_swin"))
    from extract import encoder
    net = encoder().features[:6]
    for p in net.parameters():
        p.requires_grad_(False)
    for i in (4, 5):
        for p in net[i].parameters():
            p.requires_grad_(True)
    if arm == "glass":
        head = torch.nn.Sequential(torch.nn.Linear(386, 256), torch.nn.GELU(), torch.nn.Linear(256, 128), torch.nn.GELU(),
                                   torch.nn.Linear(128, 16))
    else:
        head = torch.nn.Linear(384, 15)
    return net.cuda(), head.cuda()


def loader(rois, paths, view, shuffle, seed=42, workers=4):
    import torch
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(ftlib.Crops(rois, paths, view), batch_size=8 if shuffle else 64, shuffle=shuffle,
                                       generator=g if shuffle else None, num_workers=workers, persistent_workers=False,
                                       pin_memory=True)


def forward(net, head, arm, x, dims):
    f = net(x).mean((1, 2)).float()
    return head(torch_cat(f, dims)) if arm == "glass" else head(f)


def torch_cat(f, dims):
    import torch
    return torch.cat((f, dims), 1)


def stage_backbone(arm, k):
    import torch
    S = setup()
    D, F = outer()
    k = int(k)
    BB.mkdir(parents=True, exist_ok=True)
    path = BB / f"{arm}_{k}.pt"
    if path.exists():
        log("backbone", arm, k, "exists")
        return
    a, b, _ = F[k]
    roi, paths = rows_paths(D)
    y16 = D.d["rec"][:, :16]
    center = np.median(y16[a], axis=0)
    scale = np.quantile(y16[a], .75, axis=0) - np.quantile(y16[a], .25, axis=0)
    assert (scale > 0).all()
    labels = pd.Series(np.arange(15), index=list(D.classes)).loc[D.y].to_numpy()
    torch.manual_seed(42)
    np.random.seed(42)
    net, head = build(arm)
    blocks = [p for i in (4, 5) for p in net[i].parameters()]
    opt = torch.optim.AdamW([{"params": blocks, "lr": 1e-5}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.05)
    dl = loader(roi[a], paths[a], "clean", True)
    total = 3 * len(dl)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    scaler = torch.amp.GradScaler()
    tgt = torch.tensor((y16 - center) / scale, dtype=torch.float32)
    lab = torch.tensor(labels)
    curve, t0, step = [], time.time(), 0
    for ep in range(3):
        net.train()
        for i in range(4):
            net[i].eval()
        head.train()
        tot, n = 0.0, 0
        for x, dims, idx in dl:
            rows = torch.as_tensor(a[idx.numpy()])
            x, dims = x.cuda(non_blocking=True), dims.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = forward(net, head, arm, x, dims)
            out = out.float()
            if arm == "glass":
                loss = torch.nn.functional.mse_loss(out, tgt[rows].cuda())
            else:
                loss = torch.nn.functional.cross_entropy(out, lab[rows].cuda())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            tot += float(loss) * len(idx)
            n += len(idx)
            step += 1
            if step % 500 == 0:
                log("backbone", arm, k, "epoch", ep, "step", step, "/", total, f"loss {tot / n:.4f}", f"{time.time() - t0:.0f}s")
        curve.append(round(tot / n, 5))
        log("backbone", arm, k, "epoch", ep, "mean loss", curve[-1], f"{time.time() - t0:.0f}s")
    state = {"blocks": {kk: v.cpu() for kk, v in net[4:6].state_dict().items()}, "head": {kk: v.cpu() for kk, v in head.state_dict().items()},
             "center": torch.tensor(center), "scale": torch.tensor(scale)}
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    os.replace(tmp, path)
    jwrite(BB / f"{arm}_{k}.json", {"loss_per_epoch": curve, "steps": step, "seconds": round(time.time() - t0, 1),
                                    "fit_crops": int(len(a)), "held_out_crops": int(len(b))})
    log("backbone", arm, k, "saved", curve)
    if arm == "glass" and k == 0:
        sanity(D, F, net, head, center, scale, curve)


def load_backbone(arm, k):
    import torch
    net, head = build(arm)
    st = torch.load(BB / f"{arm}_{k}.pt", map_location="cpu", weights_only=True)  # written by this run
    net[4:6].load_state_dict(st["blocks"])
    head.load_state_dict(st["head"])
    return net.eval(), head.eval()


def encode(net, head, arm, rois, paths, view):
    """386 features (fp16 rounding as run 044/115) and the head outputs, in row order."""
    import torch
    feats, outs = [], []
    with torch.inference_mode():
        for x, dims, _ in loader(rois, paths, view, False):
            x, dims = x.cuda(), dims.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                f = net(x)
            sw = f.float().mean((1, 2)).cpu().numpy().astype(np.float16)
            d = dims.cpu().numpy().astype(np.float16)
            feats.append(np.column_stack((sw, d)).astype(np.float32))
            if head is not None:
                ff = torch.from_numpy(feats[-1]).cuda()
                outs.append((head(ff) if arm == "glass" else head(ff[:, :384])).float().cpu().numpy())
    return np.concatenate(feats), (np.concatenate(outs) if outs else None)


def sanity(D, F, net, head, center, scale, curve):
    a, b, _ = F[0]
    roi, paths = rows_paths(D)
    net.eval()
    head.eval()
    _, pred = encode(net, head, "glass", roi[b], paths[b], "clean")
    y = (D.d["rec"][b, :16] - center) / scale
    mse_ft = float(np.mean((pred - y) ** 2))
    mse_frozen = float(np.mean(((D.est[b, :16] - center) / scale - y) ** 2))
    ok_loss = curve[-1] < curve[0]
    ok_mse = mse_ft <= 1.10 * mse_frozen
    r = {"loss_epoch1": curve[0], "loss_epoch3": curve[-1], "loss_fell": bool(ok_loss), "heldout_mse_finetuned": round(mse_ft, 5),
         "heldout_mse_frozen_run094": round(mse_frozen, 5), "ratio": round(mse_ft / mse_frozen, 4), "limit": 1.10,
         "passed": bool(ok_loss and ok_mse), "held_out_crops": int(len(b))}
    jwrite(HERE / "sanity.json", r)
    log("SANITY", json.dumps(r))
    if not r["passed"]:
        log("SANITY FAILED: stop")
        sys.exit(4)


def stage_features(arm):
    S = setup()
    D, F = outer()
    roi, paths = rows_paths(D)
    for v in ENC:
        out = WORK / f"x_{arm}_{v}.npz"
        if out.exists():
            continue
        X = np.full((len(roi), 386), np.nan, np.float32)
        for k, (a, b, _) in enumerate(F):
            part = WORK / f"xpart_{arm}_{v}_{k}.npz"
            if not part.exists():
                net, _ = load_backbone(arm, k)
                t = time.time()
                x, _ = encode(net, None, arm, roi[b], paths[b], v)
                r115.save_npz(part, rows=b, x=x)
                log("features", arm, v, "fold", k, f"{time.time() - t:.0f}s")
            z = np.load(part)
            X[z["rows"]] = z["x"]
        assert np.isfinite(X).all()
        r115.save_npz(out, roi=roi, x=X)
        log("features", arm, v, "done")


def stage_fits():
    S = setup()
    assert json.loads((HERE / "sanity.json").read_text())["passed"]
    ARM["name"] = "glass"
    t = r115.est_models("f1", ("clean",))
    log("f1 estimator fit seconds", t)
    V = r115.make_views("f1", list(r115.EVAL_VIEWS))
    r115.fit_glass("f1", V, ("clean",))
    r115.predict_glass("f1", V, r115.EVAL_VIEWS)
    ARM["name"] = "twin"
    r115.fit_twin("imgf1", ("clean",))
    r115.predict_twin("imgf1", ["clean", "noise03f", "defocus", "motion"])
    log("f1 fits and predictions done")


# ------------------------------------------------------------------ scoring

SRC = {"v2base": (R115, "base"), "f1": (HERE, "f1"), "img_base": (R115, "imgbase"), "img_f1": (HERE, "imgf1"),
       "f2": (R115, "f2"), "img_f2": (R115, "imgf2")}
GV = r115.EVAL_VIEWS
IV = ("clean", "noise03f", "defocus", "motion")
VIEWS = {"v2base": GV, "f1": GV, "f2": GV, "img_base": IV, "img_f1": IV, "img_f2": IV}


def stage_score():
    S = setup()
    D = S["D"]
    sc = r115.Scorer()
    M, DR = {}, {}
    for name, (root, tag) in SRC.items():
        M[name] = {}
        for v in VIEWS[name]:
            z = np.load(root / "work" / f"pred_{tag}_{v}.npz")
            proba = z["proba"]
            assert np.isfinite(proba).all()
            pt, C = sc.point(proba)
            DR[(name, v)] = sc.draws(C)
            pt["macro_f1_interval"] = r115.interval(DR[(name, v)])
            if "share" in z.files:
                pt["mean_residual_share"] = round(float(z["share"].mean()), 4)
            M[name][v] = pt
        for v in VIEWS[name]:
            if v != "clean":
                M[name][v]["drop"] = round(M[name]["clean"]["macro_f1"] - M[name][v]["macro_f1"], 2)
                M[name][v]["drop_interval"] = r115.interval(DR[(name, "clean")] - DR[(name, v)])
        if name in ("v2base", "f1", "f2"):
            info = json.loads((root / "work" / f"info_{tag}.json").read_text())
            M[name]["structure"] = {"terms_by_fold": [i["n_terms"] for i in info],
                                    "declared_non_monotonic": int(sum((np.array(i["violations"]) == 1).sum() for i in info)),
                                    "declared_present": int(sum((np.array(i["violations"]) >= 0).sum() for i in info))}

    def diff(a, b, v):
        return {"diff_pp": round(M[a][v]["macro_f1"] - M[b][v]["macro_f1"], 2), "interval": r115.interval(DR[(a, v)] - DR[(b, v)])}
    C = {"f1_minus_v2base": {v: diff("f1", "v2base", v) for v in GV},
         "img_f1_minus_img_base": {v: diff("img_f1", "img_base", v) for v in IV},
         "f1_minus_img_f1": {v: diff("f1", "img_f1", v) for v in IV},
         "v2base_minus_img_base": {v: diff("v2base", "img_base", v) for v in IV},
         "descriptive_f1_minus_f2": {v: diff("f1", "f2", v) for v in GV},
         "descriptive_img_f1_minus_img_f2": {v: diff("img_f1", "img_f2", v) for v in IV}}
    fair = {}
    for v in IV:
        x = (DR[("f1", v)] - DR[("v2base", v)]) - (DR[("img_f1", v)] - DR[("img_base", v)])
        pt = (M["f1"][v]["macro_f1"] - M["v2base"][v]["macro_f1"]) - (M["img_f1"][v]["macro_f1"] - M["img_base"][v]["macro_f1"])
        fair[v] = {"glass_box_gain_minus_twin_gain_pp": round(pt, 2), "interval": r115.interval(x)}
    C["fairness_readout"] = fair
    dc = {}
    for nm, vv in (("harness_noise03", "noise03h"), ("full_noise03", "noise03f"), ("defocus", "defocus"), ("motion", "motion")):
        x = (DR[("f1", "clean")] - DR[("f1", vv)]) - (DR[("v2base", "clean")] - DR[("v2base", vv)])
        dc[nm] = {"f1_drop": M["f1"][vv]["drop"], "v2_drop": M["v2base"][vv]["drop"],
                  "drop_change_pp": round(M["f1"][vv]["drop"] - M["v2base"][vv]["drop"], 2), "interval": r115.interval(x)}
    C["drop_change_f1_vs_v2"] = dc
    f, b = M["f1"], M["v2base"]
    g = C["f1_minus_v2base"]["clean"]
    s = f["structure"]
    A = {"1_clean_within_0.5_of_baseline_or_above": {"diff_pp": g["diff_pp"], "interval": g["interval"], "pass": bool(g["diff_pp"] >= -0.5)},
         "2a_harness_noise03_drop_not_larger": {"f1": f["noise03h"]["drop"], "baseline": b["noise03h"]["drop"], "limit_1.46": 1.46,
                                                "pass": bool(f["noise03h"]["drop"] <= 1.46 + 1e-9)},
         "2b_full_pipeline_noise03_drop_not_larger": {"f1": f["noise03f"]["drop"], "baseline": 5.98,
                                                      "pass": bool(f["noise03f"]["drop"] <= 5.98 + 1e-9)},
         "3a_terms_at_most_53_every_fold": {"terms_by_fold": s["terms_by_fold"], "pass": bool(max(s["terms_by_fold"]) <= 53)},
         "3b_zero_non_monotonic_declared_curves": {"count": s["declared_non_monotonic"], "of": s["declared_present"],
                                                   "pass": bool(s["declared_non_monotonic"] == 0)},
         "3c_mean_residual_share_at_most_0.0655": {"f1": f["clean"]["mean_residual_share"], "baseline": b["clean"]["mean_residual_share"],
                                                   "pass": bool(f["clean"]["mean_residual_share"] <= 0.0655 + 1e-12)}}
    A["all_pass"] = bool(all(v["pass"] for v in A.values() if isinstance(v, dict)))
    A["switch_threshold_plus_1.0_lower_bound_above_0"] = bool(g["diff_pp"] >= 1.0 and g["interval"][0] > 0)
    A["verdict"] = "F1 passes the adoption rule (replacement candidate for SYKE)" if A["all_pass"] else "no F1 model"
    curves = {p.stem: json.loads(p.read_text()) for p in sorted(BB.glob("*.json"))}
    out = {"run": "116_phase_f1_finetune", "date": time.strftime("%Y-%m-%d"),
           "baseline_check": json.loads((HERE / "baseline_check.json").read_text()),
           "sanity": json.loads((HERE / "sanity.json").read_text()), "training_curves": curves, "models": M,
           "comparisons": C, "adoption": A,
           "configurations_tried": {"f1_glass_box": 1, "f1_twin": 1, "baseline_v2": 1, "baseline_image_only": 1},
           "descriptive_only": ["f2", "img_f2"],
           "interval_method": "paired day-clustered bootstrap, 2000 draws, seed 114, per-day confusion matrices",
           "n_crops": int(len(D.y)), "n_days": int(len(sc.days))}
    jwrite(HERE / "metrics.json", out)
    log("score done; verdict:", A["verdict"], "clean f1", f["clean"]["macro_f1"], "v2", b["clean"]["macro_f1"])


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "backbone":
        stage_backbone(sys.argv[2], sys.argv[3])
    elif st == "features":
        stage_features(sys.argv[2])
    else:
        {"check": stage_check, "fits": stage_fits, "score": stage_score}[st]()
