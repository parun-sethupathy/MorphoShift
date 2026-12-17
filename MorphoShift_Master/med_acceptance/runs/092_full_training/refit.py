"""Refit the same 23-concept architecture on the original full Med training split."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ORIGINAL = RUNS / "044_noise_robustness"
PRELOCK = RUNS / "090_prelock"
spec = importlib.util.spec_from_file_location("blur_092", RUNS / "049_spatial_adapter/run.py")
blur = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blur)
prior = blur.pilot
MODES = ("clean", "noise03", "motion")


def balanced(rows):
    ranked = rows.assign(key=rows.ROI.map(lambda roi: hashlib.sha256(f"92:{roi}".encode()).hexdigest()))
    ranked = ranked.sort_values("key")
    ranked["rank"] = ranked.groupby("class").cumcount()
    return ranked.sort_values(["rank", "key"]).head(1000).sort_index()


def capture(rows, mode, cached, measured, threshold, stamp, verify):
    path = OUT / f"{mode}_inputs.npz"
    if not path.exists():
        if verify:
            raise ValueError("Missing captured development inputs")
        model = None if mode == "clean" else prior.encoder().features[:6].eval()
        transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
        smoother = ImageFilter.GaussianBlur(.6)
        direct, features = [], []
        with ZipFile(prior.SOURCE) as archive:
            for start in range(0, len(rows), 8):
                batch = rows.iloc[start:start + 8]
                images = []
                for row, known in zip(batch.itertuples(index=False), measured[batch.index], strict=True):
                    with archive.open(row.archive_path) as stream, Image.open(stream) as img:
                        image = blur.view(img.convert("L"), row.ROI, mode)
                    gated = prior.noise_estimate(image) > threshold
                    if mode == "clean":
                        values = known[16:].copy()
                        if gated:
                            values[:3] = prior.measure(image.filter(smoother)).image_values
                    else:
                        values = np.r_[prior.measure(image.filter(smoother) if gated else image).image_values,
                                       prior.symmetry(image)]
                    direct.append(values)
                    images.append(image)
                features.append(cached[batch.index] if mode == "clean" else prior.encode(images, model, transform))
                if (start + 8) % 2048 == 0:
                    print(mode, start + 8, "/", len(rows), flush=True)
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, ROI=rows.ROI.to_numpy(dtype="U"), x=np.concatenate(features), direct=direct, stamp=stamp)
        path.with_suffix(".tmp").replace(path)
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ROI"], rows.ROI)
        if data["stamp"].item() != stamp:
            raise ValueError("Development cache provenance mismatch")
        x, direct = data["x"], data["direct"]
    if x.shape != (len(rows), 386) or direct.shape != (len(rows), 7):
        raise ValueError("Unexpected development feature shape")
    if not np.isfinite(x).all() or not np.isfinite(direct).all():
        raise ValueError("Nonfinite development feature")
    return x, direct


def fit_or_load(path, fit, verify):
    if path.exists():
        return joblib.load(path)
    if verify:
        raise ValueError(f"Missing checkpoint: {path}")
    model = fit()
    temp = path.with_suffix(".tmp")
    joblib.dump(model, temp)
    temp.replace(path)
    return model


def main(verify):
    if shutil.disk_usage(OUT).free < 10 * 2**30:
        raise RuntimeError("C: below 10 GiB free")
    cfg = json.loads((ORIGINAL / "config.json").read_text())
    split = RUNS / "007_day_group_baseline/split_manifest.csv"
    if prior.digest(split) != "cee2fa301502a8a16815a19f0e1f8afd04064cb20642797c920afd6131700161":
        raise ValueError("Full split changed")
    if prior.digest(prior.SOURCE, "md5") != "545596d0ec137e70b44cdddf5d28bec5":
        raise ValueError("Image archive mismatch")
    idx, x, target, train, dev, _, _, _, _, _, classes = prior.load_inputs()
    train_rows, dev_rows = idx.loc[train], idx.loc[dev]
    if (len(train_rows), len(dev_rows)) != (27385, 9598) or set(train_rows.day_group) & set(dev_rows.day_group):
        raise ValueError("Unexpected full training or development groups")
    panel = balanced(dev_rows)
    if set(panel["class"]) != set(classes):
        raise ValueError("Stress panel lacks a class")
    with np.load(RUNS / "026_concept_capacity/symmetry_cues.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["ROI"], idx.ROI)
        measured = np.column_stack((target, saved["cues"]))
    aug = pd.Index(idx.ROI).get_indexer(cfg["augmentation_roi"])
    if len(aug) != 5000 or (aug < 0).any() or not train[aug].all():
        raise ValueError("Noisy fitting views changed")
    aug_x, = blur.archive_cache("training_noise_augmentation", idx.ROI.iloc[aug], ("features",))
    fitted_x = np.concatenate((x[train], aug_x))
    fitted_y = np.concatenate((target[train, :16], target[aug, :16]))
    labels = idx["class"].to_numpy()
    paths = [split, PRELOCK / "bundle.json", PRELOCK / "image_only.joblib", ORIGINAL / "config.json",
             ORIGINAL / "training_noise_augmentation.npz", RUNS / "008_image_pilot/features.npy",
             RUNS / "026_concept_capacity/symmetry_cues.npz"]
    file = OUT / "config.json"
    config = {"hashes": {p.relative_to(RUNS).as_posix(): prior.digest(p) for p in paths},
              "code_sha256": prior.digest(Path(__file__)), "fit_rows": len(train_rows),
              "full_development": len(dev_rows), "stress_rows": len(panel), "augmented": len(aug),
              "seeds": list(prior.SEEDS), "epochs": 40, "sealed_tests_accessed": False}
    if file.exists() and json.loads(file.read_text()) != config:
        raise ValueError("Frozen full-training inputs changed")
    prior.write_json(file, config)
    stamp = prior.digest(file)
    panel[["ROI", "day_group", "class"]].to_csv(OUT / "stress_manifest.csv", index=False)
    active, old = [], []
    for seed in prior.SEEDS:
        path = OUT / f"projection_seed{seed}.pt"
        if not path.exists():
            if verify:
                raise ValueError("Missing full-data projection")
            model = prior.fit_projection(fitted_x, fitted_y, seed, "wide", "cuda", 40)
            temp = path.with_suffix(".tmp")
            prior.save_projection(model, temp)
            temp.replace(path)
        active.append(blur.restore(path, 386, 16))
        old.append(blur.restore(ORIGINAL / f"noise_seed{seed}.pt", 386, 16))
    print("Full-data concept projection checkpoints ready", flush=True)
    reference = joblib.load(ORIGINAL / "matched_ebm.joblib")
    head = fit_or_load(OUT / "cbm.joblib", lambda: prior.fit_extended(
        reference, measured[train], labels[train], cfg["schema"], 3), verify)
    old_image = joblib.load(PRELOCK / "image_only.joblib")
    new_image = fit_or_load(OUT / "image_only.joblib", lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42)
    ).fit(fitted_x, np.r_[labels[train], labels[aug]]), verify)
    scale = np.subtract(*np.quantile(target[train, :16], [.75, .25], axis=0))
    if np.any(scale <= 0):
        raise ValueError("Concept-error scales must be positive")
    stats = {}
    for mode in MODES:
        rows = dev_rows if mode == "clean" else panel
        features, direct = capture(rows, mode, x, measured, cfg["noise_threshold"], stamp, verify)
        previous = prior.forecast(old, features, direct)
        candidate = prior.forecast(active, features, direct)
        truth, days = rows["class"].to_numpy(), rows.day_group.to_numpy()
        predictions = {"reference": reference.predict(previous), "full_cbm": head.predict(candidate),
                       "reference_image": old_image.predict(features), "full_image": new_image.predict(features)}
        reports = {name: prior.metrics(truth, pred, classes) for name, pred in predictions.items()}
        modes = {"n": len(rows), "scores": reports,
                 "gain_95": prior.interval(truth, predictions["reference"], predictions["full_cbm"], days, classes),
                 "gap_to_full_image_95": prior.interval(truth, predictions["full_image"], predictions["full_cbm"], days, classes),
                 "reference_nmae": float((np.abs(previous[:, :16] - target[rows.index, :16]) / scale).mean()),
                 "full_nmae": float((np.abs(candidate[:, :16] - target[rows.index, :16]) / scale).mean())}
        stats[mode] = modes
        output = rows[["ROI", "day_group", "class"]].assign(**predictions).reset_index(drop=True)
        path = OUT / f"{mode}_predictions.csv"
        if verify:
            pd.testing.assert_frame_equal(output, pd.read_csv(path))
        else:
            output.to_csv(path, index=False)
        print(mode, {name: round(s["macro_f1"], 5) for name, s in reports.items()}, flush=True)
    deltas = {mode: v["scores"]["full_cbm"]["macro_f1"] - v["scores"]["reference"]["macro_f1"]
              for mode, v in stats.items()}
    checks = {"clean_gain": deltas["clean"] >= .01 and stats["clean"]["gain_95"][0] > 0,
              "noise_and_motion": all(deltas[m] >= -.005 for m in MODES[1:]),
              "concept_fidelity": all(v["full_nmae"] <= 1.05 * v["reference_nmae"] for v in stats.values())}
    summary = {"conditions": stats, "checks": checks, "advance": all(checks.values()), "sealed_tests_accessed": False}
    if verify:
        if summary != json.loads((OUT / "metrics.json").read_text()):
            raise ValueError("Full-data refit metrics did not replay")
        prior.write_json(OUT / "verification.json", {"decisions": sum(v["n"] for v in stats.values()) * 4})
    else:
        prior.write_json(OUT / "metrics.json", summary)


if __name__ == "__main__":
    main("--verify" in sys.argv)
