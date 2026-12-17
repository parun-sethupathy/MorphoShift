"""Compare pretrained encoders with the same measurement targets and EBM."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import time
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import timm
import torch
from torchvision.models import Swin_B_Weights, Swin_T_Weights, swin_b
from torchvision.transforms._presets import ImageClassification

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
PRIOR = RUNS / "044_noise_robustness"
BACKBONES = {
    "swin_tiny": None,
    "swin_base": ("torchvision.swin_b", 2),
    "convnext_v2_base": ("convnextv2_base.fcmae_ft_in1k", 2),
    "beit_v2_base": ("beitv2_base_patch16_224.in1k_ft_in1k", 5),
    "davit_base": ("davit_base.msft_in1k", 2),
    "pvt_v2_b5": ("pvt_v2_b5.in1k", 2),
    "tnt_base": ("tnt_b_patch16_224.in1k", 5),
}
MODES = ("clean", "noise03")
spec = importlib.util.spec_from_file_location("noise_pilot_044", PRIOR / "run.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def sample(rows, count):
    ranked = rows.assign(order=rows.ROI.map(
        lambda roi: hashlib.sha256(f"42:{roi}".encode()).hexdigest()
    )).sort_values("order")
    ranked["rank"] = ranked.groupby("class", sort=False).cumcount()
    return ranked.sort_values(["rank", "order"]).head(count).sort_index()


def frozen_json(path, values):
    if path.exists() and json.loads(path.read_text()) != values:
        raise ValueError(f"Frozen inputs changed: {path}")
    prior.write_json(path, values)


def configure():
    config = json.loads((PRIOR / "config.json").read_text())
    if prior.digest(PRIOR / "manifest.csv") != config["manifest_sha256"]:
        raise ValueError("Run 044 manifest hash mismatch")
    idx, features, targets, train, _, score, _, _, _, _, classes = prior.load_inputs()
    roles = pd.read_csv(PRIOR / "manifest.csv").set_index("ROI").reindex(idx.ROI)
    if not np.array_equal(roles.day_group[roles.role.notna()], idx.day_group[train]):
        raise ValueError("Recorded station-day mismatch")
    fit = sample(idx.loc[roles.role.to_numpy() == "fit"], 4000)
    scoring = sample(idx.loc[score], 1000)
    aug = sample(fit.loc[fit.ROI.isin(config["augmentation_roi"])], 1000)
    if (len(fit), len(scoring)) != (4000, 1000) or len(aug) == 0:
        raise ValueError("Unexpected pilot sample size")
    if any(set(rows["class"]) != set(classes) for rows in (fit, scoring)):
        raise ValueError("Class coverage is incomplete")
    if set(fit.day_group) & set(scoring.day_group):
        raise ValueError("Fit and scoring station days overlap")
    if not np.array_equal(score, roles.role.to_numpy() == "scoring"):
        raise ValueError("Run 044 scoring role mismatch")

    inputs = {name: prior.digest(PRIOR / name) for name in (
        "config.json", "manifest.csv", "matched_ebm.joblib", "clean_scoring.npz",
        "noise03_scoring.npz", "training_noise_augmentation.npz"
    )}
    inputs["source_md5"] = prior.digest(prior.SOURCE, "md5")
    if inputs["source_md5"] != "545596d0ec137e70b44cdddf5d28bec5":
        raise ValueError("Image archive hash mismatch")
    inputs["clean_feature_sha256"] = prior.digest(RUNS / "008_image_pilot/features.npy")
    manifest = pd.concat([
        rows[["ROI", "class", "day_group", "archive_path"]].assign(pilot_role=role)
        for role, rows in (("fit", fit), ("augmentation", aug), ("scoring", scoring))
    ])
    manifest_data = manifest.to_csv(index=False).encode("utf-8")
    frozen_json(OUT / "config.json", {
        "inputs": inputs,
        "manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
        "seeds": list(prior.SEEDS),
        "epochs": 40,
        "score_station_days": int(scoring.day_group.nunique()),
        "schema": config["schema"],
        "reserved_test_evaluated": False,
        "da_flowcam_evaluated": False,
    })
    (OUT / "manifest.csv").write_bytes(manifest_data)
    return config, idx, features, targets, fit, aug, scoring, classes


def slice_cache(path, expected, rows, field):
    with np.load(path, allow_pickle=False) as stored:
        if stored["ROI"].tolist() != list(expected):
            raise ValueError(f"ROI order changed: {path}")
        positions = pd.Index(stored["ROI"]).get_indexer(rows.ROI)
        if np.any(positions < 0):
            raise ValueError(f"Missing ROIs: {path}")
        return stored[field][positions]


@torch.inference_mode()
def capture(rows, batches, net, block, transform, device, mode):
    output = []
    with zipfile.ZipFile(prior.SOURCE) as archive:
        for start in range(0, len(rows), batches):
            images = []
            for row in rows.iloc[start:start + batches].itertuples(index=False):
                with archive.open(row.archive_path) as handle, Image.open(handle) as im:
                    images.append(prior.corrupted(im.convert("L"), row.ROI, mode))
            tensor = torch.stack([prior.prepare(im, transform) for im in images]).to(device)
            with torch.autocast(device, dtype=torch.float16):
                if block is None:
                    grid = net(tensor).permute(0, 3, 1, 2)
                else:
                    grid, = net.forward_intermediates(
                        tensor, indices=[block], stop_early=True, intermediates_only=True
                    )
            if grid.ndim != 4 or tuple(grid.shape[2:]) != (14, 14):
                raise ValueError(f"Expected NCHW 14x14 grid, got {tuple(grid.shape)}")
            pooled = grid.float().mean((2, 3)).cpu().numpy().astype(np.float16)
            dims = np.log1p([im.size for im in images]).astype(np.float16)
            output.append(np.column_stack((pooled, dims)))
    extracted = np.concatenate(output).astype(np.float32)
    if not np.isfinite(extracted).all():
        raise ValueError(f"Nonfinite {mode} features")
    return extracted


def candidate_features(folder, name, groups, batch):
    model_name, block = BACKBONES[name]
    if name == "swin_base":
        url = Swin_B_Weights.IMAGENET1K_V1.url
        path = OUT / "weights" / url.rsplit("/", 1)[-1]
        checksum = prior.digest(path)
        if not checksum.startswith("68c6b09e"):
            raise ValueError("Swin-Base publisher hash prefix mismatch")
        meta = {"url": url, "sha256": checksum, "verification": "publisher SHA256 prefix"}
        net = swin_b(weights=None)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model = net.features[:6].eval().cuda()
        transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    else:
        path = OUT / "weights" / f"{model_name}.safetensors"
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
        if prior.digest(path) != meta["sha256"]:
            raise ValueError("Checkpoint SHA256 mismatch")
        model = timm.create_model(
            model_name, pretrained=True, pretrained_cfg_overlay={"file": str(path)}
        ).eval().cuda()
        settings = model.pretrained_cfg
        transform = ImageClassification(
            crop_size=224, resize_size=232, interpolation=Swin_T_Weights.IMAGENET1K_V1.transforms().interpolation,
            mean=settings["mean"], std=settings["std"],
        )
    frozen_json(folder / "encoder.json", {
        "model": model_name, "block": block, "checkpoint": meta,
        "torch": torch.__version__, "timm": timm.__version__,
    })
    if name == "swin_base":
        block = None
    values = []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for key, mode, rows in groups:
        file = folder / f"{key}.npz"
        if file.exists():
            with np.load(file, allow_pickle=False) as saved:
                if saved["ROI"].tolist() != rows.ROI.tolist():
                    raise ValueError(f"Cache order changed: {file}")
                values.append(saved["features"])
            continue
        while True:
            try:
                capture(rows.iloc[:min(16, len(rows))], batch, model, block, transform, "cuda", mode)
                break
            except torch.cuda.OutOfMemoryError:
                if batch <= 2:
                    raise
            batch = max(2, batch // 2)
            torch.cuda.empty_cache()
        pieces = []
        for offset in range(0, len(rows), 512):
            pieces.append(capture(rows.iloc[offset:offset + 512], batch, model, block, transform, "cuda", mode))
            print(name, key, min(offset + 512, len(rows)), "/", len(rows), flush=True)
        features = np.concatenate(pieces)
        temporary = file.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez(stream, ROI=rows.ROI.to_numpy(dtype="U"), features=features)
        temporary.replace(file)
        values.append(features)
    runtime = {"encode_seconds_this_invocation": time.perf_counter() - start,
               "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20, "batch": batch}
    return values, runtime


def evaluate(name, batch, data):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    config, idx, cached, targets, fit, aug, scoring, classes = data
    expected = idx.loc[idx.ROI.isin(pd.read_csv(PRIOR / "manifest.csv").query(
        "role == 'scoring'").ROI), "ROI"]
    direct = {
        mode: slice_cache(PRIOR / f"{mode}_scoring.npz", expected, scoring, "filtered")
        for mode in MODES
    }
    if BACKBONES[name] is None:
        x_fit, x_clean = cached[fit.index], cached[scoring.index]
        x_aug = slice_cache(PRIOR / "training_noise_augmentation.npz", config["augmentation_roi"], aug, "features")
        x_noisy = slice_cache(PRIOR / "noise03_scoring.npz", expected, scoring, "features")
        runtime = {"feature_source": "existing Swin-Tiny caches"}
    else:
        groups = (("fit_features", "clean", fit), ("augmentation_features", "training_noise", aug),
                  ("clean_features", "clean", scoring), ("noise_features", "noise03", scoring))
        (x_fit, x_aug, x_clean, x_noisy), runtime = candidate_features(folder, name, groups, batch)
        torch.cuda.empty_cache()
    start = time.perf_counter()
    train_x = np.concatenate((x_fit, x_aug))
    train_y = targets[np.r_[fit.index, aug.index], :16]
    scale = np.subtract(*np.quantile(targets[fit.index, :16], [.75, .25], axis=0))
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Pilot measurement IQR is zero or nonfinite")
    head = joblib.load(PRIOR / "matched_ebm.joblib")
    if list(head.feature_names_in_) != config["schema"]:
        raise ValueError("23-concept EBM schema mismatch")
    truth = scoring["class"].to_numpy()
    gold = targets[scoring.index, :16]
    ensemble = {mode: [] for mode in MODES}
    for seed in prior.SEEDS:
        model = prior.fit_projection(train_x, train_y, seed, "wide", "cuda", 40)
        prior.save_projection(model, folder / f"projection_seed{seed}.pt")
        for mode, x_score in zip(MODES, (x_clean, x_noisy)):
            values = prior.project(model, x_score, "cuda")
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite concept outputs: {mode} / {seed}")
            ensemble[mode].append(values)
        print(name, "completed fit seed", seed, flush=True)

    results = {}
    comparison = scoring[["ROI", "day_group", "class"]].copy()
    for mode, vectors in ensemble.items():
        calculated = direct[mode]
        measured = head.predict(np.column_stack((gold, calculated)))
        concepts = np.mean(vectors, axis=0)
        prediction = head.predict(np.column_stack((concepts, calculated)))
        results[mode] = {
            **prior.metrics(truth, prediction, classes),
            "mean_concept_nmae": float((np.abs(concepts - gold) / scale).mean()),
            "per_concept_nmae": dict(zip(config["schema"][:16],
                (np.abs(concepts - gold) / scale).mean(axis=0).tolist())),
            "seed_macro_f1": [prior.metrics(truth, head.predict(np.column_stack((v, calculated))), classes)["macro_f1"]
                              for v in vectors],
            "measured_macro_f1": prior.metrics(truth, measured, classes)["macro_f1"],
            "replacements_fixed": int(((prediction != truth) & (measured == truth)).sum()),
            "replacements_broken": int(((prediction == truth) & (measured != truth)).sum()),
        }
        comparison[mode] = prediction
        comparison[f"{mode}_measured"] = measured
        np.savez(folder / f"{mode}_concept_predictions.npz", ROI=scoring.ROI.to_numpy(dtype="U"),
                 projected=concepts, direct=calculated, measured=gold)
    comparison.to_csv(folder / "predictions.csv", index=False)
    runtime["fit_score_seconds"] = time.perf_counter() - start
    prior.write_json(folder / "metrics.json", {"scores": results, "runtime": runtime})
    print(name, {mode: round(scores["macro_f1"], 4) for mode, scores in results.items()}, flush=True)


def summarize(classes):
    baseline = OUT / "swin_tiny" / "metrics.json"
    if not baseline.exists():
        return
    control = json.loads(baseline.read_text())["scores"]
    ref = pd.read_csv(baseline.with_name("predictions.csv"))
    board = {}
    for name in BACKBONES:
        path = OUT / name / "metrics.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        rows = pd.read_csv(path.with_name("predictions.csv"))
        if not rows[["ROI", "day_group", "class"]].equals(ref[["ROI", "day_group", "class"]]):
            raise ValueError(f"Prediction rows differ: {name}")
        scores = report["scores"]
        gain = {mode: scores[mode]["macro_f1"] - control[mode]["macro_f1"] for mode in MODES}
        paired = {mode: prior.interval(ref["class"].to_numpy(), ref[mode].to_numpy(),
                    rows[mode].to_numpy(), ref.day_group.to_numpy(), classes) for mode in MODES}
        promote = any(gain[mode] >= .01 and paired[mode][0] > 0
                      and scores[mode]["mean_concept_nmae"] <= control[mode]["mean_concept_nmae"]
                      and gain[other] >= -.01 for mode, other in (MODES, MODES[::-1]))
        board[name] = {"scores": scores, "gain": gain, "paired_95": paired,
                       "promote": promote, "runtime": report["runtime"]}
    prior.write_json(OUT / "leaderboard.json", board)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=BACKBONES, nargs="+", default=list(BACKBONES))
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Local CUDA unavailable")
    if shutil.disk_usage(OUT).free < 10 * 2**30:
        raise RuntimeError("Below 10 GiB free")
    data = configure()
    for name in args.only:
        if not (OUT / name / "metrics.json").exists():
            evaluate(name, args.batch, data)
        summarize(data[-1])
