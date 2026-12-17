"""Test a direct normalized entropy and an averaged contour predictor."""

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
import torch
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
STUDY = RUNS / "086_brightness_filter"


def read_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = read_module("gray_study_088", STUDY / "study.py")
blur = read_module("blur_088", study.BLUR / "run.py")
prior = blur.pilot
NEW_ID = "crop_percentile_entropy"
E = "texture_entropy"
CONTOUR = ("mirror_asymmetry_over_span", "half_turn_asymmetry_over_span")


def entropy(image):
    pixels = np.asarray(image).ravel()
    # Exact [0,255] histogram. Weighted ranks reproduce linear quantiles.
    counts = np.bincount(pixels, minlength=256)
    cumulative = counts.cumsum()
    ranks = (pixels.size - 1) * np.array([.05, .95])
    lower = np.floor(ranks)
    lo, hi = (np.searchsorted(cumulative, lower, side="right") + (ranks - lower) *
              (np.searchsorted(cumulative, np.ceil(ranks), side="right") -
               np.searchsorted(cumulative, lower, side="right")))
    if hi == lo:
        return 0.
    bin_id = np.clip((np.arange(256) - lo) * (32 / (hi - lo)), 0, 31).astype(int)
    p = np.bincount(bin_id, weights=counts, minlength=32) / pixels.size
    return float(-(p[p > 0] * np.log2(p[p > 0])).sum() / 5)


def image_from(archive, row):
    with archive.open(row.archive_path) as stream, Image.open(stream) as image:
        return image.convert("L")


def lock_inputs():
    original = json.loads((STUDY / "config.json").read_text())
    for key, value in original["files"].items():
        if prior.digest(RUNS / key) != value:
            raise ValueError(f"Source-screen input changed: {key}")
    if prior.digest(prior.SOURCE, "md5") != "545596d0ec137e70b44cdddf5d28bec5":
        raise ValueError("Image archive mismatch")
    idx, _, measured, _, _, score, _, _, _, _, classes = prior.load_inputs()
    manifest = pd.read_csv(study.ORIGINAL / "manifest.csv")
    fits = idx.loc[idx.ROI.isin(manifest.loc[manifest.role.eq("fit"), "ROI"])]
    rows = idx.loc[score]
    if len(fits) != 16852 or len(rows) != 7790 or set(fits.day_group) & set(rows.day_group):
        raise ValueError("Unexpected archived source split")
    np.testing.assert_array_equal(rows.ROI, manifest.loc[manifest.role.eq("scoring"), "ROI"])
    with np.load(RUNS / "026_concept_capacity/symmetry_cues.npz", allow_pickle=False) as cues:
        np.testing.assert_array_equal(idx.ROI, cues["ROI"])
        measured = np.column_stack((measured, cues["cues"]))
    paths = [STUDY / "config.json", STUDY / "no_gray_ebm.joblib", STUDY / "verification.json",
             RUNS / "083_backbone_challengers/manifest.csv", study.REPLAY / "exposure_manifest.csv",
             study.REPLAY / "exposure_rotation.json"]
    info = {"code_sha256": prior.digest(Path(__file__)), "inputs_sha256": {
        p.relative_to(RUNS).as_posix(): prior.digest(p) for p in paths
    }, "entropy_id": NEW_ID, "entropy_bins": 32, "percentiles": [5, 95], "fit": len(fits), "scoring": len(rows),
            "sealed_tests_accessed": False}
    output = OUT / "config.json"
    if output.exists() and json.loads(output.read_text()) != info:
        raise ValueError("Frozen experiment configuration changed")
    prior.write_json(output, info)
    return fits, rows, measured, original["schema"], classes, prior.digest(output)


def cached_entropy(fits, rows, stamp):
    path = OUT / "entropy_values.npz"
    panel = pd.read_csv(study.REPLAY / "exposure_manifest.csv")
    subset = rows.set_index("ROI", drop=False).loc[panel.ROI]
    if not path.exists():
        train, tests, exposure = [], [], []
        with ZipFile(prior.SOURCE) as archive:
            for row in fits.itertuples(index=False):
                train.append(entropy(image_from(archive, row)))
            print("Entropy fitting measurements completed", flush=True)
            for row in rows.itertuples(index=False):
                im = image_from(archive, row)
                tests.append([entropy(blur.view(im, row.ROI, mode)) for mode in study.MODES])
            for row in subset.itertuples(index=False):
                im = image_from(archive, row)
                x = np.asarray(im, dtype=np.float32)
                exposure.append([entropy(im), *(entropy(Image.fromarray(
                    np.rint(np.clip(gain * x + offset, 0, 255)).astype(np.uint8)
                )) for gain, offset in ((.8, -12), (1.2, 12)))])
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, fit_ROI=fits.ROI.to_numpy(dtype="U"), score_ROI=rows.ROI.to_numpy(dtype="U"),
                     panel_ROI=subset.ROI.to_numpy(dtype="U"), fit=train, score=tests, exposure=exposure, stamp=stamp)
        path.with_suffix(".tmp").replace(path)
    with np.load(path, allow_pickle=False) as saved:
        if saved["stamp"].item() != stamp:
            raise ValueError("Entropy cache does not match frozen inputs")
        for key, expected in (("fit_ROI", fits.ROI), ("score_ROI", rows.ROI), ("panel_ROI", subset.ROI)):
            np.testing.assert_array_equal(saved[key], expected)
        return saved["fit"], saved["score"], saved["exposure"]


def entropy_test(fits, rows, measured, schema, classes, stamp, head, keep):
    train, tests, panel = cached_entropy(fits, rows, stamp)
    iqr = np.quantile(train, .75) - np.quantile(train, .25)
    if iqr <= 0 or not all(np.isfinite(a).all() for a in (train, tests, panel)):
        raise ValueError("Invalid normalized entropy measurements")
    slot = schema.index(E)
    names = [NEW_ID if schema[i] == E else schema[i] for i in keep]
    fitting = measured[fits.index].copy()
    fitting[:, slot] = train
    checkpoint = OUT / "entropy_ebm.joblib"
    if not checkpoint.exists():
        alternative = prior.fit_extended(head, fitting[:, keep], fits["class"].to_numpy(), names, 3)
        temp = checkpoint.with_suffix(".tmp")
        joblib.dump(alternative, temp)
        temp.replace(checkpoint)
    else:
        alternative = joblib.load(checkpoint)
    if list(alternative.feature_names_in_) != names:
        raise ValueError("Entropy head schema mismatch")
    audit = json.loads((study.REPLAY / "exposure_rotation.json").read_text())
    if len(panel) != audit["rows"]:
        raise ValueError("Exposure comparison cohort changed")
    exposure = {
        mode: {"current": audit["conditions"][mode]["mean_normalized_drift"][E],
               "candidate": float((np.abs(panel[:, i] - panel[:, 0]) / iqr).mean())}
        for i, mode in enumerate(("darker", "brighter"), 1)
    }
    truth, days = rows["class"].to_numpy(), rows.day_group.to_numpy()
    result = {}
    for i, mode in enumerate(study.MODES):
        stable, _, _ = study.collect_inputs(prior, rows, mode)
        before = head.predict(stable[:, keep])
        saved = pd.read_csv(STUDY / f"{mode}_predictions.csv")
        np.testing.assert_array_equal(rows.ROI, saved.ROI)
        np.testing.assert_array_equal(before, saved.no_gray_filtered)
        stable[:, slot] = tests[:, i]
        after = alternative.predict(stable[:, keep])
        result[mode] = {"current": prior.metrics(truth, before, classes),
                        "candidate": prior.metrics(truth, after, classes),
                        "paired_95": prior.interval(truth, before, after, days, classes)}
        rows[["ROI", "day_group", "class"]].assign(current=before, candidate=after).to_csv(
            OUT / f"entropy_{mode}_predictions.csv", index=False)
    checks = {"exposure": all(p["candidate"] <= .75 * p["current"] for p in exposure.values()),
              "clean": result["clean"]["paired_95"][0] >= -.005,
              "noise": result["noise03"]["paired_95"][0] >= -.005}
    outcome = {"exposure": exposure, "conditions": result, "checks": checks, "advance": all(checks.values())}
    prior.write_json(OUT / "entropy_metrics.json", outcome)
    print("Entropy outcome", checks, flush=True)


def rotation_cache(rows, stamp):
    path = OUT / "quarter_turn_inputs.npz"
    if not path.exists():
        references = [blur.restore(study.ORIGINAL / f"noise_seed{s}.pt", 386, 16) for s in prior.SEEDS]
        net = prior.encoder().features[:6].eval()
        transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
        threshold = json.loads((study.ORIGINAL / "config.json").read_text())["noise_threshold"]
        smoother = ImageFilter.GaussianBlur(.6)
        original, quarter, ensemble = [], [], []
        with ZipFile(prior.SOURCE) as archive:
            for start in range(0, len(rows), 8):
                views = [image_from(archive, row) for row in rows.iloc[start:start + 8].itertuples(index=False)]
                matrices = []
                for angle in (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270):
                    ims = views if angle is None else [im.transpose(angle) for im in views]
                    x = prior.encode(ims, net, transform)
                    direct = np.zeros((len(ims), 7))
                    if angle in (None, Image.Transpose.ROTATE_90):
                        direct = np.stack([np.r_[
                            prior.measure(im.filter(smoother) if prior.noise_estimate(im) > threshold else im).image_values,
                            prior.symmetry(im)
                        ] for im in ims])
                    matrices.append(prior.forecast(references, x, direct))
                original.append(matrices[0])
                quarter.append(matrices[1])
                ensemble.append(np.mean([v[:, [11, 12]] for v in matrices], axis=0))
                if (start + 8) % 256 == 0:
                    print("Quarter-turn crops", start + 8, "/", len(rows), flush=True)
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, ROI=rows.ROI.to_numpy(dtype="U"), original=np.concatenate(original),
                     quarter=np.concatenate(quarter), ensemble=np.concatenate(ensemble), stamp=stamp)
        path.with_suffix(".tmp").replace(path)
    with np.load(path, allow_pickle=False) as saved:
        if saved["stamp"].item() != stamp:
            raise ValueError("Quarter-turn cache input changed")
        np.testing.assert_array_equal(rows.ROI, saved["ROI"])
        return saved["original"], saved["quarter"], saved["ensemble"]


def rotation_test(fits, rows, measured, schema, classes, stamp, head, keep):
    slots = [schema.index(name) for name in CONTOUR]
    if slots != [11, 12]:
        raise ValueError("Wrong cached contour field order")
    sample = pd.read_csv(RUNS / "083_backbone_challengers/manifest.csv").query("pilot_role == 'scoring'")
    chosen = rows.loc[rows.ROI.isin(sample.ROI)]
    if len(chosen) != 1000 or set(chosen["class"]) != set(classes):
        raise ValueError("Run 083 scoring sample changed")
    orig, quarter, ensemble = rotation_cache(chosen, stamp)
    expected, _, _ = study.collect_inputs(prior, rows, "clean")
    np.testing.assert_allclose(orig, expected[rows.ROI.isin(chosen.ROI)], atol=5e-5, rtol=0)
    gold = measured[np.ix_(chosen.index, slots)]
    iqr = np.subtract(*np.quantile(measured[np.ix_(fits.index, slots)], [.75, .25], axis=0))
    result = {}
    truth, days = chosen["class"].to_numpy(), chosen.day_group.to_numpy()
    for mode, inputs in (("clean", orig), ("rotated90", quarter)):
        avg = inputs.copy()
        avg[:, slots] = ensemble
        before, after = head.predict(inputs[:, keep]), head.predict(avg[:, keep])
        error_before = (np.abs(inputs[:, slots] - gold) / iqr).mean(axis=0)
        error_after = (np.abs(ensemble - gold) / iqr).mean(axis=0)
        performance = {name: prior.metrics(truth, p, classes) for name, p in (("single", before), ("average", after))}
        result[mode] = {**performance, "gain": performance["average"]["macro_f1"] - performance["single"]["macro_f1"],
                        "single_error": dict(zip(CONTOUR, error_before.tolist())),
                        "average_error": dict(zip(CONTOUR, error_after.tolist())),
                        "error_reduction": float(1 - error_after.mean() / error_before.mean()),
                        "paired_95": prior.interval(truth, before, after, days, classes)}
        chosen[["ROI", "day_group", "class"]].assign(single=before, average=after).to_csv(
            OUT / f"rotation_{mode}_predictions.csv", index=False)
    primary = result["rotated90"]
    checks = {"rotation_gain": primary["gain"] >= .01 and primary["paired_95"][0] > 0,
              "rotation_error_reduction": primary["error_reduction"] >= .05,
              "clean": result["clean"]["gain"] >= -.005}
    prior.write_json(OUT / "rotation_metrics.json", {"conditions": result, "checks": checks,
                                                      "advance": all(checks.values())})
    print("Rotation outcome", checks, flush=True)


if __name__ == "__main__":
    if "--test" in sys.argv:
        assert entropy(Image.fromarray(np.zeros((20, 20), dtype=np.uint8))) == 0
        bars = np.tile(np.array([40, 120], dtype=np.uint8), (20, 8))
        np.testing.assert_allclose(entropy(Image.fromarray(bars)), .2)
        np.testing.assert_allclose(entropy(Image.fromarray(bars + 12)), .2)
        print("Entropy fixtures passed")
    else:
        if shutil.disk_usage(OUT).free < 10 * 2**30:
            raise RuntimeError("C: below 10 GiB free")
        fits, rows, measured, schema, classes, stamp = lock_inputs()
        keep = [i for i, name in enumerate(schema) if name != study.GRAY]
        head = joblib.load(STUDY / "no_gray_ebm.joblib")
        if list(head.feature_names_in_) != [schema[i] for i in keep]:
            raise ValueError("Matched EBM schema changed")
        if "--rotation-only" not in sys.argv:
            entropy_test(fits, rows, measured, schema, classes, stamp, head, keep)
        if "--entropy-only" not in sys.argv:
            if not torch.cuda.is_available():
                raise RuntimeError("Local CUDA required for the rotation comparison")
            rotation_test(fits, rows, measured, schema, classes, stamp, head, keep)
