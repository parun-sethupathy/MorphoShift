"""Matched source-day pilot for linked MorphoShift shape measurements."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision.models import Swin_T_Weights

from concepts import BRIGHTNESS, CLASS_IDS, IDS, PAIR, edit_ratio, glossary, paired_slots, prediction_record

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
BLUR = RUNS / "049_spatial_adapter"
PRIOR = RUNS / "044_noise_robustness"
spec = importlib.util.spec_from_file_location("blur_archive", BLUR / "run.py")
blur = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blur)
prior = blur.pilot
MODES = blur.MODES
TWO = [IDS.index(name) for name in PAIR]
KEEP = [IDS.index(name) for name in CLASS_IDS]
ARTIFACTS = ("matched_ebm.joblib", "clean_scoring.npz", "noise03_scoring.npz",
             "training_noise_augmentation.npz", *(f"noise_seed{s}.pt" for s in prior.SEEDS))


def freeze(config):
    path = OUT / "config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise ValueError("Frozen experiment inputs changed")
    prior.write_json(path, config)
    return prior.digest(path)


def check_space():
    if shutil.disk_usage(OUT).free < 10 * 2**30:
        raise RuntimeError("C: below the 10 GiB free-space floor")


def configure():
    source = json.loads((PRIOR / "config.json").read_text())
    old_lock = json.loads((BLUR / "config.json").read_text())
    for name in ("config.json", "manifest.csv", *ARTIFACTS):
        if prior.digest(PRIOR / name) != old_lock["input_sha256"][name]:
            raise ValueError(f"Frozen run 044 input mismatch: {name}")
    if prior.digest(prior.SOURCE, "md5") != "545596d0ec137e70b44cdddf5d28bec5":
        raise ValueError("Med image archive hash changed")

    idx, x, y, _, _, scoring, _, _, _, names, classes = prior.load_inputs()
    if list(IDS) != source["schema"] or list(IDS[:19]) != list(names):
        raise ValueError("Unexpected concept order")
    manifest = pd.read_csv(PRIOR / "manifest.csv")
    fit = np.flatnonzero(idx.ROI.isin(manifest.loc[manifest.role.eq("fit"), "ROI"]))
    rows = idx.loc[scoring].copy()
    aug = pd.Index(idx.ROI).get_indexer(source["augmentation_roi"])
    if ((len(fit), len(rows), len(aug), rows.day_group.nunique()) != (16852, 7790, 5000, 9)
            or not np.isin(aug, fit).all() or manifest.groupby("day_group").role.nunique().max() != 1
            or rows.ROI.tolist() != manifest.loc[manifest.role.eq("scoring"), "ROI"].tolist()
            or set(rows["class"]) != set(classes)):
        raise ValueError("Run 044 source roles, groups, or class coverage changed")

    with np.load(RUNS / "026_concept_capacity/symmetry_cues.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ROI"], idx.ROI)
        measured = np.column_stack((y, data["cues"]))

    geometry_file = prior.SOURCE.parent / "FeaturesV4.zip"
    with ZipFile(geometry_file) as archive, archive.open("FeaturesV4.csv") as stream:
        geometry = pd.read_csv(
            stream, usecols=["ROIname", "MajorAxisLength", "MinorAxisLength", "Eccentricity"]
        )
    chosen = np.r_[fit, np.flatnonzero(scoring)]
    selected = idx.ROI.iloc[chosen]
    geometry = geometry.loc[geometry.ROIname.isin(selected)].set_index("ROIname")
    major, minor, eccentricity = geometry.reindex(selected)[
        ["MajorAxisLength", "MinorAxisLength", "Eccentricity"]
    ].to_numpy().T
    ratio = minor / major
    linked = paired_slots(major, ratio)
    np.testing.assert_allclose(linked, np.column_stack((np.log1p(minor), eccentricity)), rtol=0, atol=1e-6)
    np.testing.assert_allclose(linked, measured[np.ix_(chosen, TWO)], rtol=0, atol=1e-6)
    targets = np.full((len(idx), 2), np.nan)
    targets[chosen] = np.column_stack((np.log1p(major), ratio))
    if not np.isfinite(measured).all():
        raise ValueError("Nonfinite measured inputs")

    blur_files = {mode: sorted(BLUR.glob(f"score_{mode}_*.npz")) for mode in MODES[2:]}
    if any(len(files) != 16 for files in blur_files.values()):
        raise ValueError("Incomplete run 049 blur cache")
    usage = {"fit": len(fit), "augmentation": len(aug), "scoring": len(rows)}
    config = {
        "runner_sha256": prior.digest(Path(__file__)),
        "concepts_sha256": prior.digest(OUT / "concepts.py"),
        "prior_inputs": old_lock["input_sha256"],
        "blur_config_sha256": prior.digest(BLUR / "config.json"),
        "blur_runner_sha256": prior.digest(BLUR / "run.py"),
        "blur_caches": {p.name: prior.digest(p) for files in blur_files.values() for p in files},
        "source_archive_md5": "545596d0ec137e70b44cdddf5d28bec5",
        "fit_feature_sha256": prior.digest(RUNS / "008_image_pilot/features.npy"),
        "v4_sha256": prior.digest(geometry_file),
        "symmetry_cache_sha256": prior.digest(RUNS / "026_concept_capacity/symmetry_cues.npz"),
        "roles": usage, "scoring_days": 9, "schema": list(CLASS_IDS), "seeds": list(prior.SEEDS),
        "projection_epochs": 40, "interactions": 3, "conditions": list(MODES),
        "new_direct_preprocessing": "raw fixed measurements with no quality trigger",
        "exposure": {"per_day": 32, "darken": [.8, -12], "brighten": [1.2, 12],
                     "rotate_degrees": 90},
        "gate": {"condition": "motion", "motion_gain": .01, "motion_error_reduction": .05,
                 "clean_tolerance_vs_archive": .005},
        "sealed_tests_accessed": False,
    }
    stamp = freeze(config)
    prior.write_json(OUT / "concept_glossary.json", glossary())
    manifest.to_csv(OUT / "manifest.csv", index=False)
    print("Verified source roles, archive ellipse identities, and frozen feature artifacts", flush=True)
    return idx, x, measured, fit, aug, rows, targets, classes, blur_files, stamp


def raw_direct(image):
    return np.r_[prior.measure(image).image_values, prior.symmetry(image)]


def blur_cache(rows, files, mode, stamp):
    pooled, filtered, seen = [], [], []
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            pooled.append(data["pooled"])
            filtered.append(data["direct"])
            seen.extend(data["ROI"])
    np.testing.assert_array_equal(seen, rows.ROI)
    path = OUT / f"{mode}_raw.npz"
    if not path.exists():
        values = []
        with ZipFile(prior.SOURCE) as archive:
            for index, row in enumerate(rows.itertuples(index=False), 1):
                with archive.open(row.archive_path) as stream, Image.open(stream) as im:
                    values.append(raw_direct(blur.view(im.convert("L"), row.ROI, mode)))
                if index % 2048 == 0:
                    check_space()
                    print(mode, "raw measurements", index, "/", len(rows), flush=True)
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, ROI=rows.ROI.to_numpy(dtype="U"), raw=np.asarray(values), stamp=stamp)
        path.with_suffix(".tmp").replace(path)
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ROI"], rows.ROI)
        if data["stamp"].item() != stamp:
            raise ValueError("Raw measurements do not match the frozen run")
        direct = data["raw"]
    return np.concatenate(pooled), np.concatenate(filtered), direct


def fit_models(x, measured, targets, fit, aug, idx):
    aug_x, = blur.archive_cache("training_noise_augmentation", idx.ROI.iloc[aug], ("features",))
    fitting = np.concatenate((x[fit], aug_x))
    training = np.r_[fit, aug]
    models = {}
    for name, expect in (("independent", measured[np.ix_(training, TWO)]),
                         ("linked", targets[training])):
        models[name] = []
        for seed in prior.SEEDS:
            file = OUT / f"{name}_seed{seed}.pt"
            if file.exists():
                model = blur.restore(file, 386, 2)
            else:
                model = prior.fit_projection(fitting, expect, seed, "wide", "cuda", 40)
                temporary = file.with_suffix(".tmp")
                prior.save_projection(model, temporary)
                temporary.replace(file)
            models[name].append(model)
        print(name, "three concept projections ready", flush=True)
    return models


def contender_inputs(x, direct, reference, models):
    shared = prior.forecast(reference, x, direct)
    independent = np.mean([prior.project(m, x, "cuda") for m in models["independent"]], axis=0)
    primitive = np.stack([prior.project(m, x, "cuda") for m in models["linked"]]).astype(np.float64)
    primitive[:, :, 0] = np.expm1(primitive[:, :, 0])
    major, ratio = primitive.mean(axis=0).T
    linked = paired_slots(major, ratio)
    independent_rows = shared.copy()
    linked_rows = shared.copy()
    independent_rows[:, TWO] = independent
    linked_rows[:, TWO] = linked
    return independent_rows[:, KEEP], linked_rows[:, KEEP], major, ratio, shared[:, IDS.index(BRIGHTNESS)]


def score_all(rows, measured, fit, classes, blur_files, stamp, reference, models, head, old_head):
    truth = rows["class"].to_numpy()
    days = rows.day_group.to_numpy()
    gate_pair = [CLASS_IDS.index(name) for name in PAIR]
    gold = measured[np.ix_(rows.index, TWO)]
    scale = np.subtract(*np.quantile(measured[np.ix_(fit, TWO)], [.75, .25], axis=0))
    if np.any(scale <= 0):
        raise ValueError("Expected positive fit-only error scales")
    scores = {}
    for mode in MODES:
        if mode in MODES[:2]:
            x, filtered, raw = blur.archive_cache(f"{mode}_scoring", rows.ROI, ("features", "filtered", "raw"))
        else:
            x, filtered, raw = blur_cache(rows, blur_files[mode], mode, stamp)
        reference_vector = prior.forecast(reference, x, filtered)
        archived = old_head.predict(reference_vector)
        saved = pd.read_csv(BLUR / f"{mode}_predictions.csv")
        np.testing.assert_array_equal(saved.ROI, rows.ROI)
        np.testing.assert_array_equal(archived, saved.frozen)
        independent, linked, major, ratio, quality = contender_inputs(x, raw, reference, models)
        pairs = []
        logit_edits = []
        output = rows[["ROI", "day_group", "class"]].copy()
        output["archive"] = archived
        result = {"archive": prior.metrics(truth, archived, classes)}
        for name, vector in (("independent", independent), ("linked", linked)):
            prediction = head.predict(vector)
            edited = vector.copy()
            edited[:, gate_pair] = gold
            edited_predictions = head.predict(edited)
            logit_edits.append(head.decision_function(edited))
            before_correct, edit_correct = prediction == truth, edited_predictions == truth
            error = np.abs(vector[:, gate_pair] - gold) / scale
            result[name] = {
                **prior.metrics(truth, prediction, classes),
                "pair_error": float(error.mean()), "by_measurement": dict(zip(PAIR, error.mean(0).tolist())),
                "paired_edit_macro_f1": prior.metrics(truth, edited_predictions, classes)["macro_f1"],
                "fix": int((~before_correct & edit_correct).sum()),
                "break": int((before_correct & ~edit_correct).sum()),
            }
            output[name], output[f"{name}_edited"] = prediction, edited_predictions
            pairs.append(prediction)
        np.testing.assert_array_equal(*logit_edits)
        result["linked_vs_independent_95"] = prior.interval(truth, *pairs, days, classes)
        result["linked_vs_archive_95"] = prior.interval(truth, archived, pairs[-1], days, classes)
        np.savez(OUT / f"{mode}_values.npz", ROI=rows.ROI.to_numpy(dtype="U"), archive=reference_vector,
                 independent=independent, linked=linked, major=major, ratio=ratio, measured_pair=gold,
                 fit_pair_iqr=scale, brightness_statistic=quality)
        output.to_csv(OUT / f"{mode}_predictions.csv", index=False)
        scores[mode] = result
        print(mode, {k: round(result[k]["macro_f1"], 4) for k in ("archive", "independent", "linked")}, flush=True)

    clean, motion = scores["clean"], scores["motion"]
    gain = motion["linked"]["macro_f1"] - motion["independent"]["macro_f1"]
    reduction = 1 - motion["linked"]["pair_error"] / motion["independent"]["pair_error"]
    checks = {
        "motion_gain_at_least_one_point": gain >= .01,
        "motion_gain_positive_paired_lower_bound": motion["linked_vs_independent_95"][0] > 0,
        "motion_pair_error_at_least_five_percent_lower": reduction >= .05,
        "clean_within_half_point_of_archive": clean["linked"]["macro_f1"] >= clean["archive"]["macro_f1"] - .005,
        "motion_at_least_archive": motion["linked"]["macro_f1"] >= motion["archive"]["macro_f1"],
    }
    prior.write_json(OUT / "metrics.json", {
        "conditions": scores, "motion_gain": gain, "motion_error_reduction": reduction,
        "checks": checks, "advance": all(checks.values()), "sealed_tests_accessed": False,
    })


def exposure_audit(rows, fit, measured, reference, models):
    panel = rows.assign(order=rows.ROI.map(lambda roi: hashlib.sha256(f"85:{roi}".encode()).hexdigest()))
    panel = panel.sort_values("order").groupby("day_group").head(32).sort_index()
    panel[["ROI", "day_group"]].to_csv(OUT / "exposure_manifest.csv", index=False)
    with np.load(OUT / "clean_values.npz", allow_pickle=False) as clean:
        use = pd.Index(clean["ROI"]).get_indexer(panel.ROI)
        assert np.all(use >= 0)
        base = clean["linked"][use]
    scale = np.subtract(*np.quantile(measured[np.ix_(fit, KEEP)], [.75, .25], axis=0))
    if np.any(scale <= 0):
        raise ValueError("Expected positive fit-only scales for exposure audit")
    network = prior.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    summary = {}
    with ZipFile(prior.SOURCE) as archive:
        original = []
        for row in panel.itertuples(index=False):
            with archive.open(row.archive_path) as stream, Image.open(stream) as img:
                original.append(img.convert("L"))
        for mode in ("darker", "brighter", "rotate90"):
            if mode == "rotate90":
                images = [im.transpose(Image.Transpose.ROTATE_90) for im in original]
                expected = base.copy()
                pair = [CLASS_IDS.index(f"contrast_{axis}_reflection_difference")
                        for axis in ("vertical", "horizontal")]
                expected[:, pair] = base[:, pair[::-1]]
            else:
                gain, offset = {"darker": (.8, -12), "brighter": (1.2, 12)}[mode]
                images = [Image.fromarray(np.rint(np.clip(
                    gain * np.asarray(im, dtype=np.float32) + offset, 0, 255)).astype(np.uint8)) for im in original]
                expected = base
            features = np.concatenate([
                prior.encode(images[i:i + 8], network, transform) for i in range(0, len(images), 8)
            ])
            _, linked, _, _, _ = contender_inputs(features, np.stack([raw_direct(im) for im in images]), reference, models)
            drift = np.abs(linked - expected) / scale
            summary[mode] = {"mean_normalized_drift": dict(zip(CLASS_IDS, drift.mean(0).tolist())),
                             "median_normalized_drift": dict(zip(CLASS_IDS, np.median(drift, axis=0).tolist()))}
            np.savez(OUT / f"{mode}_panel.npz", ROI=panel.ROI.to_numpy(dtype="U"), values=linked, expected=expected)
    prior.write_json(OUT / "exposure_rotation.json", {"rows": len(panel), "conditions": summary})


def export_example(head):
    with np.load(OUT / "clean_values.npz", allow_pickle=False) as data:
        values = dict(zip(CLASS_IDS, data["linked"][0], strict=True))
        major, ratio = float(data["major"][0]), float(data["ratio"][0])
        roi = str(data["ROI"][0])
        quality = {"average_gray_level_estimate": float(data["brightness_statistic"][0]),
                   "view": "clean source-screen image", "instrument": roi.split("_")[1]}
    ellipse = {"major_px": major, "short_to_long_ratio": ratio}
    baseline = prediction_record(head, values, quality, ellipse)
    altered = prediction_record(head, values, {"average_gray_level_estimate": -999, "view": "test"})
    np.testing.assert_array_equal(baseline["scores"], altered["scores"])
    ratio = float((ratio + .5) / 2)
    edited = prediction_record(head, edit_ratio(values, major, ratio), quality,
                               {"major_px": major, "short_to_long_ratio": ratio})
    prior.write_json(OUT / "example_edit.json", {"ROI": roi, "original": baseline, "edited": edited})


def main():
    check_space()
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen source replay uses local CUDA")
    idx, x, measured, fit, aug, rows, targets, classes, blur_files, stamp = configure()
    old_head = joblib.load(PRIOR / "matched_ebm.joblib")
    reference = [blur.restore(PRIOR / f"noise_seed{s}.pt", 386, 16) for s in prior.SEEDS]
    head_path = OUT / "measured_ebm.joblib"
    if head_path.exists():
        head = joblib.load(head_path)
    else:
        head = prior.fit_extended(old_head, measured[np.ix_(fit, KEEP)], idx["class"].iloc[fit],
                                  list(CLASS_IDS), 3)
        temporary = head_path.with_suffix(".tmp")
        joblib.dump(head, temporary)
        temporary.replace(head_path)
    if tuple(head.feature_names_in_) != CLASS_IDS:
        raise ValueError("Bad challenger EBM schema")
    models = fit_models(x, measured, targets, fit, aug, idx)
    score_all(rows, measured, fit, classes, blur_files, stamp, reference, models, head, old_head)
    export_example(head)
    exposure_audit(rows, fit, measured, reference, models)


if __name__ == "__main__":
    main()
