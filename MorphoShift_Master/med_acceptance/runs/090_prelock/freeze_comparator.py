"""Fit and pin one matched image-only logistic comparator before any reserve run."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from frozen_inference import LEAD, OUT, RUNS, blur, configuration, prior


def main():
    configuration(write=False)
    manifest = pd.read_csv(LEAD / "manifest.csv")
    config = json.loads((LEAD / "config.json").read_text())
    if prior.digest(LEAD / "manifest.csv") != config["manifest_sha256"]:
        raise ValueError("Source fitting manifest changed")
    idx, x, _, _, _, score, _, _, _, _, classes = prior.load_inputs()
    fit = np.flatnonzero(idx.ROI.isin(manifest.loc[manifest.role.eq("fit"), "ROI"]))
    aug = pd.Index(idx.ROI).get_indexer(config["augmentation_roi"])
    held = idx.loc[score]
    if ((len(fit), len(aug), len(held)) != (16852, 5000, 7790) or not np.isin(aug, fit).all()
            or set(held.day_group) & set(idx.day_group.iloc[fit])):
        raise ValueError("Invalid image-control grouping")
    y = idx["class"].to_numpy()
    augmented = LEAD / "training_noise_augmentation.npz"
    aug_x, = blur.archive_cache("training_noise_augmentation", idx.ROI.iloc[aug], ("features",))
    file = OUT / "image_only.joblib"
    metadata = OUT / "image_only.json"
    cfg = {"code_sha256": prior.digest(OUT / "freeze_comparator.py"),
           "bundle_sha256": prior.digest(OUT / "bundle.json"),
           "manifest_sha256": prior.digest(LEAD / "manifest.csv"),
           "feature_sha256": prior.digest(RUNS / "008_image_pilot/features.npy"),
           "augmentation_sha256": prior.digest(augmented), "fit_rows": len(fit),
           "noisy_views": len(aug), "C": 1., "balanced": True,
           "sealed_tests_accessed": False}
    if file.exists() and metadata.exists():
        old = json.loads(metadata.read_text())
        if old["config"] != cfg or old["checkpoint_sha256"] != prior.digest(file):
            raise ValueError("Image comparator provenance mismatch")
        model = joblib.load(file)
    else:
        old = None
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=1, class_weight="balanced", max_iter=1000, random_state=42
        ))
        model.fit(np.concatenate((x[fit], aug_x)), y[np.r_[fit, aug]])
        temporary = file.with_suffix(".tmp")
        joblib.dump(model, temporary)
        temporary.replace(file)
    results = {}
    predictions = held[["ROI", "class", "day_group"]].copy()
    for mode in ("clean", "noise03", "defocus", "motion"):
        if mode in ("clean", "noise03"):
            features, = blur.archive_cache(f"{mode}_scoring", held.ROI, ("features",))
        else:
            features, rois = [], []
            for path in sorted((RUNS / "049_spatial_adapter").glob(f"score_{mode}_*.npz")):
                with np.load(path, allow_pickle=False) as data:
                    rois.extend(data["ROI"])
                    features.append(data["pooled"])
            np.testing.assert_array_equal(rois, held.ROI)
            features = np.concatenate(features)
        predictions[mode] = model.predict(features)
        results[mode] = prior.metrics(held["class"].to_numpy(), predictions[mode].to_numpy(), classes)
    record = {"config": cfg, "checkpoint_sha256": prior.digest(file), "source_scoring": results}
    if old is not None and old != record:
        raise ValueError("Image-control metrics did not replay")
    prediction_path = OUT / "image_only_predictions.csv"
    if old is not None:
        pd.testing.assert_frame_equal(predictions.reset_index(drop=True), pd.read_csv(prediction_path))
    else:
        predictions.to_csv(prediction_path, index=False)
        prior.write_json(metadata, record)
    print({mode: round(result["macro_f1"], 5) for mode, result in results.items()}, flush=True)


if __name__ == "__main__":
    main()
