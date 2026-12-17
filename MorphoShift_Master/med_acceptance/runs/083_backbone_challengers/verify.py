"""Replay each saved class prediction from the named concept interface."""

import json
import math

import joblib
import numpy as np
import pandas as pd

from pilot import BACKBONES, MODES, OUT, PRIOR, prior


def main():
    config = json.loads((OUT / "config.json").read_text())
    if prior.digest(OUT / "manifest.csv") != config["manifest_sha256"]:
        raise ValueError("Pilot manifest hash changed")
    if prior.digest(PRIOR / "matched_ebm.joblib") != config["inputs"]["matched_ebm.joblib"]:
        raise ValueError("Frozen EBM hash changed")
    manifest = pd.read_csv(OUT / "manifest.csv")
    fit = manifest.query("pilot_role == 'fit'")
    aug = manifest.query("pilot_role == 'augmentation'")
    held = manifest.query("pilot_role == 'scoring'")
    if (len(fit), len(aug), len(held)) != (4000, 1000, 1000):
        raise ValueError("Unexpected sample sizes")
    if (not set(aug.ROI).issubset(fit.ROI) or set(fit.ROI) & set(held.ROI)
            or set(fit.day_group) & set(held.day_group)):
        raise ValueError("Pilot fit or augmentation overlaps scoring")
    outcome = joblib.load(PRIOR / "matched_ebm.joblib")
    classes = sorted(held["class"].unique())
    truth = held["class"].to_numpy()
    control = {}
    verified = []
    for name in BACKBONES:
        folder = OUT / name
        if not (folder / "metrics.json").exists():
            continue
        results = json.loads((folder / "metrics.json").read_text())["scores"]
        pred = pd.read_csv(folder / "predictions.csv")
        np.testing.assert_array_equal(pred.ROI, held.ROI)
        np.testing.assert_array_equal(pred["class"], truth)
        np.testing.assert_array_equal(pred.day_group, held.day_group)
        for mode in MODES:
            with np.load(folder / f"{mode}_concept_predictions.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["ROI"], held.ROI)
                projected, direct, gold = (data[s] for s in ("projected", "direct", "measured"))
            if projected.shape != (1000, 16) or direct.shape != (1000, 7) or gold.shape != (1000, 16):
                raise ValueError(f"Invalid concept dimensions for {name} / {mode}")
            if not all(np.isfinite(v).all() for v in (projected, direct, gold)):
                raise ValueError(f"Nonfinite concepts for {name} / {mode}")
            if name == "swin_tiny":
                control[mode] = direct, gold
            else:
                np.testing.assert_array_equal(direct, control[mode][0])
                np.testing.assert_array_equal(gold, control[mode][1])
            original = outcome.predict(np.column_stack((projected, direct)))
            edited = outcome.predict(np.column_stack((gold, direct)))
            np.testing.assert_array_equal(original, pred[mode])
            np.testing.assert_array_equal(edited, pred[f"{mode}_measured"])
            for label, value in prior.metrics(truth, original, classes).items():
                if isinstance(value, dict):
                    assert results[mode][label] == value
                else:
                    assert math.isclose(results[mode][label], value, rel_tol=1e-12)
            assert ((original != truth) & (edited == truth)).sum() == results[mode]["replacements_fixed"]
            assert ((original == truth) & (edited != truth)).sum() == results[mode]["replacements_broken"]
        verified.append(name)
    prior.write_json(OUT / "verification.json", {
        "replayed": verified, "score_rois": len(held), "conditions": list(MODES),
        "station_days": int(held.day_group.nunique()), "concept_dimensions": [16, 7],
    })
    print("Verified", verified, "on", len(held), "images in both conditions")


if __name__ == "__main__":
    main()
