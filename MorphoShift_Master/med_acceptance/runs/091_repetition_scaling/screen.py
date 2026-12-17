"""Architecture-preserving repetition weights and joint measurement reference."""

import copy
import importlib.util
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
STUDY = RUNS / "086_brightness_filter"
spec = importlib.util.spec_from_file_location("gray_study_091", STUDY / "study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
FACTORS = {"full": 1., "three_quarters": .75, "half": .5, "quarter": .25}
FIELD = "grid_repetition_strength"


def main(verify):
    prior = study.older_pipeline()
    cfg = json.loads((STUDY / "config.json").read_text())
    for key, value in cfg["files"].items():
        if prior.digest(RUNS / key) != value:
            raise ValueError(f"Prior input changed: {key}")
    idx, _, measured, _, _, scoring, _, _, _, _, classes = prior.load_inputs()
    rows = idx.loc[scoring]
    if len(rows) != 7790 or rows.day_group.nunique() != 9:
        raise ValueError("Archived source split changed")
    original = joblib.load(study.ORIGINAL / "matched_ebm.joblib")
    if list(original.feature_names_in_) != cfg["schema"]:
        raise ValueError("Reference classifier schema changed")
    slot = cfg["schema"].index(FIELD)
    terms = [i for i, indices in enumerate(original.term_features_) if slot in indices]
    heads = {}
    for tag, scale in FACTORS.items():
        model = copy.deepcopy(original)
        for term in terms:
            model.scale(term, scale)
        if model.term_features_ != original.term_features_:
            raise ValueError("Scaling changed EBM structure")
        heads[tag] = model
    image_dir = RUNS / "090_prelock"
    image_cfg = json.loads((image_dir / "image_only.json").read_text())
    if prior.digest(image_dir / "image_only.joblib") != image_cfg["checkpoint_sha256"]:
        raise ValueError("Image-only reference hash mismatch")
    image = pd.read_csv(image_dir / "image_only_predictions.csv")
    np.testing.assert_array_equal(rows.ROI, image.ROI)
    np.testing.assert_array_equal(rows["class"], image["class"])
    config = {
        "code_sha256": prior.digest(Path(__file__)), "previous_sha256": prior.digest(STUDY / "config.json"),
        "image_predictions_sha256": prior.digest(image_dir / "image_only_predictions.csv"),
        "terms": [original.term_names_[i] for i in terms], "factors": FACTORS,
        "promotion": {"motion_minimum": .01, "clean_noise_tolerance": .005},
        "source_screen_only": True, "sealed_tests_accessed": False,
    }
    path = OUT / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Frozen run configuration changed")
    prior.write_json(path, config)
    _, clear_raw, _ = study.collect_inputs(prior, rows, "clean")
    gold = np.column_stack((measured[scoring, :16], clear_raw[:, 16:]))
    truth, days = rows["class"].to_numpy(), rows.day_group.to_numpy()
    oracle = original.predict(gold)
    details = {}
    for mode in study.MODES:
        src, _, _ = study.collect_inputs(prior, rows, mode)
        preds = {name: model.predict(src) for name, model in heads.items()}
        old = pd.read_csv(STUDY / f"{mode}_predictions.csv")
        np.testing.assert_array_equal(old.ROI, rows.ROI)
        np.testing.assert_array_equal(preds["full"], old.gray_filtered)
        np.testing.assert_allclose(heads["full"].decision_function(src), original.decision_function(src), atol=1e-12, rtol=0)
        confirmed = {}
        for key, pred in {**preds, "joint_clear_reference": oracle, "image_only": image[mode].to_numpy()}.items():
            confirmed[key] = prior.metrics(truth, pred, classes)
            confirmed[key]["paired_gain_vs_full_95"] = prior.interval(truth, preds["full"], pred, days, classes)
        confirmed["joint_reference_vs_image_95"] = prior.interval(truth, image[mode].to_numpy(), oracle, days, classes)
        target = OUT / f"{mode}_predictions.csv"
        frame = rows[["ROI", "class", "day_group"]].assign(**preds, joint_clear_reference=oracle, image_only=image[mode].to_numpy())
        if verify:
            pd.testing.assert_frame_equal(pd.read_csv(target), frame.reset_index(drop=True))
        else:
            frame.to_csv(target, index=False)
        details[mode] = confirmed
        print(mode, {name: round(val["macro_f1"], 5) for name, val in confirmed.items() if isinstance(val, dict)}, flush=True)
    passing = []
    for key in list(FACTORS)[1:]:
        motion = details["motion"]
        if (motion[key]["macro_f1"] - motion["full"]["macro_f1"] >= .01
                and motion[key]["paired_gain_vs_full_95"][0] > 0
                and all(details[mode][key]["paired_gain_vs_full_95"][0] >= -.005 for mode in study.MODES[:2])
                and details["defocus"][key]["macro_f1"] >= details["defocus"]["full"]["macro_f1"] - .005):
            passing.append(key)
    outcome = {"conditions": details, "pass": passing, "sealed_tests_accessed": False}
    if verify:
        if outcome != json.loads((OUT / "metrics.json").read_text()):
            raise ValueError("Replayed metrics differ")
        prior.write_json(OUT / "verification.json", {"replayed_decisions": len(rows) * 4 * 6, "pass": passing})
    else:
        prior.write_json(OUT / "metrics.json", outcome)


if __name__ == "__main__":
    main("--verify" in sys.argv)
