"""Separate the effects of the gray-level input and inference-time filtering."""

import importlib.util
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ORIGINAL = RUNS / "044_noise_robustness"
BLUR = RUNS / "049_spatial_adapter"
REPLAY = RUNS / "085_linked_geometry"
MODES = ("clean", "noise03", "defocus", "motion")
ARMS = ("gray_filtered", "gray_raw", "no_gray_filtered", "no_gray_raw")
GRAY = "texture_average_gray_level"
TOLERANCE = .005


def with_direct(saved, raw):
    """Replace only the first three direct measurements, the grid values."""
    if saved.ndim != 2 or saved.shape[1] != 23 or raw.shape != (len(saved), 7):
        raise ValueError("Expected matching 23- and seven-value vectors")
    if not np.array_equal(saved[:, 19:], raw[:, 3:]):
        raise ValueError("The filter must preserve direct symmetry measures")
    if not np.isfinite(saved).all() or not np.isfinite(raw).all():
        raise ValueError("Nonfinite concept measurement")
    return np.column_stack((saved[:, :16], raw))


def factorial_effects(scores):
    gray_filtered, gray_raw, no_gray_filtered, no_gray_raw = (scores[name] for name in ARMS)
    gray_removed_filtered = no_gray_filtered - gray_filtered
    gray_removed_raw = no_gray_raw - gray_raw
    filter_with_gray = gray_filtered - gray_raw
    filter_without_gray = no_gray_filtered - no_gray_raw
    return {
        "remove_gray_filtered": gray_removed_filtered,
        "remove_gray_raw": gray_removed_raw,
        "filter_gain_with_gray": filter_with_gray,
        "filter_gain_without_gray": filter_without_gray,
        "filter_interaction": filter_without_gray - filter_with_gray,
        "remove_gray_and_filter": no_gray_raw - gray_filtered,
    }


def confidence_intervals(predictions, rows, classes):
    """Use one shared station-day draw for the four arms of each contrast."""
    groups = list(rows.groupby("day_group", sort=True).indices.values())
    n_days = len(groups)
    weights = np.random.default_rng(42).multinomial(n_days, np.full(n_days, 1 / n_days), size=2000)
    truth = rows["class"].to_numpy()
    counts = {}
    for name, pred in predictions.items():
        matrices = np.stack([confusion_matrix(truth[idx], pred[idx], labels=classes).ravel() for idx in groups])
        sampled = (weights @ matrices).reshape(-1, len(classes), len(classes))
        num = 2 * np.diagonal(sampled, axis1=1, axis2=2)
        denom = sampled.sum(axis=1) + sampled.sum(axis=2)
        counts[name] = np.divide(num, denom, out=np.zeros_like(num, dtype=float), where=denom > 0).mean(axis=1)
    return {name: np.quantile(draws, [.025, .975]).tolist() for name, draws in factorial_effects(counts).items()}


def older_pipeline():
    spec = importlib.util.spec_from_file_location("prior_blur", BLUR / "run.py")
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    return prior.pilot


def raw_path(mode):
    if mode in MODES[:2]:
        return ORIGINAL / f"{mode}_scoring.npz"
    return REPLAY / f"{mode}_raw.npz"


def collect_inputs(prior, rows, mode):
    with np.load(REPLAY / f"{mode}_values.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["ROI"], rows.ROI)
        filtered = saved["archive"]
    with np.load(raw_path(mode), allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["ROI"], rows.ROI)
        raw = with_direct(filtered, saved["raw"])
        if mode in MODES[:2]:
            np.testing.assert_array_equal(filtered[:, 16:], saved["filtered"])
            flagged = int(saved["flags"].sum())
        else:
            if saved["stamp"].item() != prior.digest(REPLAY / "config.json"):
                raise ValueError("Invalid cached raw blur measurements")
            flagged = None
    return filtered, raw, flagged


def preflight(prior):
    archive_cfg = json.loads((ORIGINAL / "config.json").read_text())
    memo = json.loads((REPLAY / "config.json").read_text())
    previous = json.loads((REPLAY / "verification.json").read_text())
    if (set(previous["verified_conditions"]) != set(MODES)
            or previous["checked_class_decisions"] != 155800):
        raise ValueError("Run 085 replay is incomplete")
    for filename in ("config.json", "manifest.csv", "matched_ebm.joblib", "clean_scoring.npz", "noise03_scoring.npz"):
        if prior.digest(ORIGINAL / filename) != memo["prior_inputs"][filename]:
            raise ValueError(f"Archived input changed: {filename}")
    idx, _, targets, _, _, scoring, _, _, _, names, classes = prior.load_inputs()
    rows = idx.loc[scoring, ["ROI", "day_group", "class"]].copy()
    manifest = pd.read_csv(ORIGINAL / "manifest.csv")
    fit = np.flatnonzero(idx.ROI.isin(manifest.loc[manifest.role.eq("fit"), "ROI"]))
    fit_days = idx.day_group.iloc[fit]
    if ((len(fit), len(rows), rows.day_group.nunique(), len(classes)) != (16852, 7790, 9, 15)
            or set(fit_days) & set(rows.day_group)
            or not manifest.groupby("day_group").role.nunique().eq(1).all()
            or set(rows["class"]) != set(classes)
            or set(idx["class"].iloc[fit]) != set(classes)):
        raise ValueError("Selected fitting and scoring roles changed")
    np.testing.assert_array_equal(rows.ROI, manifest.loc[manifest.role.eq("scoring"), "ROI"])
    symmetry = RUNS / "026_concept_capacity/symmetry_cues.npz"
    if prior.digest(symmetry) != memo["symmetry_cache_sha256"]:
        raise ValueError("Source symmetry measurements changed")
    with np.load(symmetry, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["ROI"], idx.ROI)
        measured = np.column_stack((targets, saved["cues"]))
    schema = archive_cfg["schema"]
    if schema[:19] != list(names) or len(schema) != 23 or schema.count(GRAY) != 1:
        raise ValueError("Classifier schema changed")
    paths = [symmetry, ORIGINAL / "config.json", ORIGINAL / "manifest.csv",
             ORIGINAL / "matched_ebm.joblib", REPLAY / "config.json", REPLAY / "verification.json"]
    for mode in MODES:
        paths.extend([raw_path(mode), REPLAY / f"{mode}_values.npz", REPLAY / f"{mode}_predictions.csv"])
    config = {
        "code_sha256": prior.digest(Path(__file__)),
        "files": {p.relative_to(RUNS).as_posix(): prior.digest(p) for p in paths},
        "schema": schema, "gray_field": GRAY,
        "fit": len(fit), "score": len(rows), "station_days": rows.day_group.nunique(),
        "arms": list(ARMS), "modes": list(MODES), "interaction_count": 3,
        "bootstrap_seed": 42, "bootstrap_draws": 2000, "tolerance": TOLERANCE,
        "noise_threshold": archive_cfg["noise_threshold"], "sealed_tests_accessed": False,
    }
    file = OUT / "config.json"
    if file.exists() and json.loads(file.read_text()) != config:
        raise ValueError("Frozen comparison inputs changed")
    prior.write_json(file, config)
    return rows, classes, schema, measured[fit], idx["class"].iloc[fit].to_numpy()


def main(verify):
    prior = older_pipeline()
    rows, classes, schema, measured, fitting_labels = preflight(prior)
    keep = [i for i, name in enumerate(schema) if name != GRAY]
    original = joblib.load(ORIGINAL / "matched_ebm.joblib")
    if list(original.feature_names_in_) != schema:
        raise ValueError("Unexpected frozen EBM schema")
    heads = []
    for name, cols in (("gray", list(range(23))), ("no_gray", keep)):
        checkpoint = OUT / f"{name}_ebm.joblib"
        keys = [schema[i] for i in cols]
        if checkpoint.exists():
            head = joblib.load(checkpoint)
        elif verify:
            raise ValueError(f"Missing saved EBM: {checkpoint}")
        else:
            head = prior.fit_extended(original, measured[:, cols], fitting_labels, keys, 3)
            temporary = checkpoint.with_suffix(".tmp")
            joblib.dump(head, temporary)
            temporary.replace(checkpoint)
        if list(head.feature_names_in_) != keys:
            raise ValueError("Refitted EBM feature schema mismatch")
        heads.append(head)
    print("Two matched fit-only EBM heads ready", flush=True)
    truth = rows["class"].to_numpy()
    report = {}
    for mode in MODES:
        filtered, raw, flagged = collect_inputs(prior, rows, mode)
        reference = pd.read_csv(REPLAY / f"{mode}_predictions.csv")
        np.testing.assert_array_equal(reference.ROI, rows.ROI)
        np.testing.assert_array_equal(original.predict(filtered), reference.archive)
        pred = dict(zip(ARMS, (heads[0].predict(filtered), heads[0].predict(raw),
                               heads[1].predict(filtered[:, keep]), heads[1].predict(raw[:, keep])), strict=True))
        scores = {arm: prior.metrics(truth, prediction, classes) for arm, prediction in pred.items()}
        contrasts = factorial_effects({arm: result["macro_f1"] for arm, result in scores.items()})
        intervals = confidence_intervals(pred, rows, classes)
        gray_effect = "remove_gray_filtered"
        report[mode] = {
            "scores": scores, "contrasts": contrasts, "paired_95": intervals,
            "filter_changed_crops": int(np.any(filtered[:, 16:19] != raw[:, 16:19], axis=1).sum()),
            "filter_flagged_crops": flagged,
            "gray_filtered_matches_archive": bool(np.array_equal(pred["gray_filtered"], reference.archive)),
            "remove_gray_with_filter_within_tolerance": contrasts[gray_effect] >= -TOLERANCE,
            "remove_gray_with_filter_ci_supports_tolerance": intervals[gray_effect][0] >= -TOLERANCE,
        }
        if verify:
            saved = pd.read_csv(OUT / f"{mode}_predictions.csv")
            np.testing.assert_array_equal(saved.ROI, rows.ROI)
            np.testing.assert_array_equal(saved["class"], truth)
            for key in pred:
                np.testing.assert_array_equal(pred[key], saved[key])
        else:
            rows.assign(**pred).to_csv(OUT / f"{mode}_predictions.csv", index=False)
        print(mode, {arm: round(result["macro_f1"], 5) for arm, result in scores.items()}, flush=True)
    result = {"conditions": report, "sealed_tests_accessed": False}
    if verify:
        if result != json.loads((OUT / "metrics.json").read_text()):
            raise ValueError("Stored metrics or paired intervals differ from replay")
        verified = len(rows) * len(MODES) * len(ARMS)
        prior.write_json(OUT / "verification.json", {"replayed_decisions": verified, "conditions": list(MODES)})
        print(f"Replayed {verified:,} decisions and every contrast", flush=True)
    else:
        prior.write_json(OUT / "metrics.json", result)


if __name__ == "__main__":
    main(verify="--verify" in sys.argv)
