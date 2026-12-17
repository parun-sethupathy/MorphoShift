"""Replay named-concept replacements and isolate the repetition slot."""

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
spec = importlib.util.spec_from_file_location("gray_study_089", STUDY / "study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
GROUPS = {
    "eccentricity": ["Eccentricity"],
    "ellipse_pair": ["Eccentricity", "MinorAxisLength"],
    "texture_entropy": ["texture_entropy"],
    "contour_pair": ["mirror_asymmetry_over_span", "half_turn_asymmetry_over_span"],
    "repetition": ["grid_repetition_strength"],
}


def main(verify):
    prior = study.older_pipeline()
    cfg = json.loads((STUDY / "config.json").read_text())
    for key, value in cfg["files"].items():
        if prior.digest(RUNS / key) != value:
            raise ValueError(f"Source input changed: {key}")
    idx, _, targets, _, _, scoring, _, _, _, _, classes = prior.load_inputs()
    manifest = pd.read_csv(study.ORIGINAL / "manifest.csv")
    fit = idx.ROI.isin(manifest.loc[manifest.role.eq("fit"), "ROI"]).to_numpy()
    rows = idx.loc[scoring]
    if (fit.sum(), len(rows), rows.day_group.nunique()) != (16852, 7790, 9):
        raise ValueError("Source split changed")
    if set(idx.loc[fit, "day_group"]) & set(rows.day_group):
        raise ValueError("Source station-day overlap")
    np.testing.assert_array_equal(rows.ROI, manifest.loc[manifest.role.eq("scoring"), "ROI"])
    with np.load(RUNS / "026_concept_capacity/symmetry_cues.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["ROI"], idx.ROI)
        values = np.column_stack((targets, saved["cues"]))
    schema = cfg["schema"]
    GRAY, REPETITION = study.GRAY, "grid_repetition_strength"
    kept = {"archive": list(range(23)), "no_gray": [i for i,n in enumerate(schema) if n != GRAY]}
    without_rep = [i for i in kept["no_gray"] if schema[i] != REPETITION]
    original_paths = {"archive": study.ORIGINAL / "matched_ebm.joblib", "no_gray": STUDY / "no_gray_ebm.joblib"}
    paths = [*original_paths.values(), STUDY / "config.json", STUDY / "verification.json",
             *(STUDY / f"{mode}_predictions.csv" for mode in study.MODES)]
    lock = {"code_sha256": prior.digest(Path(__file__)), "inputs": {
        p.relative_to(RUNS).as_posix(): prior.digest(p) for p in paths
    }, "groups": GROUPS, "fit": int(fit.sum()), "score": len(rows), "sealed_tests_accessed": False}
    path = OUT / "config.json"
    if path.exists() and lock != json.loads(path.read_text()):
        raise ValueError("Frozen edit inputs changed")
    prior.write_json(path, lock)
    heads = {name: joblib.load(p) for name, p in original_paths.items()}
    for name, head in heads.items():
        if list(head.feature_names_in_) != [schema[i] for i in kept[name]]:
            raise ValueError(f"Unexpected classifier schema for {name}")
    checkpoint = OUT / "no_repetition_ebm.joblib"
    if checkpoint.exists():
        removed = joblib.load(checkpoint)
    elif verify:
        raise ValueError("Missing saved repetition ablation")
    else:
        removed = prior.fit_extended(heads["no_gray"], values[fit][:, without_rep], idx.loc[fit, "class"].to_numpy(),
                                     [schema[i] for i in without_rep], 3)
        temporary = checkpoint.with_suffix(".tmp")
        joblib.dump(removed, temporary)
        temporary.replace(checkpoint)
    if list(removed.feature_names_in_) != [schema[i] for i in without_rep]:
        raise ValueError("Unexpected repetition-ablation schema")
    _, raw_clean, _ = study.collect_inputs(prior, rows, "clean")
    gold = np.column_stack((values[scoring, :16], raw_clean[:, 16:]))
    edit_slots = {key: [schema.index(s) for s in fields] for key, fields in GROUPS.items()}
    edit_slots["all_pixel_values"] = list(range(16, 23))
    truth, days = rows["class"].to_numpy(), rows.day_group.to_numpy()
    detail, summaries = {}, []
    for mode in study.MODES:
        shared, _, _ = study.collect_inputs(prior, rows, mode)
        reference = pd.read_csv(STUDY / f"{mode}_predictions.csv")
        np.testing.assert_array_equal(reference.ROI, rows.ROI)
        columns = {}
        results = {}
        for name, head in heads.items():
            mask = kept[name]
            base = head.predict(shared[:, mask])
            reference_name = "gray_filtered" if name == "archive" else "no_gray_filtered"
            np.testing.assert_array_equal(base, reference[reference_name])
            columns[name] = base
            base_score = prior.metrics(truth, base, classes)["macro_f1"]
            original_correct = base == truth
            results[name] = {"macro_f1": base_score, "edits": {}}
            for label, slots in edit_slots.items():
                vector = shared.copy()
                vector[:, slots] = gold[:, slots]
                edited = head.predict(vector[:, mask])
                fixed = ~original_correct & (edited == truth)
                broken = original_correct & (edited != truth)
                edited_f1 = prior.metrics(truth, edited, classes)["macro_f1"]
                columns[f"{name}_{label}"] = edited
                results[name]["edits"][label] = {
                    "edited_macro_f1": edited_f1, "gain": edited_f1 - base_score,
                    "paired_95": prior.interval(truth, base, edited, days, classes),
                    "fixed": int(fixed.sum()), "broken": int(broken.sum()),
                    "changed_input_rows": int(np.any(shared[:, slots] != vector[:, slots], axis=1).sum()),
                }
                grouped = rows[["class", "day_group"]].assign(fixed=fixed, broken=broken).groupby(
                    ["class", "day_group"], as_index=False)[["fixed", "broken"]].sum()
                summaries.append(grouped.assign(mode=mode, arm=name, edit=label))
        pred = removed.predict(shared[:, without_rep])
        columns["no_repetition"] = pred
        f1 = prior.metrics(truth, pred, classes)["macro_f1"]
        results["drop_repetition"] = {"macro_f1": f1, "gain": f1 - results["no_gray"]["macro_f1"],
                                      "paired_95": prior.interval(truth, columns["no_gray"], pred, days, classes)}
        out = OUT / f"{mode}_predictions.csv"
        if verify:
            recorded = pd.read_csv(out)
            np.testing.assert_array_equal(recorded.ROI, rows.ROI)
            for key, value in columns.items():
                np.testing.assert_array_equal(recorded[key], value)
        else:
            rows[["ROI", "class", "day_group"]].assign(**columns).to_csv(out, index=False)
        detail[mode] = results
        print(mode, "repetition removal delta", round(results["drop_repetition"]["gain"], 5), flush=True)
    drop = {mode: detail[mode]["drop_repetition"] for mode in study.MODES}
    checks = {"motion": drop["motion"]["gain"] >= .01 and drop["motion"]["paired_95"][0] > 0,
              "clean": drop["clean"]["paired_95"][0] >= -.005,
              "noise": drop["noise03"]["paired_95"][0] >= -.005, "defocus": drop["defocus"]["gain"] >= -.005}
    record = {"conditions": detail, "checks": checks, "advance": all(checks.values()), "sealed_tests_accessed": False}
    summary = pd.concat(summaries, ignore_index=True)
    if verify:
        if record != json.loads((OUT / "metrics.json").read_text()):
            raise ValueError("Stored intervention results differ")
        pd.testing.assert_frame_equal(summary, pd.read_csv(OUT / "class_day_counts.csv"))
        decisions = len(rows) * len(study.MODES) * len(columns)
        prior.write_json(OUT / "verification.json", {"replayed_decisions": decisions})
        print(f"Replayed {decisions:,} decisions and class-day counts", flush=True)
    else:
        summary.to_csv(OUT / "class_day_counts.csv", index=False)
        prior.write_json(OUT / "metrics.json", record)


if __name__ == "__main__":
    main("--verify" in sys.argv)
