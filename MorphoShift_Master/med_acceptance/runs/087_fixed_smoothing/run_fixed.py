"""Check a fixed Gaussian smoother with the run 086 no-gray EBM."""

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

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
STUDY = RUNS / "086_brightness_filter"
spec = importlib.util.spec_from_file_location("gray_study", STUDY / "study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
prior = study.older_pipeline()
spec = importlib.util.spec_from_file_location("original_blur", study.BLUR / "run.py")
blur = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blur)


def inputs():
    config = json.loads((STUDY / "config.json").read_text())
    for path, digest in config["files"].items():
        if prior.digest(RUNS / path) != digest:
            raise ValueError(f"Earlier study input changed: {path}")
    if prior.digest(prior.SOURCE, "md5") != "545596d0ec137e70b44cdddf5d28bec5":
        raise ValueError("Source archive hash changed")
    prior_rows = pd.read_csv(STUDY / "clean_predictions.csv")[["ROI", "day_group", "class"]]
    index = pd.read_csv(RUNS / "008_image_pilot/feature_index.csv", usecols=["ROI", "archive_path"])
    rows = prior_rows.merge(index, on="ROI", validate="one_to_one", how="left")
    if len(rows) != 7790 or rows.day_group.nunique() != 9 or rows.archive_path.isna().any():
        raise ValueError("Unexpected ROI list")
    paths = [STUDY / "config.json", STUDY / "no_gray_ebm.joblib", *(
        STUDY / f"{mode}_predictions.csv" for mode in study.MODES
    )]
    lock = {"code_sha256": prior.digest(Path(__file__)), "smoothing_radius_px": .6,
            "inputs_sha256": {p.name: prior.digest(p) for p in paths}, "scoring_rows": 7790,
            "tolerance": .005, "sealed_tests_accessed": False}
    path = OUT / "config.json"
    if path.exists() and json.loads(path.read_text()) != lock:
        raise ValueError("Frozen run 087 inputs changed")
    prior.write_json(path, lock)
    return rows, config["schema"], prior.digest(path)


def smooth_grid(rows, mode):
    smoother = ImageFilter.GaussianBlur(.6)
    values = []
    with ZipFile(prior.SOURCE) as archive:
        for index, row in enumerate(rows.itertuples(index=False), 1):
            with archive.open(row.archive_path) as stream, Image.open(stream) as img:
                view = blur.view(img.convert("L"), row.ROI, mode)
                values.append(prior.measure(view.filter(smoother)).image_values)
            if index % 2048 == 0:
                print(mode, index, "/", len(rows), flush=True)
    return np.asarray(values)


def fixed_grid(rows, mode, stamp, conditional, flagged, verify):
    if mode == "noise03":
        if flagged != len(rows):
            raise ValueError("Conditional filter was not active on every noisy crop")
        np.testing.assert_array_equal(smooth_grid(rows.iloc[:32], mode), conditional[:32])
        return conditional
    path = OUT / f"{mode}_grid.npz"
    if not path.exists():
        if verify:
            raise ValueError(f"Missing cached grid for {mode}")
        values = smooth_grid(rows, mode)
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, ROI=rows.ROI.to_numpy(dtype="U"), grid=values, stamp=stamp)
        path.with_suffix(".tmp").replace(path)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["ROI"], rows.ROI)
        if saved["stamp"].item() != stamp:
            raise ValueError("Grid cache input hash changed")
        return saved["grid"]


def main(verify):
    if shutil.disk_usage(OUT).free < 10 * 2**30:
        raise RuntimeError("C: below 10 GiB free")
    rows, schema, stamp = inputs()
    keep = [i for i, name in enumerate(schema) if name != study.GRAY]
    head = joblib.load(STUDY / "no_gray_ebm.joblib")
    if list(head.feature_names_in_) != [schema[i] for i in keep]:
        raise ValueError("Unexpected fitted classifier schema")
    classes = sorted(rows["class"].unique())
    truth = rows["class"].to_numpy()
    details = {}
    for mode in study.MODES:
        conditional, raw, flagged = study.collect_inputs(prior, rows, mode)
        grid = fixed_grid(rows, mode, stamp, conditional[:, 16:19], flagged, verify)
        if grid.shape != (len(rows), 3) or not np.isfinite(grid).all():
            raise ValueError("Expected three finite grid measurements per crop")
        fixed = raw.copy()
        fixed[:, 16:19] = grid
        result = head.predict(fixed[:, keep])
        previous = pd.read_csv(STUDY / f"{mode}_predictions.csv")
        np.testing.assert_array_equal(previous.ROI, rows.ROI)
        np.testing.assert_array_equal(head.predict(conditional[:, keep]), previous.no_gray_filtered)
        np.testing.assert_array_equal(head.predict(raw[:, keep]), previous.no_gray_raw)
        controls = {"conditional": previous.no_gray_filtered.to_numpy(), "raw": previous.no_gray_raw.to_numpy()}
        scores = {key: prior.metrics(truth, pred, classes) for key, pred in {**controls, "fixed": result}.items()}
        delta = scores["fixed"]["macro_f1"] - scores["conditional"]["macro_f1"]
        interval = prior.interval(truth, controls["conditional"], result, rows.day_group.to_numpy(), classes)
        details[mode] = {"scores": scores, "gain_vs_conditional": delta, "paired_95": interval,
                         "rows_different_from_raw": int(np.any(grid != raw[:, 16:19], axis=1).sum()),
                         "gain_vs_raw": scores["fixed"]["macro_f1"] - scores["raw"]["macro_f1"],
                         "pass": (interval[0] if mode in study.MODES[:2] else delta) >= -.005}
        output = OUT / f"{mode}_predictions.csv"
        if verify:
            table = pd.read_csv(output)
            np.testing.assert_array_equal(table.ROI, rows.ROI)
            for key, predicted in {**controls, "fixed": result}.items():
                np.testing.assert_array_equal(table[key], predicted)
        else:
            rows[["ROI", "day_group", "class"]].assign(**controls, fixed=result).to_csv(output, index=False)
        print(mode, round(scores["fixed"]["macro_f1"], 5), "difference", round(delta, 5), flush=True)
    result = {"conditions": details, "advance": all(value["pass"] for value in details.values()),
              "sealed_tests_accessed": False}
    if verify:
        if json.loads((OUT / "metrics.json").read_text()) != result:
            raise ValueError("Verification metrics differ")
        prior.write_json(OUT / "verification.json", {"decisions": len(rows) * 3 * len(study.MODES)})
    else:
        prior.write_json(OUT / "metrics.json", result)


if __name__ == "__main__":
    main("--verify" in sys.argv)
