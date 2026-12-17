"""Display a saved prediction or edit the linked ellipse by ROI."""

import argparse
import json
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import laplace

from concepts import CLASS_IDS, IDS, edit_ratio, glossary, prediction_record
from pilot import MODES, OUT, PRIOR, RUNS, blur, prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi", help="Saved source scoring ROI. Defaults to the first ROI.")
    parser.add_argument("--mode", choices=MODES, default="clean")
    parser.add_argument("--archive", action="store_true", help="Show the original run 044 prediction with display names.")
    parser.add_argument("--ratio", type=float, help="Optional replacement short-to-long axis ratio.")
    args = parser.parse_args()
    if args.archive and args.ratio is not None:
        parser.error("The ratio edit is defined for the linked contender")

    with np.load(OUT / f"{args.mode}_values.npz", allow_pickle=False) as stored:
        rois = pd.Index(stored["ROI"])
        roi = args.roi or rois[0]
        if roi not in rois:
            parser.error("ROI must be in this pilot's saved scoring rows")
        i = rois.get_loc(roi)
        values = dict(zip(CLASS_IDS, stored["linked"][i], strict=True))
        archived = stored["archive"][i]
        ellipse = {"major_px": float(stored["major"][i]),
                   "short_to_long_ratio": float(stored["ratio"][i])}
        brightness_estimate = float(stored["brightness_statistic"][i])
    index = pd.read_csv(RUNS / "008_image_pilot/feature_index.csv", usecols=["ROI", "archive_path"])
    member, = index.loc[index.ROI.eq(roi), "archive_path"]
    with ZipFile(prior.SOURCE) as archive, archive.open(member) as stream, Image.open(stream) as raw:
        image = blur.view(raw.convert("L"), roi, args.mode)
    pixels = np.asarray(image, dtype=np.float32)
    quality = {
        "camera_id": roi.split("_")[1],
        "view": args.mode,
        "raw_average_gray_0_to_255": float(pixels.mean()),
        "ifcb_average_gray_level_estimate": brightness_estimate,
        "image_noise_proxy": float(prior.noise_estimate(image)),
        "image_sharpness_proxy": float(laplace(pixels / 255).var()),
        "sharpness_note": "Edge structure and noise also affect this proxy.",
    }
    if args.archive:
        head = joblib.load(PRIOR / "matched_ebm.joblib")
        if tuple(head.feature_names_in_) != IDS:
            raise ValueError("Unexpected archive schema")
        fields = []
        for field, model_value in zip(glossary(), archived, strict=True):
            display = np.expm1(model_value) if field["model_transform"] == "log1p" else model_value
            fields.append({**field, "model_value": float(model_value), "value": float(display)})
        result = {"ROI": roi, "arm": "archive", "class": str(head.predict(archived[None, :])[0]),
                  "classifier_input_ids": list(IDS), "concepts": fields, "quality": quality}
        print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=True))
        return

    head = joblib.load(OUT / "measured_ebm.joblib")
    result = {"ROI": roi, "original": prediction_record(head, values, quality, ellipse)}
    if args.ratio is not None:
        try:
            updated = edit_ratio(values, ellipse["major_px"], args.ratio)
        except ValueError as error:
            parser.error(str(error))
        result["edited"] = prediction_record(
            head, updated, quality, {**ellipse, "short_to_long_ratio": args.ratio}
        )
    print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=True))


if __name__ == "__main__":
    main()
