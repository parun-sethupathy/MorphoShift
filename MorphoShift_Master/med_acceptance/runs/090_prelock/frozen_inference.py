"""Run the two frozen MorphoShift candidates on a local image."""

import argparse
import importlib.util
from inspect import unwrap
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
import torchvision
from torchvision.models import Swin_T_Weights

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
LEAD = RUNS / "044_noise_robustness"
CHALLENGER = RUNS / "086_brightness_filter"
GLOSSARY = RUNS / "085_linked_geometry/concept_glossary.json"
GRAY = "texture_average_gray_level"
spec = importlib.util.spec_from_file_location("frozen_blur", RUNS / "049_spatial_adapter/run.py")
blur = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blur)
prior = blur.pilot


def configuration(write):
    original = json.loads((LEAD / "config.json").read_text())
    encoder_weights = prior.encoder.__globals__["WEIGHTS"]
    methods = (prior.encoder, prior.prepare, prior.encode, prior.forecast, prior.project,
               prior.noise_estimate, prior.measure, prior.symmetry, blur.restore, blur.view, prior.shift.perturb)
    paths = {
        GLOSSARY, Path(__file__).resolve(), encoder_weights, LEAD / "config.json",
        LEAD / "matched_ebm.joblib", CHALLENGER / "no_gray_ebm.joblib",
        *(LEAD / f"noise_seed{seed}.pt" for seed in prior.SEEDS),
        *(Path(unwrap(method).__code__.co_filename).resolve() for method in methods),
    }
    root = RUNS.parents[1]
    config = {
        "files": {p.relative_to(root).as_posix(): prior.digest(p) for p in sorted(paths)},
        "schema": original["schema"], "noise_threshold": original["noise_threshold"],
        "smooth_radius_px": .6, "torch": torch.__version__, "torchvision": torchvision.__version__,
        "lead": "run 044 with gray level and conditional preprocessing",
        "challenger": "run 086 without gray level and with conditional preprocessing",
        "reserved_tests_accessed": False,
    }
    file = OUT / "bundle.json"
    if file.exists() and json.loads(file.read_text()) != config:
        raise ValueError("Frozen bundle does not match local inputs")
    if write:
        prior.write_json(file, config)
    return config


class FrozenPipeline:
    def __init__(self, config):
        self.config = config
        self.schema = config["schema"]
        self.keep = [i for i, name in enumerate(self.schema) if name != GRAY]
        self.ensemble = [blur.restore(LEAD / f"noise_seed{seed}.pt", 386, 16) for seed in prior.SEEDS]
        self.net = prior.encoder().features[:6].eval()
        self.transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
        self.smoother = ImageFilter.GaussianBlur(config["smooth_radius_px"])
        self.models = {"lead": joblib.load(LEAD / "matched_ebm.joblib"),
                       "challenger": joblib.load(CHALLENGER / "no_gray_ebm.joblib")}
        if (list(self.models["lead"].feature_names_in_) != self.schema or
                list(self.models["challenger"].feature_names_in_) != [self.schema[i] for i in self.keep]):
            raise ValueError("Frozen named-input schemas differ")

    def measure(self, images):
        x = prior.encode(images, self.net, self.transform)
        direct, flags = [], []
        for image in images:
            use = prior.noise_estimate(image) > self.config["noise_threshold"]
            flags.append(use)
            tile_source = image.filter(self.smoother) if use else image
            direct.append(np.r_[prior.measure(tile_source).image_values, prior.symmetry(image)])
        return prior.forecast(self.ensemble, x, np.asarray(direct)), np.asarray(flags)

    def matrix(self, vec, arm):
        return vec if arm == "lead" else vec[:, self.keep]

    def demonstrate(self, im, arm):
        vec, filtered = self.measure([im])
        matrix = self.matrix(vec, arm)
        model = self.models[arm]
        chosen = str(model.predict(matrix)[0])
        scores = model.decision_function(matrix)[0]
        terms = model.eval_terms(matrix)[0]
        np.testing.assert_allclose(scores, model.intercept_ + terms.sum(axis=0), atol=1e-10, rtol=0)
        class_id = list(model.classes_).index(chosen)
        display = []
        for value, field in zip(vec[0], json.loads(GLOSSARY.read_text(encoding="utf-8")), strict=True):
            native = np.expm1(value) if field["model_transform"] == "log1p" else value
            display.append({**field, "value": float(native), "class_input": field["id"] in model.feature_names_in_})
        return {"arm": arm, "class": chosen, "noise_filter_applied": bool(filtered[0]), "concepts": display,
                "score": float(scores[class_id]), "bias": float(model.intercept_[class_id]),
                "contributions": {name: float(value) for name, value in zip(model.term_names_, terms[:, class_id], strict=True)}}


def verify(pipe):
    manifest = pd.read_csv(RUNS / "083_backbone_challengers/manifest.csv").query("pilot_role == 'scoring'")
    chosen = manifest.groupby("class", sort=False).head(3)
    if len(chosen) != 45:
        raise ValueError("Missing source scoring smoke-test crops")
    summary = {}
    with ZipFile(prior.SOURCE) as archive:
        for mode in ("clean", "noise03"):
            vectors, flags = [], []
            for start in range(0, len(chosen), 8):
                images = []
                for row in chosen.iloc[start:start + 8].itertuples(index=False):
                    with archive.open(row.archive_path) as stream, Image.open(stream) as image:
                        images.append(blur.view(image.convert("L"), row.ROI, mode))
                vec, gated = pipe.measure(images)
                vectors.append(vec)
                flags.append(gated)
            vec = np.concatenate(vectors)
            with np.load(RUNS / "085_linked_geometry" / f"{mode}_values.npz", allow_pickle=False) as saved:
                lookup = pd.Index(saved["ROI"]).get_indexer(chosen.ROI)
                if np.any(lookup < 0):
                    raise ValueError("Smoke-test rows are outside the frozen scoring sample")
                expected = saved["archive"][lookup]
            conditions = pd.read_csv(CHALLENGER / f"{mode}_predictions.csv").set_index("ROI").loc[chosen.ROI]
            for arm, key in (("lead", "gray_filtered"), ("challenger", "no_gray_filtered")):
                matrix = pipe.matrix(vec, arm)
                predicted = pipe.models[arm].predict(matrix)
                np.testing.assert_array_equal(predicted, conditions[key])
                score = pipe.models[arm].decision_function(matrix)
                terms = pipe.models[arm].eval_terms(matrix)
                np.testing.assert_allclose(score, terms.sum(axis=1) + pipe.models[arm].intercept_, atol=1e-10, rtol=0)
            summary[mode] = {"crops": len(chosen), "max_abs_value_difference": float(np.max(np.abs(vec - expected))),
                             "filter_applied": int(np.concatenate(flags).sum()), "matched_class_decisions": 2 * len(chosen)}
    prior.write_json(OUT / "verification.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--image", type=Path)
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--arm", choices=("lead", "challenger"), default="lead")
    args = parser.parse_args()
    pipe = FrozenPipeline(configuration(args.verify))
    if args.verify:
        verify(pipe)
    else:
        with Image.open(args.image) as image:
            result = pipe.demonstrate(image.convert("L"), args.arm)
        print(json.dumps(result, indent=2, allow_nan=False))
