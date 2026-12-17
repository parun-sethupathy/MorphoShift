"""Label-blind concept audit, then a frozen full-split information gate."""

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from dataset_path import DATA_ROOT  # noqa: E402
from feature_baseline import scores  # noqa: E402

SPLIT = PROJECT / "runs/007_day_group_baseline/split_manifest.csv"
SAMPLE = PROJECT / "runs/015_spatial_arch1_seed42/sample_manifest.csv"
OLD_CONFIG = PROJECT / "runs/014_oracle_recheck/config.json"
OLD_METRICS = PROJECT / "runs/014_oracle_recheck/metrics.json"
OLD_V4 = ("Area", "Eccentricity", "Solidity", "numBlobs", "FeretDiameter", "MinorAxisLength",
          "Extent", "Area_over_PerimeterSquared")
OLD_V2 = ("texture_entropy", "texture_average_contrast", "texture_average_gray_level")
CANDIDATES = ("mirror_asymmetry_over_span", "half_turn_asymmetry_over_span",
              "quarter_turn_asymmetry_over_span", "gray_level_skew", "estimated_biovolume")
V4 = (*OLD_V4, "Biovolume")
V2 = (*OLD_V2, "Hflip", "H180", "H90", "texture_third_moment")
LOG_FEATURES = ("Area", "numBlobs", "FeretDiameter", "MinorAxisLength", "estimated_biovolume")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_feature_zip(zip_name, csv_name, fields, rois):
    with zipfile.ZipFile(DATA_ROOT / zip_name) as archive:
        with archive.open(csv_name) as handle:
            table = pd.read_csv(handle, usecols=["ROIname", "IFCB_category", *fields])
    table = table[table.ROIname.isin(rois)].copy()
    if table.ROIname.duplicated().any() or len(table) != len(rois):
        raise ValueError(f"Missing or duplicate selected ROI in {zip_name}")
    return table


def join_selected():
    expected = json.loads(OLD_CONFIG.read_text(encoding="utf-8"))["split_sha256"]
    if sha256(SPLIT) != expected:
        raise ValueError("Split hash differs from prior oracle run")
    split = pd.read_csv(SPLIT)
    split = split[split.role.isin(("train", "development"))].copy()
    if split.ROI.duplicated().any() or len(split) != 27385 + 9598:
        raise ValueError("Unexpected train/development ROI coverage")
    rois = set(split.ROI)
    data = split[["ROI", "class", "role", "day_group"]]
    for version, fields in (("V4", V4), ("V2", V2)):
        tab = read_feature_zip(f"Features{version}.zip", f"Features{version}.csv", fields, rois)
        if (data.merge(tab[["ROIname", "IFCB_category"]], left_on="ROI", right_on="ROIname",
                       validate="one_to_one")["class"].to_numpy() !=
                data.merge(tab[["ROIname", "IFCB_category"]], left_on="ROI", right_on="ROIname",
                           validate="one_to_one")["IFCB_category"].to_numpy()).any():
            raise ValueError(f"Category mismatch in {version}")
        data = data.merge(tab.drop(columns="IFCB_category"), left_on="ROI", right_on="ROIname",
                          validate="one_to_one", sort=False).drop(columns="ROIname")
    if len(data) != len(split) or (data.ROI.to_numpy() != split.ROI.to_numpy()).any():
        raise ValueError("Join changed ROI coverage or ordering")
    return add_candidates(data)


def add_candidates(data):
    data = data.copy()
    raw = data.loc[:, [*V4, *V2]].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all() or (data.FeretDiameter <= 0).any():
        raise ValueError("Nonfinite published values or nonpositive Feret denominator")
    data["mirror_asymmetry_over_span"] = data.Hflip / data.FeretDiameter
    data["half_turn_asymmetry_over_span"] = data.H180 / data.FeretDiameter
    data["quarter_turn_asymmetry_over_span"] = data.H90 / data.FeretDiameter
    data["gray_level_skew"] = data.texture_third_moment
    data["estimated_biovolume"] = data.Biovolume
    return data


def feature_matrix(data, names):
    x = data.loc[:, names].to_numpy(dtype=np.float64, copy=True)
    for name in LOG_FEATURES:
        if name in names:
            index = names.index(name)
            if (x[:, index] < 0).any():
                raise ValueError(f"Negative {name} before log1p")
            x[:, index] = np.log1p(x[:, index])
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite model input")
    return x


def audit_candidates(data):
    train = data.role.eq("train")
    source = data.loc[train, [*OLD_V4, *OLD_V2, *CANDIDATES]].copy()
    for name in LOG_FEATURES:
        if (source[name] < 0).any():
            raise ValueError(f"Negative training {name}")
        source[name] = np.log1p(source[name])
    corr = source.corr(method="spearman").abs()
    retained = []
    audit = {}
    for name in CANDIDATES:
        values = source[name].to_numpy(dtype=float)
        refs = [*OLD_V4, *OLD_V2, *retained]
        max_corr = float(corr.loc[name, refs].max())
        iqr = float(np.quantile(values, .75) - np.quantile(values, .25))
        problems = []
        if not np.isfinite(data[name].to_numpy(dtype=float)).all():
            problems.append("nonfinite")
        if (values < 0).any() and name != "gray_level_skew":
            problems.append("negative measurement")
        if iqr <= 0:
            problems.append("zero source-training IQR")
        if max_corr >= .95:
            problems.append("source-training Spearman correlation >= .95")
        audit[name] = {"source_train_quantiles": np.quantile(values, [0, .01, .1, .5, .9, .99, 1]).tolist(),
                       "source_train_iqr": iqr, "max_abs_spearman_to_retained": max_corr,
                       "fraction_raw_above_one": float((data.loc[train, name] > 1).mean()),
                       "problems": problems}
        if not problems:
            retained.append(name)
    return audit, retained


def make_panel(data, candidates):
    sample = pd.read_csv(SAMPLE, usecols=["ROI", "role", "archive_path"])
    source = sample.loc[sample.role.eq("source_train")].merge(data[["ROI", *candidates]], on="ROI",
                                                              validate="one_to_one")
    width, height = 210, 205
    panel = Image.new("RGB", (3 * width, len(candidates) * height), "white")
    draw = ImageDraw.Draw(panel)
    with zipfile.ZipFile(DATA_ROOT / "IFCB_images.zip") as archive:
        for row_idx, name in enumerate(candidates):
            vals = source[name].to_numpy(dtype=float)
            for col_idx, q in enumerate((.01, .5, .99)):
                target = np.quantile(vals, q)
                idx = int(np.argmin(np.abs(vals - target)))
                item = source.iloc[idx]
                with archive.open(item.archive_path) as handle:
                    image = Image.open(handle).convert("RGB")
                    image.thumbnail((190, 160))
                x, y = col_idx * width, row_idx * height
                panel.paste(image, (x + (width - image.width) // 2, y + 5))
                draw.text((x + 5, y + 169), f"{name[:28]} q{int(q*100)}", fill="black")
                draw.text((x + 5, y + 184), f"value={float(item[name]):.3g}", fill="black")
    panel.save(HERE / "source_quantile_panel.png")


def audit():
    if shutil.disk_usage(HERE).free < 10 * 1024 ** 3:
        raise RuntimeError("C: is below the 10 GiB safety floor")
    data = join_selected()
    report, retained = audit_candidates(data)
    make_panel(data, retained)
    config = {"split_sha256": sha256(SPLIT), "sample_sha256": sha256(SAMPLE),
              "source_zip_sha256": {name: sha256(DATA_ROOT / name) for name in ("FeaturesV2.zip", "FeaturesV4.zip")},
              "rows": data.role.value_counts().to_dict(), "candidate_audit": report,
              "proposed_retained": retained, "uses_class_scores": False,
              "reserved_test_evaluated": False}
    (HERE / "candidate_audit.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps({"retained": retained, "rows": config["rows"]}, indent=2), flush=True)


def fit():
    frozen = json.loads((HERE / "frozen_concepts.json").read_text(encoding="utf-8"))
    audited = json.loads((HERE / "candidate_audit.json").read_text(encoding="utf-8"))
    if frozen["split_sha256"] != sha256(SPLIT) or audited["split_sha256"] != sha256(SPLIT):
        raise ValueError("Frozen split hash changed")
    if frozen["additions"] != audited["proposed_retained"] or len(frozen["additions"]) < 3:
        raise ValueError("Frozen concepts differ from the label-blind audit")
    for zip_name, expected in audited["source_zip_sha256"].items():
        if sha256(DATA_ROOT / zip_name) != expected:
            raise ValueError(f"Source feature archive changed: {zip_name}")
    data = join_selected()
    old = [*OLD_V4, *OLD_V2]
    expanded = [*old, *frozen["additions"]]
    train = data.role.eq("train").to_numpy()
    dev = data.role.eq("development").to_numpy()
    classes = data.loc[train, "class"].value_counts().index.tolist()
    y_train, y_dev = data.loc[train, "class"].to_numpy(), data.loc[dev, "class"].to_numpy()
    counts = data.loc[train, "class"].value_counts()
    weights = np.array([len(y_train) / (len(classes) * counts[label]) for label in y_train])
    result = {"config": {"split_sha256": sha256(SPLIT), "additions": frozen["additions"],
                         "train_rows": int(train.sum()), "development_rows": int(dev.sum()),
                         "reserved_test_evaluated": False}, "models": {}}
    for label, names in (("old11", old), ("expanded", expanded)):
        x = feature_matrix(data, names)
        result["models"][label] = {}
        models = {
            "additive_ebm": ExplainableBoostingClassifier(feature_names=names, interactions=0, outer_bags=1,
                                                            inner_bags=0, max_rounds=200, early_stopping_rounds=20,
                                                            n_jobs=4, random_state=42),
            "balanced_logistic": make_pipeline(StandardScaler(), LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=1000, random_state=42))}
        for model_name, model in models.items():
            if model_name == "additive_ebm":
                model.fit(x[train], y_train, sample_weight=weights)
            else:
                model.fit(x[train], y_train)
            metric = scores(y_dev, model.predict(x[dev]), classes)
            result["models"][label][model_name] = metric
            joblib.dump(model, HERE / f"{label}_{model_name}.joblib")
            (HERE / "gate_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(label, model_name, metric["macro_f1"], flush=True)
            if label == "old11" and model_name == "additive_ebm":
                prior = json.loads(OLD_METRICS.read_text(encoding="utf-8"))["additive_ebm"]["macro_f1"]
                if abs(metric["macro_f1"] - prior) > .005:
                    raise RuntimeError(f"Old-11 reproduction mismatch: {metric['macro_f1']} vs {prior}")
    score = result["models"]["expanded"]["additive_ebm"]["macro_f1"]
    result["decision"] = "INFORMATION_GATE_PASS" if score >= .867 else "NO_LOCK_INFORMATION_GATE_FAIL"
    (HERE / "gate_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["decision"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("audit", "fit"))
    args = parser.parse_args()
    {"audit": audit, "fit": fit}[args.stage]()
