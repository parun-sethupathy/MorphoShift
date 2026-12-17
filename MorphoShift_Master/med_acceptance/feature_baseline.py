"""Freeze a recording-group split and test five measured concepts on development data."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "runs" / "001_joined_concepts.csv"
OUT = ROOT / "runs" / "003_feature_baseline"
FEATURES = ("Area", "Eccentricity", "Solidity", "numBlobs", "texture_entropy")


def scores(y_true, y_pred, classes):
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": {label: float(f1_score(y_true, y_pred, labels=[label], average="macro", zero_division=0)) for label in classes},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    source_bytes = SOURCE.read_bytes()
    data = pd.read_csv(SOURCE)
    excluded_degenerate = int(((data.Area <= 0) | (data.Solidity <= 0) | (data.numBlobs < 1)).sum())
    data = data[(data.Area > 0) & (data.Solidity > 0) & (data.numBlobs >= 1)].reset_index(drop=True)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    data["fold"] = -1
    for fold, (_, held) in enumerate(splitter.split(data, data["class"], data["session"])):
        data.loc[held, "fold"] = fold
    if data.groupby("session").fold.nunique().max() != 1:
        raise RuntimeError("A recording session crosses folds")
    data["role"] = data.fold.map({0: "reserved_test", 1: "development", 2: "train", 3: "train", 4: "train"})
    # Category selection uses training labels only; no feature values or model scores.
    classes = data.loc[data.role == "train", "class"].value_counts().head(15).index.tolist()
    data = data[data["class"].isin(classes)].copy()
    counts = pd.crosstab(data["class"], data.role).reindex(classes).fillna(0).astype(int)
    if (counts[["train", "development", "reserved_test"]].min().min() < 100):
        raise RuntimeError("Selected classes lack 100 examples in a role")
    data.to_csv(OUT / "split_manifest.csv", index=False)
    train = data.role == "train"
    dev = data.role == "development"
    matrix = np.array(data.loc[:, FEATURES], dtype=np.float64, copy=True)
    matrix[:, 0] = np.log1p(matrix[:, 0])
    matrix[:, 3] = np.log1p(matrix[:, 3])
    X_train, X_dev = matrix[train], matrix[dev]
    y_train = data.loc[train, "class"].to_numpy()
    y_dev = data.loc[dev, "class"].to_numpy()
    class_counts = data.loc[train, "class"].value_counts()
    weights = np.array([len(y_train) / (len(classes) * class_counts[label]) for label in y_train])
    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "balanced_logistic": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)),
        "additive_ebm": ExplainableBoostingClassifier(feature_names=list(FEATURES), interactions=0, outer_bags=1,
                                                      inner_bags=0, max_rounds=200, early_stopping_rounds=20,
                                                      n_jobs=4, random_state=42),
    }
    results = {}
    for name, model in models.items():
        if name == "additive_ebm":
            model.fit(X_train, y_train, sample_weight=weights)
        else:
            model.fit(X_train, y_train)
        results[name] = scores(y_dev, model.predict(X_dev), classes)
        joblib.dump(model, OUT / f"{name}.joblib")
        print(name, results[name]["macro_f1"], flush=True)
    config = {
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "seed": 42, "split": "5-fold stratified by class, grouped by full IFCB recording session; fold 0 reserved, fold 1 development, 2-4 train",
        "class_rule": "Top 15 training-frequency categories, selected before feature scores",
        "concepts": {"V4": list(FEATURES[:4]), "V2": [FEATURES[4]]},
        "transform": "log1p Area and numBlobs; other features unchanged",
        "excluded_degenerate": excluded_degenerate,
        "roles": data.role.value_counts().to_dict(),
        "sessions_by_role": data.groupby("role").session.nunique().to_dict(),
        "class_counts": counts.to_dict(orient="index"),
        "acceptance_gate": "development macro-F1 >= 0.40 for additive EBM and no label leakage in the five inputs; this is a feasibility gate, not a paper benchmark",
        "reserved_test_evaluated": False,
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
