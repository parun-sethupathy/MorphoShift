"""Paired development error analysis for the frozen concept-information gate."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from concept_repair import HERE, OLD_V4, OLD_V2, feature_matrix, join_selected


def main():
    data = join_selected()
    data = data.loc[data.role.eq("development")].reset_index(drop=True)
    frozen = json.loads((HERE / "frozen_concepts.json").read_text(encoding="utf-8"))
    names = [*OLD_V4, *OLD_V2]
    old = joblib.load(HERE / "old11_additive_ebm.joblib")
    new = joblib.load(HERE / "expanded_additive_ebm.joblib")
    truth = data["class"].to_numpy()
    pred_old = old.predict(feature_matrix(data, names))
    pred_new = new.predict(feature_matrix(data, [*names, *frozen["additions"]]))
    labels = sorted(set(truth))
    corrected = int(((pred_old != truth) & (pred_new == truth)).sum())
    broken = int(((pred_old == truth) & (pred_new != truth)).sum())
    groups = data.day_group.to_numpy()
    unique = np.unique(groups)
    group_indices = [np.flatnonzero(groups == group) for group in unique]
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(1000):
        indices = np.concatenate([group_indices[i] for i in rng.integers(0, len(unique), len(unique))])
        delta = f1_score(truth[indices], pred_new[indices], labels=labels, average="macro", zero_division=0)
        delta -= f1_score(truth[indices], pred_old[indices], labels=labels, average="macro", zero_division=0)
        deltas.append(delta)
    pred = data[["ROI", "class", "day_group"]].copy()
    pred["old11_prediction"] = pred_old
    pred["expanded_prediction"] = pred_new
    pred.to_csv(HERE / "development_predictions.csv", index=False)
    per_class = {}
    for label in labels:
        rows = truth == label
        per_class[label] = {"n": int(rows.sum()),
                            "old_recall": float((pred_old[rows] == label).mean()),
                            "expanded_recall": float((pred_new[rows] == label).mean())}
    wrong = pred.loc[pred.expanded_prediction.ne(pred["class"])]
    pairs = (wrong.groupby(["class", "expanded_prediction"]).size().sort_values(ascending=False).head(12))
    report = {"development_rows": len(data), "station_day_groups": len(unique),
              "corrected_by_expansion": corrected, "broken_by_expansion": broken,
              "paired_station_day_bootstrap": {"iterations": len(deltas), "seed": 42,
                                               "macro_f1_delta_95pct_interval": np.quantile(deltas, [.025, .975]).tolist(),
                                               "fraction_delta_positive": float((np.asarray(deltas) > 0).mean())},
              "per_class_recall": per_class,
              "largest_remaining_error_pairs": [
                  {"truth": a, "prediction": b, "count": int(n)} for (a, b), n in pairs.items()],
              "reserved_test_evaluated": False}
    (HERE / "paired_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("station_day_groups", "corrected_by_expansion",
                                               "broken_by_expansion", "paired_station_day_bootstrap")}, indent=2))


if __name__ == "__main__":
    main()
