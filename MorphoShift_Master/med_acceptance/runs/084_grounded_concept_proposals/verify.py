"""Independently replay box matches with sparse bipartite matching."""

import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from run import METHODS, MODES, OUT, digest, iou, write_json


if __name__ == "__main__":
    config_path = OUT / "config.json"
    config = json.loads(config_path.read_text())
    manifest = pd.read_csv(OUT / "manifest.csv")
    assert digest(OUT / "manifest.csv") == config["scoring_sha256"]
    metrics = json.loads((OUT / "metrics.json").read_text())
    outcome = pd.read_csv(OUT / "per_crop.csv")
    assert len(manifest) == 400 and manifest.ROI.is_unique and len(outcome) == 14400
    actual = outcome.set_index(["ROI", "mode", "method", "budget", "iou"])
    assert actual.index.is_unique
    replayed = 0
    for mode in MODES:
        data = json.loads((OUT / f"{mode}_proposals.json").read_text())
        assert data["config_sha256"] == digest(config_path)
        assert [row["ROI"] for row in data["rows"]] == manifest.ROI.tolist()
        for item, reference_count in zip(data["rows"], manifest["count"], strict=True):
            gold = np.asarray(item["reference"], dtype=float).reshape(-1, 4)
            assert len(gold) == reference_count
            for method in METHODS:
                proposed = np.asarray(item[method], dtype=float).reshape(-1, 4)
                assert len(proposed) <= 8 and np.isfinite(proposed).all()
                for budget in (2, 8):
                    pairs = iou(gold, proposed[:budget])
                    for threshold in (.30, .50):
                        qualifying = csr_matrix(pairs >= threshold)
                        matched = (maximum_bipartite_matching(qualifying) >= 0).sum()
                        row = actual.loc[(item["ROI"], mode, method, budget, threshold)]
                        assert row["matched"] == matched and row["proposed"] == len(proposed[:budget])
                        replayed += 1
    for record in metrics["records"]:
        group = outcome.loc[
            outcome["mode"].eq(record["mode"]) & outcome.method.eq(record["method"])
            & outcome.budget.eq(record["budget"]) & outcome.iou.eq(record["iou"])
        ]
        assert len(group) == 400
        totals = group.groupby("genus")[["matched", "count"]].sum()
        np.testing.assert_allclose((totals.matched / totals["count"]).mean(), record["macro_genus_recall"])
        np.testing.assert_allclose((group.proposed - group.matched).mean(), record["unmatched_per_crop"])
    write_json(OUT / "verification.json", {"replayed_rows": replayed, "metric_groups": len(metrics["records"])})
    print(f"Verified {replayed} paired score rows and {len(metrics['records'])} metric groups.")
