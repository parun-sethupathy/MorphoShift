"""Replay the saved entropy and rotation classifier inputs."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from stability import CONTOUR, E, OUT, STUDY, cached_entropy, lock_inputs, prior, study


def main():
    fits, rows, _, schema, classes, stamp = lock_inputs()
    keep = [i for i, name in enumerate(schema) if name != study.GRAY]
    current = joblib.load(STUDY / "no_gray_ebm.joblib")
    alternative = joblib.load(OUT / "entropy_ebm.joblib")
    _, entropy, _ = cached_entropy(fits, rows, stamp)
    checks = 0
    measured = json.loads((OUT / "entropy_metrics.json").read_text())["conditions"]
    for i, mode in enumerate(study.MODES):
        prior_values, _, _ = study.collect_inputs(prior, rows, mode)
        baseline = current.predict(prior_values[:, keep])
        prior_values[:, schema.index(E)] = entropy[:, i]
        candidate = alternative.predict(prior_values[:, keep])
        checks += compare(rows.ROI, mode, "entropy", measured[mode], current=baseline, candidate=candidate)
    measured = json.loads((OUT / "rotation_metrics.json").read_text())["conditions"]
    with np.load(OUT / "quarter_turn_inputs.npz", allow_pickle=False) as saved:
        assert saved["stamp"].item() == stamp
        slots = [schema.index(name) for name in CONTOUR]
        for mode, key in (("clean", "original"), ("rotated90", "quarter")):
            matrix = saved[key]
            baseline = current.predict(matrix[:, keep])
            matrix[:, slots] = saved["ensemble"]
            candidate = current.predict(matrix[:, keep])
            checks += compare(saved["ROI"], mode, "rotation", measured[mode], single=baseline, average=candidate)
    prior.write_json(OUT / "verification.json", {"replayed_decisions": checks})
    print(f"Replayed {checks:,} classifier decisions")


def compare(rois, mode, arm, scores, **predictions):
    table = pd.read_csv(OUT / f"{arm}_{mode}_predictions.csv")
    np.testing.assert_array_equal(rois, table.ROI)
    for key, pred in predictions.items():
        np.testing.assert_array_equal(pred, table[key])
        f1 = f1_score(table["class"], pred, average="macro")
        np.testing.assert_allclose(f1, scores[key]["macro_f1"], atol=1e-12, rtol=0)
    return len(table) * len(predictions)


if __name__ == "__main__":
    main()
