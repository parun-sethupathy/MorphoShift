"""Check the ellipse and replay the frozen classifier boundary."""

import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

from concepts import BRIGHTNESS, CLASS_IDS, IDS, PAIR, classifier_vector, edit_ratio, glossary, paired_slots

OUT = Path(__file__).resolve().parent


class GeometryTests(unittest.TestCase):
    def test_circle_and_ellipse(self):
        np.testing.assert_allclose(paired_slots(10, 1), [np.log(11), 0])
        np.testing.assert_allclose(paired_slots(10, .6), [np.log(7), .8])
        self.assertTrue(np.isfinite(paired_slots(10, np.nextafter(1., 0.))).all())

    def test_invalid_axis_and_ratio(self):
        for major, ratio in ((0, .5), (-2, .5), (np.inf, .5), (2, 0), (2, 1.001), (2, np.nan)):
            with self.subTest(major=major, ratio=ratio), self.assertRaises(ValueError):
                paired_slots(major, ratio)

    def test_stable_ids_and_edit(self):
        self.assertEqual(tuple(field["id"] for field in glossary()), IDS)
        self.assertEqual(len(set(IDS)), 23)
        self.assertNotIn(BRIGHTNESS, CLASS_IDS)
        initial = dict.fromkeys(CLASS_IDS, 0.)
        changed = edit_ratio(initial, 10, .6)
        self.assertEqual({name for name in initial if initial[name] != changed[name]}, set(PAIR))
        np.testing.assert_allclose([changed[name] for name in PAIR], [np.log(7), .8])
        with self.assertRaises(ValueError):
            classifier_vector({**changed, BRIGHTNESS: .5})


def replay():
    import joblib
    import pandas as pd
    from sklearn.metrics import f1_score

    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    for filename, digest in (("pilot.py", "runner_sha256"), ("concepts.py", "concepts_sha256")):
        assert hashlib.sha256((OUT / filename).read_bytes()).hexdigest() == config[digest]
    results = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    exposure = json.loads((OUT / "exposure_rotation.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(OUT / "manifest.csv")
    exposure_rows = pd.read_csv(OUT / "exposure_manifest.csv")
    scoring_ids = manifest.loc[manifest.role.eq("scoring"), "ROI"]
    assert manifest.groupby("day_group").role.nunique().max() == 1
    assert len(exposure_rows) == exposure["rows"]
    assert set(exposure_rows.ROI) <= set(scoring_ids)
    assert set(exposure["conditions"]) == {"darker", "brighter", "rotate90"}
    old = joblib.load(OUT.parent / "044_noise_robustness/matched_ebm.joblib")
    new = joblib.load(OUT / "measured_ebm.joblib")
    assert tuple(old.feature_names_in_) == IDS and tuple(new.feature_names_in_) == CLASS_IDS
    pair = [CLASS_IDS.index(field) for field in PAIR]
    other = [i for i in range(len(CLASS_IDS)) if i not in pair]
    replays = 0
    for mode in config["conditions"]:
        rows = pd.read_csv(OUT / f"{mode}_predictions.csv")
        np.testing.assert_array_equal(scoring_ids, rows.ROI)
        truth = rows["class"].to_numpy()
        reference = results["conditions"][mode]
        with np.load(OUT / f"{mode}_values.npz", allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["ROI"], rows.ROI)
            np.testing.assert_array_equal(stored["independent"][:, other], stored["linked"][:, other])
            np.testing.assert_array_equal(stored["linked"][:, pair], paired_slots(stored["major"], stored["ratio"]))
            np.testing.assert_array_equal(old.predict(stored["archive"]), rows.archive)
            np.testing.assert_allclose(f1_score(truth, rows.archive, average="macro"), reference["archive"]["macro_f1"])
            replays += len(rows)
            logits = []
            for name in ("independent", "linked"):
                values = stored[name]
                pred = new.predict(values)
                np.testing.assert_array_equal(pred, rows[name])
                np.testing.assert_allclose(f1_score(truth, pred, average="macro"), reference[name]["macro_f1"])
                error = (np.abs(values[:, pair] - stored["measured_pair"]) / stored["fit_pair_iqr"]).mean()
                np.testing.assert_allclose(error, reference[name]["pair_error"])
                values[:, pair] = stored["measured_pair"]
                logits.append(new.decision_function(values))
                edited = new.predict(values)
                np.testing.assert_array_equal(edited, rows[f"{name}_edited"])
                assert ((pred != truth) & (edited == truth)).sum() == reference[name]["fix"]
                assert ((pred == truth) & (edited != truth)).sum() == reference[name]["break"]
                replays += 2 * len(rows)
            np.testing.assert_array_equal(*logits)
    summary = {"checked_class_decisions": replays, "exposure_rows": len(exposure_rows),
               "verified_conditions": config["conditions"], "advance": results["advance"]}
    (OUT / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GeometryTests)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    if "--unit-only" not in sys.argv:
        replay()
