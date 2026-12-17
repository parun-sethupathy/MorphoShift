import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from morphoshift import data, folds, io, metrics  # noqa: E402

CLASSES = ["a", "b", "c"]


def toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(CLASSES, n)
    p = np.where(rng.random(n) < .8, y, rng.choice(CLASSES, n))
    p2 = np.where(rng.random(n) < .85, y, rng.choice(CLASSES, n))
    days = rng.integers(0, 20, n).astype(str)
    return y, p, p2, days


class MetricTests(unittest.TestCase):
    def test_against_sklearn(self):
        y, p, _, _ = toy()
        self.assertAlmostEqual(metrics.macro_f1(y, p, CLASSES), 100 * f1_score(y, p, labels=CLASSES, average="macro"))
        np.testing.assert_allclose(metrics.per_class_f1(y, p, CLASSES),
                                   100 * f1_score(y, p, labels=CLASSES, average=None))
        self.assertAlmostEqual(metrics.accuracy(y, p), 100 * accuracy_score(y, p))

    def test_class_never_predicted(self):
        y = np.array(["a", "b", "c", "c"])
        p = np.array(["a", "a", "c", "c"])
        self.assertAlmostEqual(metrics.macro_f1(y, p, CLASSES), 100 * f1_score(y, p, labels=CLASSES, average="macro",
                                                                               zero_division=0))

    def test_ece(self):
        probs = np.array([[.9, .1], [.6, .4], [.2, .8], [.5, .5]])
        yi = np.array([0, 1, 1, 0])
        # bins (15): conf .9 hit, .6 miss, .8 hit, .5 hit
        want = (abs(1 - .9) + abs(0 - .6) + abs(1 - .8) + abs(1 - .5)) / 4
        self.assertAlmostEqual(metrics.ece(probs, yi), want)

    def test_bootstrap_deterministic_and_consistent(self):
        y, p, p2, days = toy()
        a = metrics.paired_bootstrap(y, p, p2, days, CLASSES, n_boot=300)
        b = metrics.paired_bootstrap(y, p, p2, days, CLASSES, n_boot=300)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["diff_pp"], metrics.macro_f1(y, p2, CLASSES) - metrics.macro_f1(y, p, CLASSES))
        self.assertLess(a["lo"], a["hi"])
        self.assertNotEqual(a["lo"], metrics.paired_bootstrap(y, p, p2, days, CLASSES, n_boot=300, seed=1)["lo"])

    def test_bootstrap_matches_naive_resample(self):
        y, p, p2, days = toy(300)
        ud = np.unique(days)
        rng = np.random.default_rng(42)
        naive = []
        for _ in range(50):
            pick = rng.integers(0, len(ud), len(ud))
            rows = np.concatenate([np.flatnonzero(days == ud[i]) for i in pick])
            naive.append(metrics.macro_f1(y[rows], p2[rows], CLASSES) - metrics.macro_f1(y[rows], p[rows], CLASSES))
        r = metrics.paired_bootstrap(y, p, p2, days, CLASSES, n_boot=50)
        self.assertAlmostEqual(r["lo"], float(np.percentile(naive, 2.5)), places=6)
        self.assertAlmostEqual(r["hi"], float(np.percentile(naive, 97.5)), places=6)

    def test_fixes_breaks(self):
        y = np.array(list("aabb"))
        self.assertEqual(metrics.fixes_breaks(y, np.array(list("abab")), np.array(list("aabb"))), (2, 0))
        self.assertEqual(metrics.fixes_breaks(y, np.array(list("aabb")), np.array(list("abbb"))), (0, 1))


class GuardTests(unittest.TestCase):
    def split(self):
        return pd.DataFrame({"ROI": ["r1", "r2", "r3", "r4"], "class": list("abab"),
                             "day_group": ["d1", "d1", "d2", "d3"],
                             "role": ["train", "development", "train", "reserved_test"]})

    def test_reserved_set_and_guard(self):
        res = data.reserved_rois(self.split())
        self.assertEqual(res, {"r4"})
        data.assert_no_reserved(["r1", "r2"], res)
        with self.assertRaises(data.ReservedAccessError):
            data.assert_no_reserved(["r1", "r4"], res)

    def test_image_store_refuses_reserved_before_decode(self):
        import tempfile
        s = self.split()
        with tempfile.TemporaryDirectory() as t:
            man = Path(t) / "m.csv"
            pd.DataFrame({"ROI": s.ROI, "archive_path": ["x/" + r + ".png" for r in s.ROI]}).to_csv(man, index=False)
            pool = s[s.role.isin(data.POOL_ROLES)]
            store = data.ImageStore(pool, data.reserved_rois(s), zip_path=Path(t) / "none.zip", manifest=man)
            self.assertNotIn("r4", store.member)
            with self.assertRaises(data.ReservedAccessError):  # raised before the zip is even opened
                store.read_gray("r4")
            # an injected reserved ROI in the pool itself is refused at construction
            with self.assertRaises(data.ReservedAccessError):
                data.ImageStore(s, data.reserved_rois(s), zip_path=Path(t) / "none.zip", manifest=man)

    def test_load_pool_filters_role_first(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "s.csv"
            self.split().to_csv(p, index=False)
            pool, res = data.load_pool(p, check_hash=False, expect_size=False)
            self.assertEqual(set(pool.ROI), {"r1", "r2", "r3"})
            self.assertEqual(res, {"r4"})


class FoldTests(unittest.TestCase):
    def test_each_day_in_one_fold(self):
        rng = np.random.default_rng(1)
        days = rng.integers(0, 55, 4000).astype(str)
        classes = rng.choice(list("abcde"), 4000)
        for seed in (42, 44):
            f = folds.make_folds(classes, days, seed)
            self.assertEqual(sorted(np.unique(f)), [0, 1, 2, 3, 4])
            for d in np.unique(days):
                self.assertEqual(len(set(f[days == d])), 1)
            np.testing.assert_array_equal(f, folds.make_folds(classes, days, seed))
        self.assertFalse(np.array_equal(folds.make_folds(classes, days, 42), folds.make_folds(classes, days, 44)))

    def test_random_day_folds(self):
        rng = np.random.default_rng(2)
        days = rng.integers(0, 55, 4000).astype(str)
        classes = rng.choice(list("abcde"), 4000)
        f, draw = folds.random_day_folds(classes, days, 44)
        self.assertEqual(sorted(np.unique(f)), [0, 1, 2, 3, 4])
        for k in range(5):
            self.assertEqual(len(set(classes[f == k])), 5)
            self.assertTrue(0.12 <= np.mean(f == k) <= 0.28)
        np.testing.assert_array_equal(f, folds.random_day_folds(classes, days, 44)[0])
        self.assertFalse(np.array_equal(f, folds.random_day_folds(classes, days, 45)[0]))

    def test_integrity_check_raises(self):
        with self.assertRaises(ValueError):
            folds.check_day_integrity(np.array(["a", "a"]), np.array([0, 1]))


class IoTests(unittest.TestCase):
    def test_json_roundtrip_and_nan_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.json"
            io.write_json(p, {"a": 1})
            self.assertEqual(io.read_json(p), {"a": 1})
            self.assertEqual(len(io.sha256(p)), 64)
            with self.assertRaises(ValueError):
                io.write_json(p, {"a": float("nan")})
            self.assertEqual(io.read_json(p), {"a": 1})


if __name__ == "__main__":
    unittest.main()
