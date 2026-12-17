import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from morphoshift import outside  # noqa: E402


class ScopeTests(unittest.TestCase):
    def test_whoi_2014_rejected(self):
        with self.assertRaises(ValueError):
            outside.assert_scope("whoi_pyramimonas", ["Pyramimonas_longicauda/IFCB1_2014_010_001739_00714.png"])

    def test_whoi_year_range(self):
        outside.assert_scope("whoi_pyramimonas", ["a/IFCB1_2007_010_001739_00714.png"], ["2007"])
        with self.assertRaises(ValueError):
            outside.assert_scope("whoi_pyramimonas", ["a/IFCB1_2007_010_001739_00714.png"], ["2014"])

    def test_syke_other_tree_rejected(self):
        outside.assert_scope("syke2022", ["labeled_20201020/Pyramimonas_sp/Pyramimonas_sp_1.png"])
        with self.assertRaises(ValueError):
            outside.assert_scope("syke2022", ["Uto2021/Pyramimonas_sp/Pyramimonas_sp_1.png"])


class LibraryTests(unittest.TestCase):
    def test_mapping_and_name_mismatch(self):
        ln = [f"c{i}" for i in range(23)]
        L = np.arange(24 * 3, dtype=float).reshape(3, 24)
        L[0, 5] = np.inf
        l23, qc = outside.map_library(L, ln + [outside.QC], ln)
        self.assertEqual(l23.shape, (3, 23))
        self.assertTrue(np.isnan(l23[0, 5]))
        np.testing.assert_array_equal(qc, L[:, 23])
        with self.assertRaises(ValueError):
            outside.map_library(L, ln[::-1] + [outside.QC], ln)
        with self.assertRaises(ValueError):
            outside.map_library(L, ln + ["other"], ln)


class WeightTests(unittest.TestCase):
    def test_outside_half_of_class_weight_and_med_unchanged(self):
        y = np.array(list("aaaabbc"))
        w, wo = outside.sample_weights(y, np.array(["a", "c", "c"]))
        ref = 1.0 / np.array([4, 4, 4, 4, 2, 2, 1])
        np.testing.assert_allclose(w, ref / ref.mean())
        np.testing.assert_allclose(wo, 0.5 * np.array([w[0], w[6], w[6]]))
        self.assertAlmostEqual(w.mean(), 1.0)

    def test_balanced_equals_sklearn(self):
        from sklearn.utils.class_weight import compute_sample_weight
        y = np.array(list("aaaabbc"))
        w, wo = outside.balanced_weights(y, np.array(["b"]))
        np.testing.assert_allclose(w, compute_sample_weight("balanced", y))
        self.assertAlmostEqual(wo[0], 0.5 * w[4])

    def test_subset(self):
        O = {"arm": np.array(["p", "r", "p"])}
        self.assertEqual(outside.subset(O, "p").tolist(), [True, False, True])
        self.assertEqual(outside.subset(O, "pr").tolist(), [True, True, True])


class RealCacheTests(unittest.TestCase):
    def test_counts_and_scope(self):
        O = outside.load_outside(outside.library_names()[:-1])
        c = O["counts"]
        self.assertEqual(c["syke2022"]["used"], 1224)
        self.assertEqual(c["whoi_pyramimonas"]["used"], 595)
        self.assertEqual(c["whoi_rhizosolenia"]["used"], 2000)
        self.assertEqual(O["x"].shape[1], 386)
        self.assertEqual(O["L"].shape[1], 23)
        self.assertEqual(O["direct"].shape[1], 7)
        self.assertEqual(set(O["label"]), {"Pyramimonas_spp", "Proboscia_spp._Rhizosolenia_spp"})
        self.assertEqual(len(set(O["member"])), len(O["member"]))


if __name__ == "__main__":
    unittest.main()
