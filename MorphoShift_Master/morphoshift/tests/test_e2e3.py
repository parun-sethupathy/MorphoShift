"""Run 127 E2 and E3 helpers: feature join, median fill, reading rule, balanced accuracy, day-from-bin parser (synthetic)."""
import unittest

import numpy as np
import pandas as pd

from morphoshift import models
from morphoshift.data import RUNS

E2 = models.load_module("run127_e2_test", RUNS / "127_final_evidence" / "run_e2.py")
E3 = models.load_module("run127_e3_test", RUNS / "127_final_evidence" / "run_e3.py")


def table(rows):
    return pd.DataFrame(rows, columns=["ROIname", "IFCB_category", "Class_vector", "Area", "roi_number", "Solidity"])


class JoinFeatures(unittest.TestCase):
    def test_order_follows_rois_other_rows_and_label_columns_dropped(self):
        chunks = [table([["r2", "b", 2, 20.0, 2, 0.2], ["other", "z", 9, 9.0, 9, 9.0]]),
                  table([["r1", "a", 1, np.inf, 1, 0.1]])]
        X, names = E2.join_features(chunks, ["r1", "r2"], ["a", "b"])
        self.assertEqual(names, ["Area", "Solidity"])
        np.testing.assert_array_equal(X, [[np.nan, 0.1], [20.0, 0.2]])

    def test_missing_duplicate_and_wrong_class_are_refused(self):
        one = ["r1", "a", 1, 1.0, 1, 0.1]
        for rows, labels in (([one], ["a", "b"]), ([one, one, ["r2", "b", 2, 2.0, 2, 0.2]], ["a", "b"]),
                             ([one, ["r2", "a", 1, 2.0, 2, 0.2]], ["a", "b"])):
            with self.assertRaises(ValueError):
                E2.join_features([table(rows)], ["r1", "r2"], labels)


class FillAndScores(unittest.TestCase):
    def test_median_comes_from_the_fitting_rows_only(self):
        fit = np.array([[1.0, np.nan], [3.0, np.nan], [np.nan, np.nan]])
        a, b = E2.fill_train_median(fit, np.array([[np.nan, 5.0], [100.0, np.nan]]))
        np.testing.assert_array_equal(a, [[1, 0], [3, 0], [2, 0]])
        np.testing.assert_array_equal(b, [[2, 5], [100, 0]])

    def test_balanced_accuracy_is_mean_recall(self):
        y, p = np.array(["a", "a", "a", "b"]), np.array(["a", "a", "a", "a"])
        self.assertEqual(E2.balanced_accuracy(y, p, ["a", "b"]), 50.0)

    def test_reading_needs_both_seeds(self):
        up, flat, down = {"lo": 0.1, "hi": 1.0}, {"lo": -0.1, "hi": 1.0}, {"lo": -2.0, "hi": -0.1}
        self.assertEqual(E2.reading([up, up]), "beats")
        self.assertEqual(E2.reading([up, flat]), "no difference shown")
        self.assertEqual(E2.reading([down, down]), "loss")


class DayUnit(unittest.TestCase):
    def test_date_and_instrument(self):
        self.assertEqual(E3.day_unit("D20170404T181831_IFCB114"), "IFCB114_20170404")
        self.assertEqual(E3.day_unit("D20170404T235959_IFCB114"), E3.day_unit("D20170404T000000_IFCB114"))
        self.assertNotEqual(E3.day_unit("D20170404T181831_IFCB114"), E3.day_unit("D20170404T181831_IFCB181"))

    def test_other_names_are_refused(self):
        for bad in ("D20170404_IFCB114", "D20170404T181831_IFCB114_00124", ""):
            with self.assertRaises(ValueError):
                E3.day_unit(bad)


if __name__ == "__main__":
    unittest.main()
