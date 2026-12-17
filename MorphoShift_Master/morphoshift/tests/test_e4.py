"""Run 127 E4: the forward-in-time day split."""

import unittest

from morphoshift import models
from morphoshift.data import RUNS

E4 = models.load_module("run127_e4_test", RUNS / "127_final_evidence" / "run_e4.py")


class SplitDays(unittest.TestCase):
    def test_ordered_by_date_then_station(self):
        days = ["LTER-MC|20250101", "LTER-MC|20230301", "Capri canyon|20240101", "Napoli Porto|20230101"]
        train, test = E4.split_days(days, 2)
        self.assertEqual(train, ["Napoli Porto|20230101", "LTER-MC|20230301"])
        self.assertEqual(test, ["Capri canyon|20240101", "LTER-MC|20250101"])
        self.assertEqual(E4.split_days(["b|20230101", "a|20230101", "a|20220101"], 3)[0],
                         ["a|20220101", "a|20230101", "b|20230101"])

    def test_a_date_at_the_cut_moves_to_test(self):
        days = ["a|20230101", "a|20230102", "b|20230102", "c|20230102", "a|20230103"]
        train, test = E4.split_days(days, 2)
        self.assertEqual(train, ["a|20230101"])
        self.assertEqual(test, ["a|20230102", "b|20230102", "c|20230102", "a|20230103"])

    def test_no_day_or_date_on_both_sides(self):
        days = [f"{s}|202301{d:02d}" for d in range(1, 11) for s in ("x", "y")]
        for n in range(1, len(days)):
            train, test = E4.split_days(days + days, n)  # repeated names, as one per crop
            self.assertEqual(sorted(train + test), sorted(days))
            self.assertFalse(set(train) & set(test))
            self.assertFalse({d.split("|")[1] for d in train} & {d.split("|")[1] for d in test})
            self.assertLessEqual(len(train), n)

    def test_name_without_a_date_is_refused(self):
        with self.assertRaises(ValueError):
            E4.split_days(["station|2023-01-01"], 1)


if __name__ == "__main__":
    unittest.main()
