"""Focused checks for treatment assignment and factorial contrasts."""

import unittest

import numpy as np

from study import ARMS, factorial_effects, with_direct


class FactorialTests(unittest.TestCase):
    def test_treatment_changes_only_declared_grid_inputs(self):
        saved = np.arange(46, dtype=float).reshape(2, 23)
        original = saved.copy()
        raw = saved[:, 16:].copy()
        raw[:, :3] += 10
        actual = with_direct(saved, raw)
        np.testing.assert_array_equal(actual[:, :16], saved[:, :16])
        np.testing.assert_array_equal(actual[:, 16:], raw)
        np.testing.assert_array_equal(saved, original)
        raw[:, 3] += 1
        with self.assertRaises(ValueError):
            with_direct(saved, raw)

    def test_contrasts_share_signed_orientation(self):
        scores = dict(zip(ARMS, (.80, .75, .79, .70), strict=True))
        comparison = factorial_effects(scores)
        self.assertAlmostEqual(comparison["remove_gray_filtered"], -.01)
        self.assertAlmostEqual(comparison["remove_gray_raw"], -.05)
        self.assertAlmostEqual(comparison["filter_gain_with_gray"], .05)
        self.assertAlmostEqual(comparison["filter_gain_without_gray"], .09)
        self.assertAlmostEqual(comparison["filter_interaction"], .04)
        self.assertAlmostEqual(comparison["remove_gray_and_filter"], -.10)
        draws = {name: np.repeat(value, 4) for name, value in scores.items()}
        np.testing.assert_allclose(factorial_effects(draws)["filter_interaction"], .04)


if __name__ == "__main__":
    unittest.main()
