import unittest

import numpy as np

from grid_models import classify, merge_tiles


class GridModelsTest(unittest.TestCase):
    def test_area_weighted_merge_ignores_padding_and_tile_order(self):
        values = np.array([[[[0, .2, .4], [1, .8, .6]], [[1, 1, 1], [.4, .6, .8]]]])
        areas = np.array([[[1, 3], [0, 2]]])
        expected = np.array([[(3 + .8) / 6, (.2 + 2.4 + 1.2) / 6, (.4 + 1.8 + 1.6) / 6]])
        np.testing.assert_allclose(merge_tiles(values, areas), expected)
        np.testing.assert_allclose(merge_tiles(values[:, ::-1, ::-1], areas[:, ::-1, ::-1]), expected)

    def test_head_accepts_only_finite_named_concepts(self):
        class Head:
            def predict(self, vector):
                return vector.sum(axis=1)

        values = np.ones((2, 19))
        np.testing.assert_array_equal(classify(Head(), values), [19, 19])
        with self.assertRaisesRegex(ValueError, 'exactly 19'):
            classify(Head(), np.ones((2, 20)))
        values[1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            classify(Head(), values)
