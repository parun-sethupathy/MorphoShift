import unittest

import numpy as np
from PIL import Image

from grid_measurements import measure, weighted_mean


class GridMeasurementsTest(unittest.TestCase):
    def test_flat_and_tiny_image(self):
        for size in ((1, 1), (1, 200), (300, 70)):
            result = measure(Image.new('L', size, 200))
            self.assertGreater(result.areas.sum(), 0)
            np.testing.assert_array_equal(result.image_values, [0, 0, 0])
            self.assertEqual(result.areas.sum(), result.valid.sum())

    def test_context_crosses_seam_and_cores_cover_once(self):
        pixels = np.zeros((384, 384), np.uint8)
        pixels[191:193] = 255
        result = measure(Image.fromarray(pixels))
        coverage = np.zeros_like(pixels)
        for y, x in result.coordinates.reshape(-1, 2):
            coverage[y:y + 96, x:x + 96] += 1
        np.testing.assert_array_equal(coverage, 1)
        self.assertTrue(np.all(result.fine_values[:, :, 1].max(axis=1) > .99))
        crop = result.crop(0, 2)
        self.assertEqual(crop.size, (128, 128))
        self.assertTrue(np.all(np.asarray(crop)[111:113, 16:112] == 255))

    def test_periodic_bars_exceed_shuffled_patch(self):
        bars = np.tile(np.arange(384) % 8 < 4, (384, 1)).astype(np.uint8) * 255
        shuffled = np.random.default_rng(42).permutation(bars.ravel()).reshape(bars.shape)
        self.assertGreater(measure(Image.fromarray(bars)).image_values[2], .99)
        self.assertLess(measure(Image.fromarray(shuffled)).image_values[2], .2)

    def test_merge_is_area_weighted_and_ignores_empty_cores(self):
        pixels = np.random.default_rng(5).integers(0, 256, (230, 600), dtype=np.uint8)
        result = measure(Image.fromarray(pixels))
        flat = weighted_mean(result.fine_values.reshape(-1, 3), result.areas.ravel())
        np.testing.assert_allclose(flat, result.image_values, atol=1e-12)
        np.testing.assert_allclose(weighted_mean([[1, .2, .1], [0, 0, 0]], [2, 0]), [1, .2, .1])
