"""Deterministic mask-free measurements on nested image grids."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import sobel

SIZE, CORE, HALO = 384, 96, 16
NAMES = ('grid_edge_density', 'grid_edge_alignment', 'grid_repetition_strength')
PARENTS = ((0, 0), (0, 192), (192, 0), (192, 192))
CHILDREN = ((0, 0), (0, CORE), (CORE, 0), (CORE, CORE))
COORDINATES = np.array([[(y + dy, x + dx) for dy, dx in CHILDREN] for y, x in PARENTS])
COORDINATES.setflags(write=False)


def weighted_mean(values, areas):
    areas = np.asarray(areas, dtype=np.float64)
    total = areas.sum()
    return (np.asarray(values) * areas[:, None]).sum(axis=0) / total if total else np.zeros(3)


def canvas_for(image):
    gray = image.convert('L')
    scale = SIZE / max(gray.size)
    width, height = (max(1, round(length * scale)) for length in gray.size)
    resized = np.asarray(gray.resize((width, height), Image.Resampling.BICUBIC))
    border = np.concatenate((resized[0], resized[-1], resized[:, 0], resized[:, -1]))
    background = int(np.median(border))
    y, x = (SIZE - height) // 2, (SIZE - width) // 2
    canvas = np.full((SIZE, SIZE), background, dtype=np.uint8)
    canvas[y:y + height, x:x + width] = resized
    return canvas, (y, x, y + height, x + width), background


def _square_sum(values):
    return np.einsum('ij,ij->', values, values)


def _repetition(pixels):
    best = 0.0
    for axis in (pixels, pixels.T):
        for lag in (4, 8, 12, 16):
            if axis.shape[1] <= lag:
                continue
            left, right = axis[:, :-lag], axis[:, lag:]
            n = left.size
            if n < 64:
                continue
            s_left, s_right = left.sum(), right.sum()
            var_left = _square_sum(left) - s_left**2 / n
            var_right = _square_sum(right) - s_right**2 / n
            if min(var_left, var_right) <= 1e-10:
                continue
            covariance = np.einsum('ij,ij->', left, right) - s_left * s_right / n
            best = max(best, covariance / np.sqrt(var_left * var_right))
    return min(1.0, best)


@dataclass
class Grid:
    canvas: np.ndarray
    valid: np.ndarray
    background: int
    areas: np.ndarray
    fine_values: np.ndarray
    contrast: np.ndarray

    @property
    def coordinates(self):
        return COORDINATES

    @property
    def parent_values(self):
        return np.stack([weighted_mean(v, a) for v, a in zip(self.fine_values, self.areas)])

    @property
    def image_values(self):
        return weighted_mean(self.parent_values, self.areas.sum(axis=1))

    def crop(self, parent, child=None):
        y, x = PARENTS[parent] if child is None else COORDINATES[parent, child]
        side = (2 * CORE if child is None else CORE) + 2 * HALO
        padded = np.pad(self.canvas, HALO, constant_values=self.background)
        return Image.fromarray(padded[y:y + side, x:x + side])


def measure(image):
    canvas, (y0, x0, y1, x1), background = canvas_for(image)
    valid = np.zeros(canvas.shape, dtype=bool)
    valid[y0:y1, x0:x1] = True
    pixels = canvas.astype(np.float64) / 255
    gx, gy = (sobel(pixels, axis=axis) / 8 for axis in (1, 0))
    areas = np.zeros((4, 4), dtype=int)
    values = np.zeros((4, 4, 3))
    contrast = np.zeros(4)
    for p, (py, px) in enumerate(PARENTS):
        parent = pixels[max(py, y0):min(py + 2 * CORE, y1), max(px, x0):min(px + 2 * CORE, x1)]
        if parent.size:
            contrast[p] = parent.std()
        for c, (y, x) in enumerate(COORDINATES[p]):
            patch = pixels[max(y, y0):min(y + CORE, y1), max(x, x0):min(x + CORE, x1)]
            areas[p, c] = patch.size
            if not patch.size:
                continue
            inner = (slice(max(y, y0 + 1), min(y + CORE, y1 - 1)),
                     slice(max(x, x0 + 1), min(x + CORE, x1 - 1)))
            dx, dy = gx[inner], gy[inner]
            if dx.size:
                xx, yy = _square_sum(dx), _square_sum(dy)
                xy = np.einsum('ij,ij->', dx, dy)
                values[p, c, 0] = np.mean(dx**2 + dy**2 >= .08**2)
                if xx + yy > 0:
                    values[p, c, 1] = min(1, np.hypot(xx - yy, 2 * xy) / (xx + yy))
            values[p, c, 2] = _repetition(patch)
    return Grid(canvas, valid, background, areas, values, contrast)
