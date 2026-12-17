"""Light worker module for run 115 (spawned pool workers import this, not run.py). Views of a grayscale crop and the v1 library."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[4]
STEP3 = ROOT / "research" / "novelty_search" / "step3"
_s = importlib.util.spec_from_file_location("lib_v1_115", STEP3 / "library.py")
lib = importlib.util.module_from_spec(_s)
_s.loader.exec_module(lib)

NEW_VIEWS = ("noise_tr", "blur_tr", "defocus", "motion")
ENC_VIEWS = ("noise03f",) + NEW_VIEWS


def rng_of(roi, key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{roi}:{key}".encode()).digest()[:8], "little"))


def noisy(gray, rng, sd):
    px = np.asarray(gray, dtype=np.float32) / 255 + rng.normal(0, sd, gray.shape)
    return np.rint(np.clip(px, 0, 1) * 255).astype(np.uint8)


def perturb(gray, roi, view):
    """uint8 gray array -> uint8 gray array. noise03f is run 044 `noise03`; defocus and motion are run 049 `view`."""
    if view == "noise03f":
        return noisy(gray, rng_of(roi, "pilot044:noise03"), 0.03)
    if view == "noise_tr":
        r = rng_of(roi, "phaseF:noise")
        sd = r.uniform(.01, .05)
        return noisy(gray, r, sd)
    image = Image.fromarray(gray)
    if view == "blur_tr":
        radius = rng_of(roi, "phaseF:blur").uniform(.5, 1.5)
        return np.asarray(image.filter(ImageFilter.GaussianBlur(radius)))
    if view == "defocus":
        return np.asarray(image.filter(ImageFilter.GaussianBlur(1)))
    if view == "motion":
        axis = hashlib.sha256(roi.encode()).digest()[0] % 2
        data = np.asarray(image, dtype=np.float32)
        pad = [(2, 2) if i == axis else (0, 0) for i in range(2)]
        pixels = np.lib.stride_tricks.sliding_window_view(np.pad(data, pad, mode="edge"), 5, axis=axis)
        return np.rint(pixels.mean(-1)).astype(np.uint8)
    raise ValueError(view)


def work(job):
    roi, path, view = job
    try:
        g = perturb(lib._open(path), roi, view)
        d = lib.measure(g)
        return [d[k] for k in lib.ALLN], ""
    except Exception as e:  # NaN row, counted
        return [np.nan] * len(lib.ALLN), f"{roi}: {e!r}"
