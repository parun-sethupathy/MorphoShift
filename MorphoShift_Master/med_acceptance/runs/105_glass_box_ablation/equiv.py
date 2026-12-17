"""Run 105 G8: mask-based direct equivalents of the 16 estimated inputs, training crops only.

  equiv.py clean | noise03     -> work/equiv_<tag>.npz (chunked, resumable, 4 workers)

Segmentation and envelope are the frozen v1 ones (run 103 `library_v3.geometry`, imported read-only).
"""

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import skew
from skimage import measure as skm

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
CHUNK = 1000
NAMES = ["eq_area", "eq_eccentricity", "eq_solidity", "eq_n_blobs", "eq_feret", "eq_minor_axis", "eq_extent",
         "eq_area_over_perim2", "eq_grey_entropy", "eq_grey_std", "eq_grey_mean", "eq_grey_skew", "eq_ellipsoid_volume",
         "eq_mirror_mismatch", "eq_half_turn_mismatch", "eq_quarter_turn_mismatch"]

spec = importlib.util.spec_from_file_location("v3_105", HERE.parent / "103_measurement_repair" / "library_v3.py")
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)
lib = v3.lib


def measure(gray):
    g = v3.geometry(gray)
    if g is None:
        return [np.nan] * len(NAMES)
    solid = g["solid"]
    rp = skm.regionprops(solid.astype(np.uint8))[0]
    px = gray[solid].astype(np.float64) / 255
    count = np.bincount(gray[solid], minlength=256) / solid.sum()
    count = count[count > 0]
    major, minor = float(rp.axis_major_length), float(rp.axis_minor_length)
    # symmetry mismatch (1 - IoU) about the centroid: reflection in the major axis, half turn, quarter turn
    cy, cx = rp.centroid
    ys, xs = np.nonzero(solid)
    r = int(np.ceil(np.max(np.hypot(ys - cy, xs - cx)))) + 2
    can = np.zeros((2 * r + 1, 2 * r + 1), bool)
    yy, xx = ys - int(round(cy)) + r, xs - int(round(cx)) + r
    can[yy, xx] = True
    ctr = np.array([cy - int(round(cy)) + r, cx - int(round(cx)) + r])

    def mismatch(M):
        return 1.0 - lib._transform_iou(M, ctr - M @ ctr, can)

    axis = np.array([np.cos(rp.orientation), np.sin(rp.orientation)])  # (row, col) direction of the major axis
    mirror = 2 * np.outer(axis, axis) - np.eye(2)
    turn = lambda p: np.array([[np.cos(p), np.sin(p)], [-np.sin(p), np.cos(p)]])  # noqa: E731
    per = max(float(rp.perimeter), 1.0)
    return [float(solid.sum()), float(rp.eccentricity), float(rp.solidity), float(ndi.label(g["kept"], np.ones((3, 3)))[1]),
            float(rp.feret_diameter_max), minor, float(rp.extent), float(solid.sum() / per ** 2),
            float(-(count * np.log2(count)).sum()), float(px.std()), float(px.mean()),
            float(skew(px)) if px.std() > 1e-9 else 0.0, float(np.pi / 6 * major * minor ** 2),
            mismatch(mirror), mismatch(turn(np.pi)), mismatch(turn(np.pi / 2))]


def work(job):
    roi, path, tag = job
    try:
        gray = lib._open(path)
        if tag == "noise03":
            gray = v3.noise03(gray, roi)
        return measure(gray), ""
    except Exception as e:  # keep the pass alive; NaN row, counted and reported
        return [np.nan] * len(NAMES), f"{roi}: {e!r}"


def cache(tag):
    from multiprocessing import Pool
    df = lib.load_train()
    final = WORK / f"equiv_{tag}.npz"
    if final.exists():
        print("already complete", tag)
        return
    folder = WORK / f"equiv_chunks_{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = (len(df) + CHUNK - 1) // CHUNK
    with Pool(4) as pool:
        for c in range(n):
            path = folder / f"chunk_{c:03d}.npz"
            if path.exists():
                continue
            block = df.iloc[c * CHUNK:(c + 1) * CHUNK]
            res = pool.map(work, [(r, p, tag) for r, p in zip(block.ROI, block.archive_path)], chunksize=16)
            tmp = path.with_name(path.stem + ".partial.npz")
            np.savez(tmp, roi=block.ROI.to_numpy(dtype=str), X=np.asarray([r[0] for r in res], np.float64),
                     errors=np.array([r[1] for r in res if r[1]], dtype=str))
            os.replace(tmp, path)
            print(time.strftime("%H:%M:%S"), tag, f"chunk {c + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    parts = [dict(np.load(folder / f"chunk_{c:03d}.npz", allow_pickle=False)) for c in range(n)]
    roi = np.concatenate([p["roi"] for p in parts])
    assert roi.tolist() == df.ROI.tolist() and len(roi) == 27385
    X = np.concatenate([p["X"] for p in parts])
    errs = np.concatenate([p["errors"].astype(str) for p in parts])
    tmp = final.with_name(final.stem + ".partial.npz")
    np.savez(tmp, roi=roi, names=np.array(NAMES, dtype=str), X=X, errors=errs)
    os.replace(tmp, final)
    print(time.strftime("%H:%M:%S"), tag, "done", len(roi), "errors", len(errs),
          "NaN rate", round(float(np.isnan(X).mean()), 5))


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    cache(sys.argv[1])
