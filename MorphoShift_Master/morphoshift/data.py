"""Med pool loader and image access. Reserved-test crops are never loaded or decoded."""

import hashlib
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "med_acceptance" / "runs"
DATA_ROOT = Path(r"C:\Users\prune\OneDrive\Desktop\Project II CBM\MedPlanktonSet")
SPLIT = RUNS / "007_day_group_baseline" / "split_manifest.csv"
SPLIT_SHA = "cee2fa301502a8a16815a19f0e1f8afd04064cb20642797c920afd6131700161"
IMAGE_MANIFEST = RUNS / "004_image_manifest.csv"
IMAGE_ZIP = DATA_ROOT / "IFCB_images.zip"
POOL_ROLES = ("train", "development")
N_POOL, N_DAYS = 36983, 55


class ReservedAccessError(RuntimeError):
    pass


def reserved_rois(split):
    """ROI set of the sealed role (names only; no image or feature row is read)."""
    return set(split.loc[split.role.eq("reserved_test"), "ROI"])


def assert_no_reserved(rois, reserved):
    hit = set(map(str, rois)) & set(reserved)
    if hit:
        raise ReservedAccessError(f"{len(hit)} reserved_test ROI(s) requested, e.g. {sorted(hit)[:3]}")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_pool(split_path=SPLIT, check_hash=True, expect_size=True):
    """Train plus development crops: columns ROI, day_group, class, role. Filters by role first."""
    if check_hash and _sha(split_path) != SPLIT_SHA:
        raise ValueError("split manifest changed")
    split = pd.read_csv(split_path, usecols=["ROI", "class", "day_group", "role"])
    reserved = reserved_rois(split)
    pool = split[split.role.isin(POOL_ROLES)].reset_index(drop=True)
    if pool.ROI.duplicated().any():
        raise ValueError("duplicate ROI in pool")
    assert_no_reserved(pool.ROI, reserved)
    if expect_size and (len(pool) != N_POOL or pool.day_group.nunique() != N_DAYS):
        raise ValueError(f"unexpected pool: {len(pool)} crops, {pool.day_group.nunique()} days")
    return pool, reserved


class ImageStore:
    """Read crops by ROI from the zip by member name. Reserved ROIs are refused before any decode."""

    def __init__(self, pool, reserved, zip_path=IMAGE_ZIP, manifest=IMAGE_MANIFEST):
        self.reserved = set(reserved)
        self.allowed = set(pool.ROI)
        assert_no_reserved(self.allowed, self.reserved)
        m = pd.read_csv(manifest, usecols=["ROI", "archive_path"])
        m = m[m.ROI.isin(self.allowed)]
        self.member = dict(zip(m.ROI, m.archive_path))
        missing = self.allowed - set(self.member)
        if missing:
            raise ValueError(f"{len(missing)} pool ROIs have no archive path")
        self.zip_path, self._zip = zip_path, None

    def _open(self):
        if self._zip is None:  # one handle per process
            self._zip = zipfile.ZipFile(self.zip_path)
        return self._zip

    def read_gray(self, roi):
        from PIL import Image
        assert_no_reserved([roi], self.reserved)
        if roi not in self.member:
            raise KeyError(roi)
        with Image.open(BytesIO(self._open().read(self.member[roi]))) as im:
            a = np.asarray(im)
        if a.ndim != 2 or a.dtype != np.uint8:
            raise ValueError(f"{roi}: expected 8-bit grayscale")
        return a
