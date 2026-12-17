"""Run 110 helper: multiprocessing worker for the frozen library measurements (research/novelty_search/step3/library.py,
unchanged). Reads images from either WHOI zip; returns the 23 bundle columns plus qc_log_major_px."""

import importlib.util
import sys
import zipfile

import numpy as np
from PIL import Image

_state = {}


def init(library_path, step3_dir, zip_paths, columns):
    sys.path.insert(0, step3_dir)
    spec = importlib.util.spec_from_file_location("lib110", library_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _state.update(lib=mod, zips={k: zipfile.ZipFile(p) for k, p in zip_paths.items()}, columns=list(columns))


def work(items):
    """items: list of (zip key, member). Returns (X [n, n_columns] with NaN kept, failed [n], messages)."""
    lib, zs, cols = _state["lib"], _state["zips"], _state["columns"]
    X = np.full((len(items), len(cols)), np.nan)
    failed = np.zeros(len(items), bool)
    msgs = []
    for i, (k, n) in enumerate(items):
        try:
            with zs[k].open(n) as h, Image.open(h) as im:
                arr = np.asarray(im.convert("L"))
            d = lib.measure(arr)
            X[i] = [d[c] for c in cols]
        except Exception as e:
            failed[i] = True
            msgs.append(f"{n}: {e!r}")
    return X, failed, msgs
