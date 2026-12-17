"""Run 100 helper (copy of run 099 libworker): multiprocessing worker for the frozen library measurements.
Uses research/novelty_search/step3/library.py `measure` unchanged. Reads images straight from the WHOI 2014 archive."""

import importlib.util
import sys
import zipfile

import numpy as np
from PIL import Image

_state = {}


def init(library_path, step3_dir, zip_path, columns):
    sys.path.insert(0, step3_dir)
    spec = importlib.util.spec_from_file_location("lib100", library_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _state.update(lib=mod, zip=zipfile.ZipFile(zip_path), columns=list(columns))


def work(names):
    """Returns (X float64 [n, n_columns] with NaN kept, failed bool [n], messages)."""
    lib, z, cols = _state["lib"], _state["zip"], _state["columns"]
    X = np.full((len(names), len(cols)), np.nan)
    failed = np.zeros(len(names), bool)
    msgs = []
    for i, n in enumerate(names):
        try:
            with z.open(n) as h, Image.open(h) as im:
                arr = np.asarray(im.convert("L"))
            d = lib.measure(arr)
            X[i] = [d[c] for c in cols]
        except Exception as e:  # logged by the caller; the crop is dropped
            failed[i] = True
            msgs.append(f"{n}: {e!r}")
    return X, failed, msgs
