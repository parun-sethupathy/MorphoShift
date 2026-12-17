"""Run 117 helper: multiprocessing worker for the frozen library measurements (research/novelty_search/step3/library.py,
unchanged). Same operations as run 110 `libworker110.work`; the only change is that an item can name a zip member
or a plain file. Returns the 23 bundle columns plus qc_log_major_px."""

import importlib.util
import os
import sys
import zipfile

import numpy as np
from PIL import Image

_state = {}


def init(library_path, step3_dir, sources, columns):
    """sources: {key: path}; a path ending in .zip is opened as an archive, anything else is a folder root."""
    sys.path.insert(0, step3_dir)
    spec = importlib.util.spec_from_file_location("lib117", library_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = {k: (zipfile.ZipFile(p) if str(p).lower().endswith(".zip") else str(p)) for k, p in sources.items()}
    _state.update(lib=mod, src=src, columns=list(columns))


def open_image(src, key, member):
    s = src[key]
    if isinstance(s, str):
        return Image.open(os.path.join(s, *member.split("/")))
    return Image.open(s.open(member))


def work(items):
    """items: list of (source key, member). Returns (X [n, n_columns] with NaN kept, failed [n], messages)."""
    lib, src, cols = _state["lib"], _state["src"], _state["columns"]
    X = np.full((len(items), len(cols)), np.nan)
    failed = np.zeros(len(items), bool)
    msgs = []
    for i, (k, n) in enumerate(items):
        try:
            with open_image(src, k, n) as im:
                arr = np.asarray(im.convert("L"))
            d = lib.measure(arr)
            X[i] = [d[c] for c in cols]
        except Exception as e:
            failed[i] = True
            msgs.append(f"{n}: {e!r}")
    return X, failed, msgs
