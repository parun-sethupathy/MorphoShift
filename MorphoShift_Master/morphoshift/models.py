"""Thin wrappers around earlier run code (imported read-only) and the image head recipe."""

import importlib.util
import shutil
import sys
from pathlib import Path

from .data import RUNS
from .io import sha256

R105 = RUNS / "105_glass_box_ablation"
G8_INPUTS = ("equiv_clean.npz", "equiv_noise03.npz", "g8_corr.json")


def load_module(name, path):
    sys.dont_write_bytecode = True  # never write __pycache__ into an earlier run folder
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_run105(here, work):
    """Run 105 `run.py`, with its HERE, WORK and MODELS redirected to `here`/`work` (as run 106 and 108 do)."""
    work = Path(work)
    work.mkdir(exist_ok=True, parents=True)
    r = load_module("r105_morphoshift", R105 / "run.py")
    r.HERE, r.WORK, r.MODELS = Path(here), work, work / "models"
    r.MODELS.mkdir(exist_ok=True)
    return r


def copy_g8_inputs(work):
    """Byte-identical copies of run 105's G8 inputs (the swap table and equivalent-measurement caches)."""
    out = {}
    for n in G8_INPUTS:
        src, dst = R105 / "work" / n, Path(work) / n
        if not dst.exists():
            shutil.copyfile(src, dst)
        assert sha256(src) == sha256(dst), n
        out[n] = sha256(dst)
    return out


def lib_r4_spec(r105):
    """Run 106 `combo_ns` = LIB-R4 v2: allowed pairs, Feret swap, monotone declared curves."""
    return r105.spec({}, allowed=True, swap=True, mono=True)


def baseline_spec(r105):
    return r105.CONFIGS["base"]


def image_head(balanced=True):
    """Run 090 image-only head: standardised Swin-T features into balanced logistic regression, C=1."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced" if balanced else None, max_iter=1000,
                                                              random_state=42))
