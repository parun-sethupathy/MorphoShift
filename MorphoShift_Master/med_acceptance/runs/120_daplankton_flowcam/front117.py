"""Run 117 shared front end for the two Phase D scoring scripts.

`features` is run 110 `features` (Swin features, direct measurements with the run 044 noise gate, library columns plus
qc_log_major_px), with the same operations in the same order. Two changes only: (1) a row names its source by key, and
a source is either a zip archive or a folder root (DAPlankton is a folder tree); (2) the worker count is an argument.
Heavy imports (torch, PIL) stay inside functions so spawned library workers start fast.
"""

import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = RUNS.parents[2]
EV_PATH = RUNS / "097_reserved_test/evaluate.py"
FROZEN097 = RUNS / "097_reserved_test/frozen.json"
R108 = RUNS / "108_lib_r4_v2_freeze"
CHUNK, LIB_CHUNK, AHEAD = 512, 256, 3
SWAP_NAME = "qc_log_major_px"
LOG = [HERE / "run_log.txt"]  # a scoring run points this at its own folder


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(LOG[0], "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha(p, algo="sha256"):
    import hashlib
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jwrite(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def jread(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_module(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


def setup():
    import torch  # noqa: F401  (loaded before the evaluator, as in runs 099 to 112)
    from PIL import Image, ImageFilter
    from torchvision.models import Swin_T_Weights
    ev = load_module("ev117", EV_PATH)
    return ev, Image, ImageFilter, Swin_T_Weights


def check_frozen(ev):
    """Refuse to run if any file of run 097 frozen.json (except recorded-feature data) or run 108 frozen.json changed."""
    bad = [rel for rel, h in jread(FROZEN097)["files"].items() if not rel.startswith("DATA_ROOT/") and ev.sha(ROOT / rel) != h]
    fr = jread(R108 / "frozen.json")
    bad += [rel for rel, h in fr["files"].items() if sha(ROOT / rel) != h]
    if bad:
        raise SystemExit(f"frozen files changed: {bad}")
    n97 = sum(not k.startswith("DATA_ROOT/") for k in jread(FROZEN097)["files"])
    log("frozen checks ok: 097", n97, "108", len(fr["files"]))
    return {"097_checked": n97, "108_checked": len(fr["files"])}


def lib_columns(ev):
    b = ev.joblib.load(ev.R096 / "models.joblib")  # frozen project bundle
    return list(b["library_columns"]) + [SWAP_NAME]


def _open(src, key, member, Image):
    s = src[key]
    if isinstance(s, str):
        return Image.open(os.path.join(s, *member.split("/")))
    return Image.open(s.open(member))


def features(rows, folder, ev, Image, ImageFilter, Swin_T_Weights, threshold, cols, sources, workers):
    """rows: DataFrame with columns `src` (key into `sources`) and `member`. Chunked and resumable."""
    folder.mkdir(parents=True, exist_ok=True)
    prior = ev.prior
    net = prior.encoder().features[:6].eval()
    transform = Swin_T_Weights.IMAGENET1K_V1.transforms()
    smoother = ImageFilter.GaussianBlur(.6)
    n = len(rows)
    starts = list(range(0, n, CHUNK))
    items = list(zip(rows.src.tolist(), rows.member.tolist()))
    ctx = mp.get_context("spawn")
    sys.path.insert(0, str(HERE))
    import libworker117
    pool = ctx.Pool(workers, initializer=libworker117.init,
                    initargs=(str(ev.LIBRARY), str(ev.STEP3), {k: str(v) for k, v in sources.items()}, cols))
    src = {k: (zipfile.ZipFile(p) if str(p).lower().endswith(".zip") else str(p)) for k, p in sources.items()}
    futs = {}

    def submit(c):
        s = starts[c]
        blk = items[s:s + CHUNK]
        futs[c] = [pool.apply_async(libworker117.work, (blk[i:i + LIB_CHUNK],)) for i in range(0, len(blk), LIB_CHUNK)]

    todo = [c for c in range(len(starts)) if not (folder / f"chunk_{c:04d}.npz").exists()]
    nxt = 0
    try:
        for c in todo[:AHEAD]:
            submit(c)
            nxt += 1
        for c in todo:
            s = starts[c]
            block = rows.iloc[s:s + CHUNK]
            xs, ds, gs, fs = [], [], [], []
            for b in range(0, len(block), 8):
                images, ok = [], []
                for row in block.iloc[b:b + 8].itertuples(index=False):
                    try:
                        with _open(src, row.src, row.member, Image) as im:
                            images.append(im.convert("L"))
                        ok.append(True)
                    except Exception as e:
                        log("load failure", row.member, repr(e))
                        images.append(Image.new("L", (64, 64), 128))
                        ok.append(False)
                try:
                    xs.append(prior.encode(images, net, transform))
                except Exception as e:
                    log("batch encode failure, retrying singly", repr(e))
                    one = []
                    for j, im in enumerate(images):
                        try:
                            one.append(prior.encode([im], net, transform))
                        except Exception as e2:
                            log("encode failure", block.member.iloc[b + j], repr(e2))
                            ok[j] = False
                            one.append(prior.encode([Image.new("L", (64, 64), 128)], net, transform))
                    xs.append(np.concatenate(one))
                for j, (image, good) in enumerate(zip(images, ok)):
                    try:
                        use = bool(prior.noise_estimate(image) > threshold)
                        tile = image.filter(smoother) if use else image
                        d = np.r_[prior.measure(tile).image_values, prior.symmetry(image)]
                    except Exception as e:
                        log("measurement failure", block.member.iloc[b + j], repr(e))
                        use, good = False, False
                        d = np.zeros(ds[0].shape if ds else 7)
                    ds.append(np.asarray(d, dtype=np.float64))
                    gs.append(use)
                    fs.append(not good)
            L = np.full((len(block), len(cols)), np.nan)
            lf = np.zeros(len(block), bool)
            pos = 0
            for f in futs.pop(c):
                x, fl, msgs = f.get()
                L[pos:pos + len(x)], lf[pos:pos + len(x)] = x, fl
                pos += len(x)
                for m in msgs:
                    log("library failure", m)
            assert pos == len(block)
            if nxt < len(todo):
                submit(todo[nxt])
                nxt += 1
            tmp = folder / f"chunk_{c:04d}.partial.npz"
            np.savez(tmp, member=block.member.to_numpy(dtype=str), x=np.concatenate(xs), direct=np.asarray(ds),
                     gated=np.asarray(gs), failed=np.asarray(fs) | lf, L=L)
            os.replace(tmp, folder / f"chunk_{c:04d}.npz")
            log(f"chunk {c + 1}/{len(starts)} done ({s + len(block)}/{n}) [{folder.name}]")
    finally:
        pool.terminate()
    return load_features(rows, folder)


def load_features(rows, folder):
    parts = []
    for c, s in enumerate(range(0, len(rows), CHUNK)):
        with np.load(folder / f"chunk_{c:04d}.npz", allow_pickle=False) as z:
            if z["member"].tolist() != rows.member.iloc[s:s + CHUNK].tolist():
                raise ValueError(f"chunk {c} does not match the cohort order")
            parts.append({k: z[k] for k in ("x", "direct", "gated", "failed", "L")})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ---------------------------------------------------------------- statistics shared by both scripts

def confusion(y_i, p_i, C):
    return np.bincount(y_i * C + p_i, minlength=C * C).reshape(C, C).astype(float)


def macro_f1_over(K, k):
    """Macro-F1 over the first k rows/columns of K (scored classes); remaining columns are other predicted classes
    and count as wrong (run 099 section 4.1 rule)."""
    tp, t, p = np.diag(K)[:k], K.sum(1)[:k], K.sum(0)[:k]
    den = t + p
    f1 = np.divide(2 * tp, den, out=np.zeros_like(den), where=den > 0)
    return float(f1.mean())


def stat_set(K, k):
    tp, t = np.diag(K)[:k], K.sum(1)[:k]
    rec = np.divide(tp, t, out=np.zeros_like(t), where=t > 0)
    return {"macro_f1": macro_f1_over(K, k), "accuracy": float(tp.sum() / max(t.sum(), 1)),
            "balanced_accuracy": float(rec[t > 0].mean())}


STATS = ("macro_f1", "accuracy", "balanced_accuracy")


def boot_paired(y_i, P, C, k, groups=None, draws=2000, seed=42):
    """Paired bootstrap, draws shared across models. groups=None: images resampled; else whole groups resampled.
    y_i < k always; predictions are indices into C >= k columns. Returns {model: {stat: array(draws)}}."""
    rng = np.random.default_rng(seed)
    n = len(y_i)
    res = {m: {s: np.empty(draws) for s in STATS} for m in P}
    if groups is None:
        for d in range(draws):
            idx = rng.integers(0, n, n)
            for m, p in P.items():
                st = stat_set(confusion(y_i[idx], p[idx], C), k)
                for s in STATS:
                    res[m][s][d] = st[s]
        return res
    gl = sorted(set(groups))
    gi = {g: i for i, g in enumerate(gl)}
    gidx = np.array([gi[g] for g in groups])
    blocks = {m: np.stack([confusion(y_i[gidx == j], p[gidx == j], C) for j in range(len(gl))]) for m, p in P.items()}
    for d in range(draws):
        pick = np.bincount(rng.integers(0, len(gl), len(gl)), minlength=len(gl)).astype(float)
        for m in P:
            st = stat_set(np.tensordot(pick, blocks[m], axes=1), k)
            for s in STATS:
                res[m][s][d] = st[s]
    return res


def ci(v):
    return [round(float(np.quantile(v, .025)), 5), round(float(np.quantile(v, .975)), 5)]


def calibration(y_i, proba, k):
    """ECE (15 bins) and Brier over all predicted classes; y_i indexes the proba columns."""
    conf, top = proba.max(1), proba.argmax(1)
    correct = (top == y_i).astype(float)
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = sum(abs(correct[bins == i].mean() - conf[bins == i].mean()) * (bins == i).mean() for i in range(15) if (bins == i).any())
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y_i)), y_i] = 1
    return {"ece_15": round(float(ece), 4), "brier": round(float(((proba - onehot) ** 2).sum(1).mean()), 4)}


def bray_curtis(y_i, p_i, C):
    t, p = np.bincount(y_i, minlength=C), np.bincount(p_i, minlength=C)
    return round(float(np.abs(t - p).sum() / max((t + p).sum(), 1)), 4)
