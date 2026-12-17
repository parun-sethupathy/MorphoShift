"""Run 102 helper: recompute the frozen library values for the scored rows of run 099 (SYKE) or run 100 (WHOI),
exactly as those runs did: the run's own libworker.py (unchanged, imported from its folder), the same archive, the same
columns (run 096 bundle `library_columns`), chunks of 256. Writes under work/ only.
Resume change (5 Dec 2026, after the 4 Dec out-of-memory kill): each chunk is saved as it finishes
(work/chunks_<site>/chunk_NNNN.npz) and reused on restart; 3 spawned workers instead of 6, one BLAS thread each.

Usage: libcache.py syke | whoi"""

import hashlib
import importlib.util
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ROOT = RUNS.parents[2]
SITES = {"syke": (RUNS / "099_syke_confirmation",
                  ROOT / "external_data" / "SYKE_Uto2021" / "phytoplankton_Uto_2021_labeled.zip",
                  ("md5", "aaafe8b377ff8a8516ca65858c32440b")),
         "whoi": (RUNS / "100_whoi_crosssite",
                  ROOT / "external_data" / "WHOI_Kaggle_2014" / "whoi_plankton_2014_kaggle.zip",
                  ("sha256", "4c7b540d91213a54ee3ce915d89187b00fd47d3c9b1959047e971aae8ec85f39"))}
LIB_CHUNK = 256
WORKERS = 3
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(OUT / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def digest(p, algo):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(site):
    run_dir, zip_path, (algo, want) = SITES[site]
    out = OUT / "work" / f"library_{site}.npz"
    if out.exists():
        log(site, "library cache exists, nothing to do")
        return
    out.parent.mkdir(exist_ok=True)
    if digest(zip_path, algo) != want:
        raise SystemExit(f"{site} archive hash changed")
    import joblib
    bundle = joblib.load(RUNS / "096_library_cbm" / "models.joblib")
    cols = list(bundle["library_columns"])
    step3 = ROOT / "research" / "novelty_search" / "step3"
    members = pd.read_csv(run_dir / "predictions.csv", usecols=["member"]).member.tolist()
    sys.path.insert(0, str(run_dir))
    import libworker  # the run's own worker, unchanged
    cdir = OUT / "work" / f"chunks_{site}"
    cdir.mkdir(exist_ok=True)
    starts = list(range(0, len(members), LIB_CHUNK))

    def saved_chunk(i):
        path = cdir / f"chunk_{i:04d}.npz"
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            want_m = members[starts[i]:starts[i] + LIB_CHUNK]
            assert z["member"].astype(str).tolist() == want_m and z["names"].astype(str).tolist() == cols, path
            assert z["X"].shape == (len(want_m), len(cols)), path
            return z["X"], z["failed"]

    todo = [i for i in range(len(starts)) if saved_chunk(i) is None]
    log(site, "library recompute start", len(members), "crops;", len(starts) - len(todo), "chunks reused,", len(todo), "to do")
    t0 = time.time()
    if todo:
        pool = mp.get_context("spawn").Pool(WORKERS, initializer=libworker.init,
                                            initargs=(str(step3 / "library.py"), str(step3), str(zip_path), cols))
        try:
            parts = [members[starts[i]:starts[i] + LIB_CHUNK] for i in todo]
            for n, (i, part, (x, fl, msgs)) in enumerate(zip(todo, parts, pool.imap(libworker.work, parts)), 1):
                part_path = cdir / f"chunk_{i:04d}.partial.npz"
                np.savez(part_path, member=np.asarray(part, dtype=str), X=x, failed=fl, names=np.asarray(cols, dtype=str))
                os.replace(part_path, cdir / f"chunk_{i:04d}.npz")
                for m in msgs:
                    log(site, "library failure", m)
                if n % 20 == 0 or n == len(todo):
                    log(site, f"library chunks {n}/{len(todo)}", f"{time.time() - t0:.0f}s")
        finally:
            pool.close()
            pool.join()
    done = [saved_chunk(i) for i in range(len(starts))]
    X = np.concatenate([c[0] for c in done])
    failed = np.concatenate([c[1] for c in done])
    assert len(X) == len(members)
    tmp = out.with_name(out.stem + ".partial.npz")
    np.savez(tmp, member=np.asarray(members, dtype=str), X=X, failed=failed, names=np.asarray(cols, dtype=str))
    os.replace(tmp, out)
    log(site, "library recompute done", round(time.time() - t0), "s; failures", int(failed.sum()))


if __name__ == "__main__":
    mp.freeze_support()
    main(sys.argv[1])
