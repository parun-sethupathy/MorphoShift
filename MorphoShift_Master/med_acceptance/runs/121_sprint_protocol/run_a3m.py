"""Run 121 stage 4 (A3), measurement of the texture and ring-wedge families (Addendum D).

  run_a3m.py clean [limit]     work/families.npz, all 36,983 pool rows
  run_a3m.py noise [limit]     work/families_noise03.npz, the 27,385 training rows

Run with: prelock/.venv/Scripts/python.exe -I -B run_a3m.py <stage>. Only pool ROIs are read (ImageStore refuses the rest).
"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from morphoshift import data, io, measure  # noqa: E402

WORK = HERE / "work"
LOGFILE = HERE / "run_log.txt"


def log(*a):
    io.log(*a, file=LOGFILE)


def run(kind, limit=None, workers=6):
    pool, reserved = data.load_pool()
    if kind == "noise":
        rois = pool.ROI[pool.role.eq("train")].tolist()
        assert limit or len(rois) == 27385
        fn, parts, final = measure.family_batch_noise03, WORK / "family_noise_parts", WORK / "families_noise03.npz"
    else:
        rois = pool.ROI.tolist()
        fn, parts, final = measure.family_batch, WORK / "family_parts", WORK / "families.npz"
    rois = rois[:limit]
    if limit:
        parts = parts.with_name(parts.name + f"_test{limit}")
    parts.mkdir(exist_ok=True)
    chunk = 400
    jobs = [(i, rois[i:i + chunk]) for i in range(0, len(rois), chunk)]
    todo = [j for j in jobs if not (parts / f"{j[0]:06d}.npz").exists()]
    t0, done = time.time(), 0
    log(f"families {kind}:", len(rois), "crops,", len(todo), "of", len(jobs), "chunks to do")
    with Pool(workers, initializer=measure.init_worker, initargs=(pool, reserved)) as p:
        for (i, chunk_rois), res in zip(todo, p.imap(fn, [j[1] for j in todo])):
            assert [r[0] for r in res] == chunk_rois
            tmp = parts / f"{i:06d}.partial.npz"
            np.savez(tmp, roi=np.array(chunk_rois), x=np.array([r[1] for r in res]), err=np.array([r[2] for r in res]))
            tmp.replace(parts / f"{i:06d}.npz")
            done += len(res)
            if (i // chunk) % 10 == 0:
                rate = done / (time.time() - t0)
                log(f"families {kind} {done}/{sum(len(j[1]) for j in todo)} {rate:.1f}/s, {(len(rois) - done) / rate / 60:.0f} min left")
    R, X, E = [], [], []
    for i, _ in jobs:
        with np.load(parts / f"{i:06d}.npz", allow_pickle=False) as z:
            R.append(z["roi"]); X.append(z["x"]); E.append(z["err"])
    R, X, E = (np.concatenate(v) for v in (R, X, E))
    assert R.tolist() == rois
    data.assert_no_reserved(R, reserved)
    stats = {"rows": int(len(R)), "failures": int((E != "").sum()), "nan_rows": int((~np.isfinite(X).all(1)).sum()),
             "nan_per_column": {n: int((~np.isfinite(X[:, j])).sum()) for j, n in enumerate(measure.FAMILY_NAMES)}}
    if limit:
        log("test", kind, stats, "errors:", sorted(set(E[E != ""]))[:3], "sample", X[0][:4], X[0][-3:])
        return
    np.savez(final, roi=R, names=np.array(measure.FAMILY_NAMES), X=X, err=E)
    io.write_json(WORK / f"families_{kind}_stats.json", stats)
    log(f"families {kind} done", X.shape, stats["failures"], "failures", stats["nan_rows"], "nan rows", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None, int(sys.argv[3]) if len(sys.argv) > 3 else 6)
