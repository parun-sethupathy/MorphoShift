"""Outer folds: StratifiedGroupKFold by day."""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def make_folds(classes, days, seed, n_splits=5):
    """Fold index (0..n_splits-1) per row. Every day sits in exactly one fold."""
    classes, days = np.asarray(classes), np.asarray(days)
    out = np.full(len(days), -1)
    sgk = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(sgk.split(np.zeros(len(days)), classes, days)):
        out[test] = k
    assert (out >= 0).all()
    check_day_integrity(days, out)
    return out


def random_day_folds(classes, days, seed, n_splits=5, lo=0.12, hi=0.28, tries=10000):
    """Run 094's random_day_split rule (run 121 Addendum A): permute the days with
    default_rng(seed), deal them to folds in turn, keep the first draw where every fold
    holds all classes and lo..hi of the rows. Returns (fold index per row, draw number)."""
    classes, days = np.asarray(classes), np.asarray(days)
    n_cls = len(np.unique(classes))
    rng = np.random.default_rng(seed)
    uniq = np.unique(days)
    for t in range(1, tries + 1):
        perm = rng.permutation(uniq)
        fold_of = {d: i % n_splits for i, d in enumerate(perm)}
        f = np.array([fold_of[d] for d in days])
        if all(len(np.unique(classes[f == k])) == n_cls and lo <= np.mean(f == k) <= hi for k in range(n_splits)):
            check_day_integrity(days, f)
            return f, t
    raise ValueError("no acceptable random day split")


def check_day_integrity(days, fold):
    days, fold = np.asarray(days), np.asarray(fold)
    for d in np.unique(days):
        if len(np.unique(fold[days == d])) != 1:
            raise ValueError(f"day {d} spans several folds")


def summarise(classes, days, fold):
    classes, days = np.asarray(classes), np.asarray(days)
    out = {}
    for k in np.unique(fold):
        m = fold == k
        u, c = np.unique(classes[m], return_counts=True)
        out[str(int(k))] = {"days": sorted(map(str, np.unique(days[m]))), "n": int(m.sum()),
                            "class_counts": {str(a): int(b) for a, b in zip(u, c)}}
    return out
