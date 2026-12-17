"""Macro-F1, accuracy, per-class F1, ECE, paired day-block bootstrap, fixes and breaks."""

import numpy as np


def _counts(y, p, classes):
    idx = {c: i for i, c in enumerate(classes)}
    yi = np.array([idx[v] for v in y])
    pi = np.array([idx.get(v, -1) for v in p])
    k = len(classes)
    tp = np.bincount(yi[yi == pi], minlength=k)
    fp = np.bincount(pi[(pi != yi) & (pi >= 0)], minlength=k)
    fn = np.bincount(yi[yi != pi], minlength=k)
    return tp, fp, fn


def _f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def per_class_f1(y, p, classes):
    return 100 * _f1(*_counts(y, p, classes))


def macro_f1(y, p, classes):
    return float(per_class_f1(y, p, classes).mean())


def accuracy(y, p):
    return 100 * float((np.asarray(y) == np.asarray(p)).mean())


def ece(probs, y_idx, n_bins=15):
    """Top-label expected calibration error, equal-width bins, in [0, 1]."""
    probs, y_idx = np.asarray(probs), np.asarray(y_idx)
    conf, pred = probs.max(1), probs.argmax(1)
    hit = (pred == y_idx).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(e)


def fixes_breaks(y, p_ref, p_new):
    """Fixes: ref wrong, new right. Breaks: ref right, new wrong."""
    y, a, b = map(np.asarray, (y, p_ref, p_new))
    return int(((a != y) & (b == y)).sum()), int(((a == y) & (b != y)).sum())


def paired_bootstrap(y, p_ref, p_new, days, classes, n_boot=2000, seed=42):
    """Day-block bootstrap of macro-F1(new) - macro-F1(ref); percentile 95% interval."""
    y, p_ref, p_new, days = map(np.asarray, (y, p_ref, p_new, days))
    ud, inv = np.unique(days, return_inverse=True)
    k = len(classes)
    cnt = np.zeros((2, len(ud), 3, k))
    for j, p in enumerate((p_ref, p_new)):
        for d in range(len(ud)):
            m = inv == d
            cnt[j, d] = _counts(y[m], p[m], classes)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud))
        s = np.einsum("d,jdtk->jtk", w, cnt)
        diffs[i] = 100 * (_f1(*s[1]).mean() - _f1(*s[0]).mean())
    fx, br = fixes_breaks(y, p_ref, p_new)
    return {"diff_pp": float(macro_f1(y, p_new, classes) - macro_f1(y, p_ref, classes)),
            "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5)),
            "fixes": fx, "breaks": br, "n_boot": n_boot, "seed": seed}
