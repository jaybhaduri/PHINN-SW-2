"""Tail-aware scores (paper, Section 4.3)."""
from __future__ import annotations

import numpy as np


def _w(n, w):
    w = np.full(n, 1.0 / n) if w is None else np.asarray(w, float) / np.sum(w)
    return w


def crps_ensemble(X, y, w=None):
    """Weighted-ensemble CRPS per column. X (n, T) paths, y (T,) observed."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    w = _w(len(X), w)
    t1 = np.einsum("i,it->t", w, np.abs(X - y[None]))
    order = np.argsort(X, axis=0)
    Xs = np.take_along_axis(X, order, 0); ws = w[order]
    # E|X - X'| = 2 sum_i w_i x_(i) (2 F_i - w_i - 1), F_i = cumulative weight up to i
    F = np.cumsum(ws, 0)
    t2 = 2 * np.sum(ws * Xs * (2 * F - ws - 1), 0)
    return t1 - 0.5 * t2


def twcrps(X, y, t, w=None):
    """Threshold-weighted CRPS for the lower tail: chaining v(z) = min(z, t)."""
    return crps_ensemble(np.minimum(X, t), np.minimum(y, t), w)


def tw_energy(X, y, t, w=None, max_pairs=200000, seed=0):
    """Threshold-weighted energy score (beta = 1) on v(x) = min(x, t), whole path as a vector."""
    V = np.minimum(np.asarray(X, float), t); vy = np.minimum(np.asarray(y, float), t)
    w = _w(len(V), w)
    t1 = np.sum(w * np.linalg.norm(V - vy[None], axis=1))
    n = len(V)
    rng = np.random.default_rng(seed)
    if n * n <= max_pairs:
        D = np.linalg.norm(V[:, None] - V[None], axis=2)
        t2 = w @ D @ w
    else:
        i = rng.choice(n, max_pairs, p=w); j = rng.choice(n, max_pairs, p=w)
        t2 = np.mean(np.linalg.norm(V[i] - V[j], axis=1))
    return float(t1 - 0.5 * t2)


def wquantile(x, q, w=None):
    x = np.asarray(x, float); w = _w(len(x), w)
    o = np.argsort(x); c = np.cumsum(w[o]) - 0.5 * w[o]
    return np.interp(q, c, x[o])


def half_recovery_hour(x):
    """TimesFM S1 rule: first hour (1-based) after the window minimum with Dst >= min/2; len+1 if never."""
    x = np.asarray(x, float); m = int(np.argmin(x)); hit = np.nonzero(x[m:] >= x[m] / 2.0)[0]
    return int(m + hit[0] + 1) if len(hit) else len(x) + 1


def covered(value, sample, w=None, band=(0.1, 0.9)):
    lo, hi = wquantile(sample, band[0], w), wquantile(sample, band[1], w)
    return bool(lo <= value <= hi), float(lo), float(hi)
