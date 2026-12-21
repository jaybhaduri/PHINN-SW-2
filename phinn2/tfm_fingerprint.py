"""TimesFM Solar Storm Test fingerprint, copied unchanged from jaybhaduri/Timesfm-Solar-Storm-Test
at 9c761959265a12ab143ed800ecef30395466120f (src/storm/topology.py), for the P1 shape share."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def persistence_0d(y: np.ndarray) -> np.ndarray:
    """Sublevel-set 0-dim persistence of a 1-D sequence (union-find, elder rule).
    The essential class is closed at max(y) so every pair is finite."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    parent = np.full(n, -1)
    birth = np.empty(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    for i in np.argsort(y, kind="stable"):
        parent[i] = i
        birth[i] = y[i]
        for j in (i - 1, i + 1):
            if 0 <= j < n and parent[j] != -1:
                ri, rj = find(i), find(j)
                if ri == rj:
                    continue
                old, young = (ri, rj) if (birth[ri], ri) < (birth[rj], rj) else (rj, ri)
                if y[i] > birth[young]:
                    pairs.append((birth[young], y[i]))
                parent[young] = old
    pairs.append((y.min(), y.max()))
    return np.array(pairs, dtype=float)


def wasserstein1(a: np.ndarray, b: np.ndarray) -> float:
    n, m = len(a), len(b)
    if n + m == 0:
        return 0.0
    c = np.zeros((n + m, n + m))
    if n and m:
        c[:n, :m] = np.maximum(np.abs(a[:, None, 0] - b[None, :, 0]),
                               np.abs(a[:, None, 1] - b[None, :, 1]))
    if n:
        c[:n, m:] = ((a[:, 1] - a[:, 0]) / 2)[:, None]
    if m:
        c[n:, :m] = ((b[:, 1] - b[:, 0]) / 2)[None, :]
    r, k = linear_sum_assignment(c)
    return float(c[r, k].sum())


def prepare(window: np.ndarray, prefix: np.ndarray, smooth: int) -> np.ndarray:
    """Trailing mean of length `smooth` in nT, using the last smooth-1 observed values
    before the window as prefix."""
    full = np.concatenate([np.asarray(prefix, float)[-(smooth - 1):], np.asarray(window, float)])
    k = np.ones(smooth) / smooth
    return np.convolve(full, k, mode="valid")


def simplify(diagram: np.ndarray, eps: float) -> np.ndarray:
    """Drop features with persistence below eps (noise), always keeping the essential
    pair (the last row)."""
    keep = (diagram[:, 1] - diagram[:, 0]) >= eps
    keep[-1] = True
    return diagram[keep]


class Fingerprint:
    def __init__(self, window, prefix, smooth, eps=0.0):
        z = prepare(window, prefix, smooth)
        self.range = float(z.max() - z.min())
        self.sub = simplify(persistence_0d(z), eps)
        self.sup = simplify(persistence_0d(-z), eps)

    def distance(self, other: "Fingerprint") -> float:
        return wasserstein1(self.sub, other.sub) + wasserstein1(self.sup, other.sup)


def distances_to(real: Fingerprint, paths: np.ndarray, prefix, smooth, eps) -> np.ndarray:
    return np.array([real.distance(Fingerprint(p, prefix, smooth, eps)) for p in paths])


def noise_replicates(real: np.ndarray, pre_event: np.ndarray, n: int, rng) -> np.ndarray:
    """Replicates of the observed window: its centred 7-h trend plus hourly residuals
    (pre-event value minus its centred 7-h mean) resampled from the pre-event period."""
    import pandas as pd
    trend = pd.Series(real).rolling(7, center=True, min_periods=1).mean().to_numpy()
    pe = pd.Series(pre_event)
    resid = (pe - pe.rolling(7, center=True, min_periods=1).mean()).dropna().to_numpy()
    return trend[None, :] + rng.choice(resid, size=(n, len(real)))


def half_recovery_hour(x: np.ndarray) -> int:
    """First hour (1-based) after the window minimum at which the series is back at or above
    half the minimum (Dst negative); len+1 if it never is."""
    x = np.asarray(x, float)
    m = int(np.argmin(x))
    target = x[m] / 2.0
    hit = np.nonzero(x[m:] >= target)[0]
    return int(m + hit[0] + 1) if len(hit) else len(x) + 1
