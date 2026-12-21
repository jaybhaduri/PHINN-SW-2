"""Sublevel-set and extended persistence of a 1-D signal, and the event skeleton K.

A storm in Dst is a trough. The 0-dim sublevel-set filtration of the raw signal (baseline
subtracted, never rescaled per window) keeps its amplitude: the essential class is born at the
storm minimum, and each finite pair is a secondary trough (birth = its depth) that merges into a
deeper one at the intervening peak (death). Extended persistence of a path graph adds the
superlevel pairs (peaks) and closes the essential class at the global maximum.

All routines are O(T log T) (sort plus union-find).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _h0_pairs(y: np.ndarray):
    """0-dim sublevel persistence by union-find with the elder rule.

    Returns a list of (birth, death, birth_idx, death_idx) for finite pairs with death > birth,
    and the index of the global minimum (the essential class)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    parent = np.full(n, -1)
    root_min = np.arange(n)          # index of the minimum of each component (valid at roots)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    for i in np.argsort(y, kind="stable"):
        parent[i] = i
        for j in (i - 1, i + 1):
            if 0 <= j < n and parent[j] != -1:
                ri, rj = find(i), find(j)
                if ri == rj:
                    continue
                mi, mj = root_min[ri], root_min[rj]
                # elder rule: the component with the lower minimum survives (ties: lower index)
                old, young = (ri, rj) if (y[mi], mi) <= (y[mj], mj) else (rj, ri)
                ym = root_min[young]
                if y[i] > y[ym]:
                    pairs.append((y[ym], y[i], int(ym), int(i)))
                parent[young] = old
    return pairs, int(np.argmin(y))


def sublevel_persistence(y) -> np.ndarray:
    """Sublevel 0-dim diagram as an array (k, 4): birth, death, birth_idx, death_idx.
    The last row is the essential class with death = inf and death_idx = -1."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("need a non-empty 1-D signal")
    if not np.all(np.isfinite(y)):
        raise ValueError("signal has non-finite values; fill gaps before computing persistence")
    pairs, imin = _h0_pairs(y)
    pairs.sort(key=lambda p: -(p[1] - p[0]))
    pairs.append((y[imin], np.inf, imin, -1))
    return np.array(pairs, dtype=float)


@dataclass
class ExtendedDiagram:
    ord0: np.ndarray   # sublevel finite pairs (trough birth, merge level, birth_idx, death_idx)
    rel1: np.ndarray   # superlevel finite pairs as (peak value, merge level, peak_idx, merge_idx)
    ext0: np.ndarray   # (global min, global max, argmin, argmax)


def extended_persistence(y) -> ExtendedDiagram:
    """Extended persistence of the path graph with vertex values y.

    For a path (a tree) there is no Ext1. Ord0 = sublevel finite pairs; Rel1 = superlevel
    finite pairs, reported in original units (peak value > merge level); Ext0 = the pair
    (global min, global max)."""
    y = np.asarray(y, dtype=float)
    sub = sublevel_persistence(y)
    sup = sublevel_persistence(-y)
    rel = sup[:-1].copy()
    rel[:, :2] = -rel[:, :2]
    return ExtendedDiagram(ord0=sub[:-1], rel1=rel,
                           ext0=np.array([y.min(), y.max(), int(np.argmin(y)), int(np.argmax(y))]))


# ------------------------------------------------------------------ event skeleton K

M_SECONDARY = 3
EPS_NT = 15.0


@dataclass
class Skeleton:
    """Event skeleton: the essential trough plus up to M secondary troughs.

    points[:, 0] birth depth / s   (depth relative to baseline, negative for troughs)
    points[:, 1] persistence / s   (essential: (max - min) / s over the window)
    points[:, 2] birth time relative to onset, hours
    mask[i] = 1 if point i is present. Row 0 is the essential trough."""
    points: np.ndarray
    mask: np.ndarray
    s: float

    def diagram_nT(self) -> np.ndarray:
        """(birth, death) in nT of the present points, for bottleneck comparisons."""
        p = self.points[self.mask > 0]
        b = p[:, 0] * self.s
        return np.c_[b, b + p[:, 1] * self.s]


def skeleton(x, onset_idx: int, s: float | None = None, eps: float = EPS_NT,
             m: int = M_SECONDARY) -> Skeleton:
    """Skeleton of a baseline-subtracted window x (nT). s defaults to -min(x)."""
    x = np.asarray(x, dtype=float)
    d = sublevel_persistence(x)
    if s is None:
        s = float(-x.min())
    s = max(float(s), 1.0)
    pts = np.zeros((m + 1, 3))
    mask = np.zeros(m + 1)
    ess = d[-1]
    pts[0] = [ess[0] / s, (x.max() - ess[0]) / s, ess[2] - onset_idx]
    mask[0] = 1
    fin = d[:-1]
    fin = fin[(fin[:, 1] - fin[:, 0]) >= eps][:m]
    for k, p in enumerate(fin, start=1):
        pts[k] = [p[0] / s, (p[1] - p[0]) / s, p[2] - onset_idx]
        mask[k] = 1
    return Skeleton(points=pts, mask=mask, s=s)


def path_diagram(x, eps: float = EPS_NT) -> np.ndarray:
    """(birth, death) diagram in nT of a path, essential closed at max, features >= eps."""
    x = np.asarray(x, dtype=float)
    d = sublevel_persistence(x)
    fin = d[:-1]
    fin = fin[(fin[:, 1] - fin[:, 0]) >= eps]
    return np.r_[fin[:, :2], [[x.min(), x.max()]]]


def bottleneck(a: np.ndarray, b: np.ndarray) -> float:
    """Bottleneck distance between two finite (birth, death) diagrams."""
    import gudhi
    return float(gudhi.bottleneck_distance(np.asarray(a, float), np.asarray(b, float)))


def n_troughs(x, eps: float = EPS_NT) -> int:
    """Number of troughs with persistence >= eps, counting the essential one."""
    return len(path_diagram(x, eps))


# ------------------------------------------------------------------ storm-segment skeleton (paper, Section 3.2)

SEG_PRE_H = 24       # segment starts onset - 24 h
SEG_POST_H = 72      # and ends t0 + 72 h
SEG_SEARCH_H = 120   # t0 of an unlabelled path: its minimum in onset - 24 h .. onset + 120 h
M_STORM = 5


def storm_segment(x, onset_idx: int, t0_idx: int | None = None) -> tuple[int, int, int]:
    """(lo, hi, t0_idx) of the storm segment x[lo:hi] = onset - 24 h .. t0 + 72 h inclusive."""
    x = np.asarray(x, dtype=float)
    lo = max(0, onset_idx - SEG_PRE_H)
    if t0_idx is None:
        t0_idx = lo + int(np.argmin(x[lo:onset_idx + SEG_SEARCH_H + 1]))
    hi = min(len(x), int(t0_idx) + SEG_POST_H + 1)
    return lo, hi, int(t0_idx)


def storm_skeleton(x, onset_idx: int, s: float | None = None, t0_idx: int | None = None,
                   eps: float = EPS_NT, m: int = M_STORM) -> Skeleton:
    """Skeleton K on the storm segment (times still relative to onset)."""
    lo, hi, _ = storm_segment(x, onset_idx, t0_idx)
    return skeleton(np.asarray(x, float)[lo:hi], onset_idx - lo, s, eps, m)


def storm_diagram(x, onset_idx: int, t0_idx: int | None = None, eps: float = EPS_NT) -> np.ndarray:
    """Segment diagram of a (generated) path, for the verifier's bottleneck check."""
    lo, hi, _ = storm_segment(x, onset_idx, t0_idx)
    return path_diagram(np.asarray(x, float)[lo:hi], eps)
