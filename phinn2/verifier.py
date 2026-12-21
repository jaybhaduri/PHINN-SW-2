"""Verifier gate (paper, Section 3.5).

topology  bottleneck distance between the generated path's storm-segment diagram and the requested
          skeleton K, at most delta * s (delta = 0.25)
physics   path finite, and minimum Dst not below the 500-year level's upper 95% limit
novelty   L-infinity distance to the nearest training window at least 10 nT
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import ONSET_IDX
from .topo import bottleneck, storm_diagram

DELTA = 0.25
NOVELTY_NT = 10.0


@dataclass
class Gates:
    topology: bool = True
    physics: bool = True
    novelty: bool = True


def nearest_linf(paths, train, chunk: int = 64) -> np.ndarray:
    """Distance (nT, L-infinity over hours) from each path to its nearest training window."""
    P = np.asarray(paths, np.float32); T = np.asarray(train, np.float32)
    out = np.empty(len(P), np.float32)
    for a in range(0, len(P), chunk):
        d = np.abs(P[a:a + chunk, None, :] - T[None]).max(-1)
        out[a:a + chunk] = d.min(1)
    return out


def check(paths, b, s, skeletons, gates: Gates, train, dst_floor: float):
    """paths: baseline-subtracted (n, 336). Returns (ok mask, dict of per-gate masks)."""
    paths = np.asarray(paths, float)
    n = len(paths)
    b = np.broadcast_to(np.asarray(b, float), (n,)); s = np.broadcast_to(np.asarray(s, float), (n,))
    res = {}
    fin = np.all(np.isfinite(paths), 1)
    if gates.topology:
        res["topology"] = np.array([
            f and bottleneck(storm_diagram(p, ONSET_IDX), k.diagram_nT()) <= DELTA * si
            for p, k, si, f in zip(paths, skeletons, s, fin)])
    if gates.physics:
        res["physics"] = fin & (np.where(fin, paths.min(1), -np.inf) + b >= dst_floor)
    if gates.novelty:
        res["novelty"] = fin & (nearest_linf(np.where(fin[:, None], paths, 0), train) >= NOVELTY_NT)
    ok = fin.copy()
    for v in res.values():
        ok &= v
    return ok, res
