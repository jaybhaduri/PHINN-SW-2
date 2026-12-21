"""Skeleton prior p(K | s): a kernel-conditional set sampler over diagram points.

With about 200 training storms a learned set-valued flow would mostly memorise, so the prior is
non-parametric (paper, Section 3.3): a training storm is drawn with probability proportional to a
Gaussian kernel in log s, its skeleton (set size and s-scaled points) is copied and jittered.
Points are stored in units of s, so a severity beyond the record gets the shape of the most
severe storms at the new amplitude.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import ONSET_IDX, PRE_H, WIN_H
from .topo import Skeleton, storm_skeleton


@dataclass
class SkeletonPrior:
    jitter_scaled: float = 0.03     # jitter on depth/s and persistence/s
    jitter_hours: float = 2.0
    bandwidth: float | None = None  # in log s; Silverman's rule if None

    def fit(self, skeletons: list[Skeleton], s):
        self.P = np.stack([k.points for k in skeletons])
        self.Mk = np.stack([k.mask for k in skeletons])
        self.logs = np.log(np.asarray(s, float))
        if self.bandwidth is None:
            n = len(self.logs)
            self.bandwidth = 1.06 * self.logs.std() * n ** (-1 / 5)
        return self

    @classmethod
    def from_windows(cls, X, s, onset_idx: int = ONSET_IDX, t0_idx=None, **kw):
        """Storm-segment skeletons ; t0_idx per window, or None for each
        window's minimum in onset - 24 h .. onset + 120 h."""
        t0s = [None] * len(X) if t0_idx is None else list(t0_idx)
        ks = [storm_skeleton(x, onset_idx, si, t0) for x, si, t0 in zip(X, s, t0s)]
        return cls(**kw).fit(ks, s), ks

    def weights(self, s_new: float) -> np.ndarray:
        w = np.exp(-0.5 * ((np.log(s_new) - self.logs) / self.bandwidth) ** 2)
        if w.sum() < 1e-300:                     # far outside: nearest storm in log s
            w = np.zeros_like(w); w[np.argmin(np.abs(np.log(s_new) - self.logs))] = 1
        return w / w.sum()

    def effective_n(self, s_new: float) -> float:
        w = self.weights(s_new)
        return float(1 / np.sum(w ** 2))

    def sample(self, s_new, rng) -> list[Skeleton]:
        out = []
        for s in np.atleast_1d(np.asarray(s_new, float)):
            i = rng.choice(len(self.logs), p=self.weights(s))
            p, m = self.P[i].copy(), self.Mk[i].copy()
            k = m > 0
            p[k, :2] += rng.normal(0, self.jitter_scaled, (k.sum(), 2))
            p[k, 2] = np.round(p[k, 2] + rng.normal(0, self.jitter_hours, k.sum()))
            p[:, 1] = np.clip(p[:, 1], 0, None)
            p[k, 2] = np.clip(p[k, 2], -PRE_H, WIN_H - PRE_H - 1)
            # the essential trough stays the deepest point
            if k[1:].any():
                p[1:, 0] = np.where(k[1:], np.maximum(p[1:, 0], p[0, 0] + 1e-3), 0)
            out.append(Skeleton(points=p, mask=m, s=float(s)))
        return out


def skeleton_tensor(ks: list[Skeleton]):
    """(n, M+1, 4) array: depth/s, persistence/s, time/100 h, mask; for the flow's set encoder."""
    P = np.stack([k.points for k in ks]).astype(np.float32)
    M = np.stack([k.mask for k in ks]).astype(np.float32)
    P[..., 2] /= 100.0
    return np.concatenate([P * M[..., None], M[..., None]], axis=-1)
