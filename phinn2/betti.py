"""PHINN v1-style conditioning (arm A7): single-scale Rips Betti counts of the standardised,
delay-embedded prefix, in sliding sub-windows. Deliberately reproduces v1's choices
(per-window standardisation, d = 3, one median epsilon) as the comparison arm."""
from __future__ import annotations

import numpy as np
from ripser import ripser

SUB_H, STEP_H, DIM = 24, 6, 3


def acf_tau(x, max_tau: int = 6) -> int:
    x = np.asarray(x, float) - np.mean(x)
    if np.allclose(x, 0):
        return 1
    ac = np.correlate(x, x, "full")[len(x) - 1:] / np.dot(x, x)
    below = np.nonzero(ac < 1 / np.e)[0]
    return int(np.clip(below[0] if len(below) else max_tau, 1, max_tau))


def embed(x, d: int, tau: int):
    n = len(x) - (d - 1) * tau
    return np.stack([x[i * tau:i * tau + n] for i in range(d)], 1)


def betti_at_median(cloud):
    from scipy.spatial.distance import pdist
    eps = float(np.median(pdist(cloud)))
    dg = ripser(cloud, maxdim=1)["dgms"]
    return [int(np.sum((d[:, 0] <= eps) & (d[:, 1] > eps))) for d in dg]


def betti_vector(prefix) -> np.ndarray:
    """(2 x n_sub,) float32: beta0/10 and beta1 per 24-h sub-window, step 6 h, of the
    standardised prefix."""
    x = np.asarray(prefix, float)
    sd = x.std()
    z = (x - x.mean()) / (sd if sd > 1e-9 else 1.0)
    tau = acf_tau(z)
    b0, b1 = [], []
    for a in range(0, len(z) - SUB_H + 1, STEP_H):
        c = embed(z[a:a + SUB_H], DIM, tau)
        k0, k1 = betti_at_median(c)
        b0.append(k0 / 10.0); b1.append(float(k1))
    return np.array(b0 + b1, np.float32)


def n_features(prefix_len: int) -> int:
    return 2 * ((prefix_len - SUB_H) // STEP_H + 1)
