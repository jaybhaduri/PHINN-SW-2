import numpy as np
import pytest

from phinn2 import betti, physics


def test_obm_quiet_and_storm():
    n = 100
    V, P = np.full(n, 400.0), np.full(n, 2.0)
    quiet = physics.obm_dst(V, np.full(n, 2.0), P, dst0=0.0)
    assert np.all(np.abs(quiet) < 20)
    Bz = np.zeros(n); Bz[20:30] = -20
    storm = physics.obm_dst(V, Bz, P, dst0=0.0)
    assert storm.min() < -80 and 29 <= np.argmin(storm) <= 31
    assert storm[-1] > storm.min() / 2                # recovers


def test_betti_vector_shape_and_v1_degeneracy():
    rng = np.random.default_rng(0)
    v = betti.betti_vector(rng.normal(size=85))
    assert v.shape == (betti.n_features(85),) == (22,)
    # v1's problem reproduced: amplitude is erased by standardisation
    x = np.sin(np.arange(85) / 3.0)
    assert np.allclose(betti.betti_vector(x), betti.betti_vector(50 * x - 100))
