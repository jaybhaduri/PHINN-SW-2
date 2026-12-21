import numpy as np
import pytest
from scipy import stats

from phinn2 import metrics as M


def crps_normal(mu, sd, y):
    z = (y - mu) / sd
    return sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def test_crps_matches_closed_form():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (20000, 3)); y = np.array([0.0, 1.0, -2.5])
    assert np.allclose(M.crps_ensemble(X, y), crps_normal(0, 1, y), atol=0.01)


def test_weighted_equals_replicated():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5, 4)); y = rng.normal(size=4); w = np.array([1, 2, 1, 3, 1.0])
    Xr = np.repeat(X, w.astype(int), 0)
    assert np.allclose(M.crps_ensemble(X, y, w), M.crps_ensemble(Xr, y))


def test_twcrps_ignores_the_body():
    y = np.array([-20.0]); a = np.full((100, 1), -30.0); b = np.full((100, 1), -60.0)
    assert M.twcrps(a, y, -100)[0] == pytest.approx(0, abs=1e-9) and M.twcrps(b, y, -100)[0] == pytest.approx(0, abs=1e-9)
    assert M.crps_ensemble(b, y)[0] > M.crps_ensemble(a, y)[0]
    deep = np.full((100, 1), -300.0)
    assert M.twcrps(deep, y, -100)[0] == pytest.approx(200)


def test_energy_and_half_recovery():
    X = np.zeros((10, 5)); y = np.zeros(5)
    assert M.tw_energy(X, y, -100) == 0
    x = np.array([0, -100, -200, -150, -90, -50.0])
    assert M.half_recovery_hour(x) == 5
    assert M.half_recovery_hour(np.array([0, -10, -20.0])) == 4
    ok, lo, hi = M.covered(5.0, np.arange(11.0))
    assert ok and 0 < lo < 1.5 and 8.5 < hi < 10   # midpoint-weighted quantiles
