import numpy as np
import pytest
from scipy import stats

from phinn2.severity import SeverityModel, bootstrap_return_levels, gpd_fit_cov


def synth(xi=0.15, sigma=60.0, n=400, years=70.0, seed=0):
    rng = np.random.default_rng(seed)
    return 100 + stats.genpareto.rvs(xi, scale=sigma, size=n, random_state=rng), years


def test_recovers_gpd_parameters():
    s, yrs = synth(n=4000, years=700)
    m = SeverityModel().fit(s, yrs)
    assert m.xi == pytest.approx(0.15, abs=0.05)
    assert m.sigma == pytest.approx(60, rel=0.08)
    assert m.rate_tail == pytest.approx(4000 / 700)


def test_return_level_inverts_return_period():
    s, yrs = synth()
    m = SeverityModel().fit(s, yrs)
    for n in (10, 50, 100, 500):
        assert m.return_period(m.return_level(n)) == pytest.approx(n, rel=1e-6)
    assert m.return_level(500) > s.max() * 0.8          # extrapolates towards/past the record


def test_bootstrap_interval_contains_truth_and_is_ordered():
    s, yrs = synth(n=300, years=60, seed=2)
    truth = SeverityModel(xi=0.15, sigma=60.0, rate_tail=300 / 60).return_level(np.array([10, 100]))
    m, tab = bootstrap_return_levels(s, yrs, [10, 100], n_boot=400)
    assert np.all(tab[:, 2] <= tab[:, 1]) and np.all(tab[:, 1] <= tab[:, 3])
    assert np.all((tab[:, 2] <= truth) & (truth <= tab[:, 3]))


def test_pit_uniform_on_own_distribution():
    s, yrs = synth(n=3000, years=500, seed=4)
    m = SeverityModel().fit(s, yrs)
    new, _ = synth(n=2000, years=1, seed=5)
    assert stats.kstest(m.pit(new), "uniform").pvalue > 0.01


def test_sampling_truncation_and_body():
    rng = np.random.default_rng(0)
    s, yrs = synth()
    body = rng.uniform(50, 100, 300)
    m = SeverityModel().fit(s, yrs, s_body=body, years_body=26)
    x = m.sample(5000, rng)
    assert x.min() >= 50
    assert 0 < (x > 100).mean() < 1
    assert (x > 100).mean() == pytest.approx(m.p_tail, abs=0.03)
    y = m.sample(2000, rng, at_least=250)
    assert y.min() >= 250
    # logpdf integrates to ~1 over [50, inf)
    g = np.linspace(50, 5000, 200001)
    assert np.trapezoid(np.exp(m.logpdf(g)), g) == pytest.approx(1.0, abs=0.03)


def test_tilted_weights_undo_the_tilt():
    rng = np.random.default_rng(1)
    s, yrs = synth(n=2000, years=300)
    m = SeverityModel().fit(s, yrs)
    q = m.sample(200000, rng, tilt=0.5)
    w = np.exp(-m.logq_tilted(q, 0.5))
    w /= w.mean()
    s50 = m.return_level(50)
    assert np.mean(w * (q > s50)) == pytest.approx(m.tail_sf(s50), rel=0.05)
    assert (q > s50).mean() > 5 * m.tail_sf(s50)


def test_covariate_fit_detects_a_real_effect():
    rng = np.random.default_rng(3)
    z = rng.normal(size=1500)
    exc = stats.genpareto.rvs(0.1, scale=np.exp(np.log(50) + 0.4 * z), random_state=rng)
    r = gpd_fit_cov(exc, z)
    assert r["p"] < 1e-6 and r["b"] == pytest.approx(0.4, abs=0.1)
    r0 = gpd_fit_cov(exc, rng.normal(size=1500))
    assert r0["p"] > 0.001
