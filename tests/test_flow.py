import numpy as np
import pytest
import torch
from scipy import stats

from phinn2.data import WIN_H
from phinn2.flow import FlowConfig, MarginalTransform, PHINNFlow, base_noise


def sample_y(n=200000, seed=0):
    rng = np.random.default_rng(seed)
    return np.r_[rng.normal(-10, 12, n), -40 - stats.genpareto.rvs(0.2, scale=40, size=n // 20, random_state=rng)]


def test_marginal_round_trip_and_tails():
    y = sample_y()
    mt = MarginalTransform().fit(y)
    q = np.r_[np.linspace(-300, 60, 500)]
    assert np.allclose(mt.inverse(mt.forward(q)), q, atol=1e-6 * 300 + 1e-3)
    z = mt.forward(y)
    assert abs(np.median(z)) < 0.05 and stats.kstest(z, "laplace").statistic < 0.01
    # far lower-tail draws go beyond the training record (GPD tail, not clipped)
    assert mt.inverse(np.array([-30.0]))[0] < y.min()
    assert mt.xi_lo > 0


def test_identity_mode_is_a4():
    mt = MarginalTransform(mode="identity").fit([1.0])
    assert mt.forward(np.array([-250.0]))[0] == -2.5 and mt.inverse(np.array([-2.5]))[0] == -250


def test_student_t_base_is_heavier_than_gaussian():
    g = torch.Generator().manual_seed(0)
    t = base_noise((200000,), 5.0, g).numpy()
    n = base_noise((200000,), None, g).numpy()
    assert stats.kurtosis(t) > 3 and abs(stats.kurtosis(n)) < 0.1


@pytest.mark.parametrize("use_K", [True, False])
def test_smoke_train_and_sample(use_K):
    rng = np.random.default_rng(0)
    n = 32
    Y = rng.normal(0, 10, (n, WIN_H)); Y[:16, 80:100] -= 150
    s = np.r_[np.full(16, 160.0), np.full(16, 20.0)]
    K = np.zeros((n, 4, 4), np.float32); K[:, 0, 3] = 1
    f = PHINNFlow(FlowConfig(steps=20, batch=8, use_K=use_K, channels=16, ode_steps=4)).fit(Y, s, np.zeros(n), K, log=None)
    out = f.sample(5, 160.0, 0.0, K[:5], prefix=Y[0], prefix_len=85, seed=1)
    assert out.shape == (5, WIN_H) and np.all(np.isfinite(out))
    assert np.allclose(out[:, :85], Y[0, :85])


def test_depth_scales_with_s_by_construction():
    """D2: at initialisation the velocity is exactly zero, so the output is the inverse-transformed
    noise times s / s_ref: doubling s doubles the path."""
    rng = np.random.default_rng(0)
    Y = rng.normal(0, 10, (16, WIN_H)); s = np.full(16, 100.0)
    K = np.zeros((16, 6, 4), np.float32); K[:, 0, 3] = 1
    f = PHINNFlow(FlowConfig(steps=4, batch=4, channels=16, ode_steps=2, lr=0.0))
    f.mt.fit(Y)                                       # no training: zero-initialised output layer
    a = f.sample(3, 200.0, 0.0, K[:3], seed=5)
    b = f.sample(3, 800.0, 0.0, K[:3], seed=5)
    assert np.allclose(b, 4 * a)
    off = PHINNFlow(FlowConfig(scale_s=False, channels=16, ode_steps=2)); off.mt.fit(Y)
    assert np.allclose(off.sample(3, 200.0, 0.0, K[:3], seed=5), off.sample(3, 800.0, 0.0, K[:3], seed=5))


def test_prefix_is_kept_in_nT_when_scaling():
    rng = np.random.default_rng(1)
    Y = rng.normal(0, 10, (16, WIN_H)); Y[:8, 80:90] -= 200
    s = np.r_[np.full(8, 210.0), np.full(8, 25.0)]
    K = np.zeros((16, 6, 4), np.float32); K[:, 0, 3] = 1
    f = PHINNFlow(FlowConfig(steps=10, batch=4, channels=16, ode_steps=2)).fit(Y, s, np.zeros(16), K, log=None)
    out = f.sample(4, np.array([210.0, 300, 500, 800]), 0.0, K[:4], prefix=Y[0], prefix_len=85, seed=2)
    assert np.allclose(out[:, :85], Y[0, :85])
