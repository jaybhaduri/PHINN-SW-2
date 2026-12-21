import numpy as np
import pytest

from phinn2.data import ONSET_IDX, WIN_H
from phinn2.skeleton_prior import SkeletonPrior, skeleton_tensor


def storm(depth, two_step, rng, mp=8):
    t = np.arange(WIN_H, dtype=float)
    t0 = ONSET_IDX + mp
    x = np.where(t <= t0, depth * np.exp(-((t - t0) / 4) ** 2), depth * np.exp(-(t - t0) / 20))
    if two_step:
        x = np.minimum(x, 0.5 * depth * np.exp(-((t - (t0 - 14)) / 3) ** 2))
    return x + rng.normal(0, 1, WIN_H)


@pytest.fixture(scope="module")
def prior():
    rng = np.random.default_rng(0)
    s = np.r_[rng.uniform(60, 120, 60), rng.uniform(150, 450, 40)]
    two = s > 140                                   # in this toy world only big storms have two steps
    X = np.array([storm(-si, tw, rng) for si, tw in zip(s, two)])
    p, ks = SkeletonPrior.from_windows(X, s)
    return p, ks, s


def test_training_skeletons_see_the_two_steps(prior):
    p, ks, s = prior
    n = np.array([k.mask.sum() for k in ks])
    assert np.all(n[s > 140] == 2) and np.all(n[s < 120] == 1)


def test_set_size_depends_on_s(prior):
    p, _, _ = prior
    rng = np.random.default_rng(1)
    small = [k.mask.sum() for k in p.sample(np.full(300, 80.0), rng)]
    big = [k.mask.sum() for k in p.sample(np.full(300, 300.0), rng)]
    assert np.mean(small) < 1.1 and np.mean(big) > 1.9


def test_scales_beyond_the_record(prior):
    p, _, s = prior
    rng = np.random.default_rng(2)
    ks = p.sample(np.full(200, 1000.0), rng)        # > 2x the training record
    depth = np.array([k.diagram_nT()[:, 0].min() for k in ks])
    assert np.median(depth) == pytest.approx(-1000, rel=0.08)
    assert all(k.mask.sum() == 2 for k in ks)       # shape borrowed from the most severe storms
    assert p.effective_n(1000.0) >= 1


def test_points_are_valid(prior):
    p, _, _ = prior
    rng = np.random.default_rng(3)
    for k in p.sample(rng.uniform(55, 900, 300), rng):
        m = k.mask > 0
        assert np.all(k.points[m, 1] >= 0)
        assert np.all(k.points[m][1:, 0] > k.points[0, 0])
        assert np.all(np.abs(k.points[m, 2]) < WIN_H)


def test_tensor_shape(prior):
    p, ks, _ = prior
    T = skeleton_tensor(ks[:5])
    assert T.shape == (5, 6, 4) and T.dtype == np.float32
