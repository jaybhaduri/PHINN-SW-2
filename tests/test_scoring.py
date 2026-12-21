"""Scoring code on training/synthetic inputs only (never a held-out event)."""
import importlib.util

import numpy as np
import pytest

from phinn2 import data as D

spec = importlib.util.spec_from_file_location("forecast_heldout", D.ROOT / "scripts" / "forecast_heldout.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
needs = pytest.mark.skipif(not (D.ROOT / "outputs" / "training.npz").exists(), reason="no training material")


def test_block_boot_zero_and_shift():
    rng = np.random.default_rng(0)
    est, lo, hi = S.block_boot([np.zeros(168)] * 5, rng, n_boot=50)
    assert est == lo == hi == 0
    est, lo, hi = S.block_boot([np.full(168, -1.0) + rng.normal(0, .1, 168) for _ in range(5)], rng, n_boot=200)
    assert hi < 0 and lo < est < hi


@needs
def test_event_metrics_on_a_training_storm():
    z = np.load(D.ROOT / "outputs" / "training.npz")
    x, b = z["X"][10], z["b"][10]
    obs = x[D.PREFIX_H:D.PREFIX_H + D.HORIZON_H] + b
    inp = dict(obs=obs, cond=x[D.PRE_H:D.PREFIX_H] + b)
    rng = np.random.default_rng(1)
    paths = obs[None] + rng.normal(0, 5, (50, D.HORIZON_H))
    m = S.event_metrics(paths, inp, tau=50.0)
    assert m["min_covered"] and m["P1"] > 0.9 and m["twcrps100"] >= 0
    bad = S.event_metrics(paths + 300, inp, tau=50.0)
    assert not bad["min_covered"] and bad["crps"] > m["crps"]


