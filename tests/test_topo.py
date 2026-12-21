import gudhi
import numpy as np
import pytest

from phinn2 import topo


def trough(n=200, t0=60, depth=-300.0, fall=6.0, rec=30.0):
    t = np.arange(n, dtype=float)
    x = np.where(t <= t0, depth * np.exp(-((t - t0) / fall) ** 2), depth * np.exp(-(t - t0) / rec))
    return x


def two_step(n=240):
    t = np.arange(n, dtype=float)
    a = -150 * np.exp(-((t - 50) / 5) ** 2)          # first main-phase step
    b = -320 * np.exp(-((t - 70) / 5) ** 2)          # second, deeper step
    rec = np.where(t > 70, -320 * np.exp(-(t - 70) / 25), 0)
    return np.minimum(a + 0 * t, np.minimum(b, rec)) + 0.0


def gudhi_sublevel(y):
    cc = gudhi.CubicalComplex(top_dimensional_cells=np.asarray(y, float))
    cc.compute_persistence()
    return np.array(sorted([tuple(p) for d, p in cc.persistence() if d == 0], key=lambda p: (p[0], p[1])))


def test_single_trough_has_only_the_essential_class():
    x = trough()
    d = topo.sublevel_persistence(x)
    assert len(d) == 1
    assert d[0, 0] == pytest.approx(-300.0)
    assert np.isinf(d[0, 1])
    assert d[0, 2] == 60
    sk = topo.skeleton(x, onset_idx=50)
    assert sk.mask.sum() == 1
    assert sk.s == pytest.approx(300.0)
    assert sk.points[0, 0] == pytest.approx(-1.0)        # depth / s
    assert sk.points[0, 2] == 10                         # 10 h after onset


def test_two_step_main_phase_gives_one_secondary_trough():
    x = two_step()
    d = topo.sublevel_persistence(x)
    fin = d[:-1]
    big = fin[(fin[:, 1] - fin[:, 0]) >= 15]
    assert len(big) == 1
    assert big[0, 0] == pytest.approx(-150.0, abs=1.0)   # first step depth
    assert big[0, 2] == 50
    assert -150 < big[0, 1] < 0                          # merges at the intervening peak
    assert d[-1, 0] == pytest.approx(-320.0, abs=1.0)
    assert d[-1, 2] == 70
    sk = topo.skeleton(x, onset_idx=40)
    assert sk.mask.sum() == 2
    assert sk.points[1, 2] == 10 and sk.points[0, 2] == 30


def test_noise_has_only_small_features():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, 500)   # range ~ 6.5 sigma < 15 nT
    d = topo.sublevel_persistence(x)
    assert np.all((d[:-1, 1] - d[:-1, 0]) < 15)
    assert topo.n_troughs(x) == 1
    # a storm buried in that noise keeps its depth and is the only big trough
    y = trough(500, 200) + x
    assert topo.n_troughs(y) == 1
    assert topo.sublevel_persistence(y)[-1, 0] == pytest.approx(y.min())


@pytest.mark.parametrize("seed", range(5))
def test_matches_gudhi_cubical(seed):
    rng = np.random.default_rng(seed)
    y = np.cumsum(rng.normal(0, 5, 300))
    mine = topo.sublevel_persistence(y)[:, :2]
    ref = gudhi_sublevel(y)
    mine = np.array(sorted(map(tuple, mine), key=lambda p: (p[0], p[1])))
    ref = ref[ref[:, 1] > ref[:, 0]]
    assert mine.shape == ref.shape
    assert np.allclose(mine, ref)


def test_extended_persistence_matches_gudhi():
    rng = np.random.default_rng(3)
    y = np.cumsum(rng.normal(0, 5, 120))
    st = gudhi.SimplexTree()
    for i, v in enumerate(y):
        st.insert([i], filtration=v)
    for i in range(len(y) - 1):
        st.insert([i, i + 1], filtration=max(y[i], y[i + 1]))
    st.extend_filtration()
    ord0, rel1, ext0, ext1 = st.extended_persistence(min_persistence=1e-9)
    ed = topo.extended_persistence(y)
    g_ord = np.array(sorted(p for d, p in ord0 if d == 0))
    assert np.allclose(np.array(sorted(map(tuple, ed.ord0[:, :2]))), g_ord)
    g_rel = np.array(sorted((max(p), min(p)) for d, p in rel1))
    assert np.allclose(np.array(sorted(map(tuple, ed.rel1[:, :2]))), g_rel)
    assert len(ext0) == 1 and len(ext1) == 0
    assert sorted(ext0[0][1]) == pytest.approx([ed.ext0[0], ed.ext0[1]])


def test_amplitude_is_kept_not_normalised():
    x = trough()
    d1 = topo.path_diagram(x)
    d2 = topo.path_diagram(2 * x)
    assert np.allclose(d2, 2 * d1)                       # scale-equivariant, not invariant
    assert topo.bottleneck(d1, d2) > 100


def test_skeleton_diagram_matches_path_diagram():
    x = two_step()
    sk = topo.skeleton(x, onset_idx=40)
    assert topo.bottleneck(sk.diagram_nT(), topo.path_diagram(x)) < 1e-9


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        topo.sublevel_persistence([1.0, np.nan, 2.0])


def test_storm_skeleton_ignores_background_outside_the_segment():
    n, onset = 336, 72
    t = np.arange(n, dtype=float)
    x = np.minimum(-150 * np.exp(-((t - 80) / 4) ** 2), -320 * np.exp(-((t - 95) / 4) ** 2))
    x = np.minimum(x, np.where(t > 95, -320 * np.exp(-(t - 95) / 25), 0))
    for c in (20, 220, 260, 300):                     # background troughs far from the storm
        x = np.minimum(x, -40 * np.exp(-((t - c) / 3) ** 2))
    assert topo.skeleton(x, onset).mask.sum() == 4    # whole window: saturated with background
    lo, hi, t0 = topo.storm_segment(x, onset)
    assert (lo, t0, hi) == (48, 95, 168)
    sk = topo.storm_skeleton(x, onset)
    assert sk.mask.sum() == 2 and sk.points.shape == (6, 3)
    assert sk.points[0, 2] == 23 and sk.points[1, 2] == 8   # times relative to onset
    assert topo.bottleneck(sk.diagram_nT(), topo.storm_diagram(x, onset)) < 1e-9
