import numpy as np
import pytest

from phinn2 import data as D
from phinn2 import topo
from phinn2.verifier import Gates, check, nearest_linf

needs = pytest.mark.skipif(not (D.ROOT / "outputs" / "training.npz").exists(), reason="run scripts/build_training.py")


def storm(depth, n=D.WIN_H):
    t = np.arange(n, dtype=float); t0 = D.ONSET_IDX + 6
    return np.where(t <= t0, depth * np.exp(-((t - t0) / 4) ** 2), depth * np.exp(-(t - t0) / 20))


def test_gates():
    train = np.stack([storm(-100), storm(-200)])
    k = topo.storm_skeleton(storm(-300), D.ONSET_IDX, 300)
    paths = np.stack([storm(-300), storm(-200), storm(-300) - 2000 * (np.arange(D.WIN_H) == 90), storm(-300)])
    paths[3, 150] = np.nan
    ok, res = check(paths, 0.0, 300.0, [k] * 4, Gates(), train, dst_floor=-1423)
    assert list(ok) == [True, False, False, False]
    assert not res["novelty"][1] and not res["physics"][2] and not res["topology"][1]
    assert nearest_linf(train[:1], train)[0] == 0


@needs
def test_arms_smoke():
    from phinn2 import arms, physics
    mat = arms.Material()
    omni = physics.load_omni()
    i = next(j for j in range(len(mat.X)) if physics.window_drivers(omni, mat.onset[j]) is not None)
    prefix = mat.X[i][:D.PREFIX_H]
    for key in ("A1", "A2", "A6", "A7"):
        f = arms.train(key, 0, mat, steps=4, omni=omni, log=None)
        off = None
        if key == "A6":
            dr = physics.window_drivers(omni, mat.onset[i])
            off = physics.obm_window(dr, mat.X[i][0] + mat.b[i], physics.calibration_scales()) - mat.b[i]
        p, flagged, rates = arms.forecast(key, f, mat, prefix, mat.b[i], n=6, seed=1, obm_offset=off)
        assert p.shape == (6, D.WIN_H) and np.all(np.isfinite(p))
        assert np.allclose(p[:, :D.PREFIX_H], prefix)
