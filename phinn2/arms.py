"""Model variants (A1-A7), training material and forecast-mode sampling.
Shared by scripts/train_arms.py and scripts/forecast_heldout.py."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import betti
from . import data as D
from . import physics, topo
from .flow import FlowConfig, PHINNFlow
from .severity import SeverityModel
from .skeleton_prior import SkeletonPrior, skeleton_tensor
from .verifier import Gates, check

STEPS = 3000
MAX_RESAMPLE = 5


@dataclass(frozen=True)
class Arm:
    name: str
    use_K: bool = True
    nu: float | None = 5.0
    marginal: str = "gpd"
    scale_s: bool = True
    obm: bool = False
    betti: bool = False
    gates: Gates = field(default_factory=Gates)


ARMS = {
    "A1": Arm("A1 full PHINN-2"),
    "A2": Arm("A2 severity-only", use_K=False, gates=Gates(topology=False)),
    "A3": Arm("A3 Gaussian base", nu=None),
    "A4": Arm("A4 no GPD marginals", marginal="identity"),
    "A5": Arm("A5 no physics gate", gates=Gates(physics=False)),
    "A6": Arm("A6 OBM backbone (driver oracle)", obm=True),
    # v1-style: no s, no K, Gaussian base, no marginals, no s-scaling, no verifier (v1 had none)
    "A7": Arm("A7 PHINN v1-style Betti", use_K=False, nu=None, marginal="identity", scale_s=False,
              betti=True, gates=Gates(False, False, False)),
}


def flow_config(arm: Arm, seed: int, steps: int = STEPS) -> FlowConfig:
    kw = dict(steps=steps, seed=seed, use_K=arm.use_K, nu=arm.nu, marginal=arm.marginal, scale_s=arm.scale_s)
    if arm.betti:
        kw.update(cond_in=betti.n_features(D.PREFIX_H), prefix_choices=(D.PREFIX_H,))
    return FlowConfig(**kw)


# ------------------------------------------------------------------ shared training material

class Material:
    """Training windows, skeletons, prior, severity model; nothing from an exclusion zone."""

    def __init__(self, path="outputs/training.npz"):
        z = np.load(D.ROOT / path, allow_pickle=True)
        self.X, self.s, self.b, self.t0 = z["X"], z["s"], z["b"], z["t0_idx"]
        self.Q, self.Qb = z["Q"], z["Qb"]
        self.onset = pd.to_datetime(z["onset"]); self.Qonset = pd.to_datetime(z["Qonset"])
        self.sq = np.maximum(-np.min(self.Q + self.Qb[:, None], axis=1), 1.0)
        self.prior, self.ks = SkeletonPrior.from_windows(self.X, self.s, t0_idx=self.t0)
        self.kq = [topo.storm_skeleton(q, D.ONSET_IDX, v) for q, v in zip(self.Q, self.sq)]
        self.Y = np.r_[self.X, self.Q]; self.S = np.r_[self.s, self.sq]; self.B = np.r_[self.b, self.Qb]
        self.K = skeleton_tensor(self.ks + self.kq)
        self.is_storm = np.r_[np.ones(len(self.X), bool), np.zeros(len(self.Q), bool)]
        self.onsets = list(self.onset) + list(self.Qonset)
        self.sev = severity_model()
        self.dst_floor = physics.dst_floor_nT()

    def obm_offsets(self, omni, scales):
        """Baseline-subtracted OBM path for each training window, or None where drivers are missing."""
        out = []
        for y, b, on in zip(self.Y, self.B, self.onsets):
            dr = physics.window_drivers(omni, on)
            out.append(None if dr is None else physics.obm_window(dr, y[0] + b, scales) - b)
        return out

    def betti_cond(self):
        return np.stack([betti.betti_vector(y[:D.PREFIX_H]) for y in self.Y])


def severity_model() -> SeverityModel:
    f = json.load(open(D.ROOT / "outputs" / "severity_fit.json"))
    m = SeverityModel(u=f["u"], xi=f["xi"], sigma=f["sigma"], rate_tail=f["rate_tail_per_year"])
    mod = D.storm_table(); mod = mod[(mod["cls"] == "moderate") & ~mod["excluded"]]
    m.body = np.sort(-mod["dst_min_nT"].to_numpy()); m.rate_body = f["rate_body_per_year"]
    return m


def train(arm_key: str, seed: int, mat: Material, steps: int = STEPS, omni=None, log=print):
    arm = ARMS[arm_key]
    f = PHINNFlow(flow_config(arm, seed, steps))
    Y, S, B, K, st = mat.Y, mat.S, mat.B, mat.K, mat.is_storm
    cond = None
    if arm.obm:
        offs = mat.obm_offsets(omni, physics.calibration_scales())
        keep = np.array([o is not None for o in offs])
        Y = np.stack([y - o for y, o, k in zip(Y, offs, keep) if k])
        S, B, K, st = S[keep], B[keep], K[keep], st[keep]
        f.n_dropped_no_drivers = int((~keep).sum())
    if arm.betti:
        cond = mat.betti_cond()
    f.fit(Y, S, B, K, is_storm=st, cond=cond, log=log)
    f.arm_key = arm_key
    return f


# ------------------------------------------------------------------ forecast-mode sampling

def forecast(arm_key: str, f: PHINNFlow, mat: Material, prefix: np.ndarray, b: float, n: int, seed: int,
             obm_offset: np.ndarray | None = None):
    """n paths over the 336-h window (baseline-subtracted nT) given ONLY the 85-h prefix.
    Returns paths, a 'flagged' mask (kept after MAX_RESAMPLE rejections) and gate pass rates."""
    arm = ARMS[arm_key]
    prefix = np.asarray(prefix, float)[:D.PREFIX_H].copy()
    rng = np.random.default_rng(seed)
    depth_seen = -(prefix + b).min()
    out = np.zeros((n, D.WIN_H)); done = np.zeros(n, bool); flagged = np.zeros(n, bool)
    first = None
    off = np.zeros(D.WIN_H) if obm_offset is None else np.asarray(obm_offset, float)
    cond = betti.betti_vector(prefix) if arm.betti else None
    for r in range(MAX_RESAMPLE + 1):
        todo = np.flatnonzero(~done)
        if not len(todo):
            break
        m = len(todo)
        s = mat.sev.sample(m, rng, at_least=max(50.0, depth_seen))
        ks = mat.prior.sample(s, rng)
        Kt = skeleton_tensor(ks)
        p = f.sample(m, s, b, Kt, prefix=prefix - off[:D.PREFIX_H], prefix_len=D.PREFIX_H, seed=seed * 100 + r,
                     cond=cond) + off[None]
        ok, res = check(p, b, s, ks, arm.gates, mat.X, mat.dst_floor)
        if first is None:
            first = {k: float(v.mean()) for k, v in res.items()} | {"all": float(ok.mean())}
        if r == MAX_RESAMPLE:                      # keep the rest, flagged
            flagged[todo[~ok]] = True
            ok = np.ones(m, bool)
        out[todo[ok]] = p[ok]; done[todo[ok]] = True
    return out, flagged, first or {}

