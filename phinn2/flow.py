"""Heavy-tailed conditional flow-matching generator for 336-h Dst windows (paper, Section 3.4).

Each window is first multiplied by s_ref / max(s, s_floor), so the path's
depth follows the requested severity s by construction; the network is still conditioned on s.

x1 = marginal-transformed (Dst - b) window; x0 ~ Student-t(nu) i.i.d. per hour (Gaussian in the
A3 arm); x_t = (1 - t) x0 + t x1; the network regresses v = x1 - x0 given x_t, t, the masked
prefix, severity s, baseline b and (arm A1) a DeepSets embedding of the skeleton K.
Sampling: Euler, 64 steps, prefix hours overwritten by the observation at the end.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

from .data import WIN_H


# ------------------------------------------------------------------ marginal transform

@dataclass
class MarginalTransform:
    """Empirical body between quantiles q_lo and q_hi, GPD tails beyond, mapped to the
    standard Laplace scale. 'identity' mode is the A4 arm: y / scale."""
    q_lo: float = 0.02
    q_hi: float = 0.98
    mode: str = "gpd"
    scale: float = 100.0
    grid_p: np.ndarray = field(default=None, repr=False)
    grid_y: np.ndarray = field(default=None, repr=False)

    def fit(self, y):
        y = np.sort(np.asarray(y, float).ravel())
        if self.mode == "identity":
            return self
        self.grid_p = np.linspace(self.q_lo, self.q_hi, 2001)
        self.grid_y = np.quantile(y, self.grid_p)
        self.u_lo, self.u_hi = self.grid_y[0], self.grid_y[-1]
        lo_exc = self.u_lo - y[y < self.u_lo]
        hi_exc = y[y > self.u_hi] - self.u_hi
        self.xi_lo, _, self.s_lo = stats.genpareto.fit(lo_exc, floc=0)
        self.xi_hi, _, self.s_hi = stats.genpareto.fit(hi_exc, floc=0)
        return self

    @staticmethod
    def _lap(p):
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return np.where(p < 0.5, np.log(2 * p), -np.log(2 * (1 - p)))

    @staticmethod
    def _lap_inv(z):
        return np.where(z < 0, 0.5 * np.exp(z), 1 - 0.5 * np.exp(-z))

    def forward(self, y):
        y = np.asarray(y, float)
        if self.mode == "identity":
            return y / self.scale
        p = np.interp(y, self.grid_y, self.grid_p)
        lo, hi = y < self.u_lo, y > self.u_hi
        p[lo] = self.q_lo * stats.genpareto.sf(self.u_lo - y[lo], self.xi_lo, scale=self.s_lo)
        p[hi] = 1 - (1 - self.q_hi) * stats.genpareto.sf(y[hi] - self.u_hi, self.xi_hi, scale=self.s_hi)
        return self._lap(p)

    def inverse(self, z):
        z = np.asarray(z, float)
        if self.mode == "identity":
            return z * self.scale
        p = self._lap_inv(z)
        y = np.interp(p, self.grid_p, self.grid_y)
        lo, hi = p < self.q_lo, p > self.q_hi
        y[lo] = self.u_lo - stats.genpareto.isf(np.clip(p[lo] / self.q_lo, 1e-15, 1), self.xi_lo, scale=self.s_lo)
        y[hi] = self.u_hi + stats.genpareto.isf(np.clip((1 - p[hi]) / (1 - self.q_hi), 1e-15, 1), self.xi_hi, scale=self.s_hi)
        return y


# ------------------------------------------------------------------ network

class SetEncoder(nn.Module):
    """DeepSets over skeleton points (depth/s, persistence/s, time/100, mask)."""
    def __init__(self, d=64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d))
        self.rho = nn.Sequential(nn.SiLU(), nn.Linear(d, d))

    def forward(self, K):
        m = K[..., 3:4]
        h = (self.phi(K) * m).sum(1) / m.sum(1).clamp(min=1)
        return self.rho(h)


class FiLMBlock(nn.Module):
    def __init__(self, c, cond, dil=1):
        super().__init__()
        self.n1 = nn.GroupNorm(8, c)
        self.c1 = nn.Conv1d(c, c, 5, padding=2 * dil, dilation=dil)
        self.n2 = nn.GroupNorm(8, c)
        self.c2 = nn.Conv1d(c, c, 5, padding=2, dilation=1)
        self.film = nn.Linear(cond, 2 * c)

    def forward(self, x, e):
        g, b = self.film(e).unsqueeze(-1).chunk(2, 1)
        h = self.c1(nn.functional.silu(self.n1(x)))
        h = self.n2(h) * (1 + g) + b
        return x + self.c2(nn.functional.silu(h))


class Velocity(nn.Module):
    """Small 1-D U-Net (336 -> 168 -> 84 -> 42) with FiLM conditioning."""
    def __init__(self, c=64, use_K=True, cond_dim=128, cond_in=3):
        super().__init__()
        self.use_K = use_K
        self.t_emb = nn.Sequential(nn.Linear(16, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.s_emb = nn.Sequential(nn.Linear(cond_in, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        if use_K:
            self.k_enc = SetEncoder(64)
            self.k_proj = nn.Linear(64, cond_dim)
        self.inp = nn.Conv1d(4, c, 5, padding=2)
        self.d1 = FiLMBlock(c, cond_dim); self.down1 = nn.Conv1d(c, c, 4, 2, 1)
        self.d2 = FiLMBlock(c, cond_dim, 2); self.down2 = nn.Conv1d(c, c, 4, 2, 1)
        self.d3 = FiLMBlock(c, cond_dim, 2); self.down3 = nn.Conv1d(c, c, 4, 2, 1)
        self.mid = FiLMBlock(c, cond_dim, 4)
        self.up3 = nn.ConvTranspose1d(c, c, 4, 2, 1); self.u3 = FiLMBlock(c, cond_dim, 2)
        self.up2 = nn.ConvTranspose1d(c, c, 4, 2, 1); self.u2 = FiLMBlock(c, cond_dim, 2)
        self.up1 = nn.ConvTranspose1d(c, c, 4, 2, 1); self.u1 = FiLMBlock(c, cond_dim)
        self.out = nn.Conv1d(c, 1, 5, padding=2)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, xt, t, prefix, pmask, sfeat, K):
        f = torch.arange(8, device=xt.device, dtype=xt.dtype)
        tt = t[:, None] * (2.0 ** f)[None] * np.pi
        e = self.t_emb(torch.cat([tt.sin(), tt.cos()], 1)) + self.s_emb(sfeat)
        if self.use_K:
            e = e + self.k_proj(self.k_enc(K))
        pos = torch.linspace(-1, 1, xt.shape[-1], device=xt.device).expand(xt.shape[0], 1, -1)
        h = self.inp(torch.cat([xt[:, None], prefix[:, None] * pmask[:, None], pmask[:, None], pos], 1))
        h1 = self.d1(h, e)
        h2 = self.d2(self.down1(h1), e)
        h3 = self.d3(self.down2(h2), e)
        m = self.mid(self.down3(h3), e)
        u = self.u3(self.up3(m) + h3, e)
        u = self.u2(self.up2(u) + h2, e)
        u = self.u1(self.up1(u) + h1, e)
        return self.out(u)[:, 0]


def s_features(s, b):
    s = np.asarray(s, np.float32); b = np.asarray(b, np.float32)
    return np.stack([np.log(np.maximum(s, 1.0)) / np.log(100.0) - 1, s / 300.0, b / 50.0], -1).astype(np.float32)


# ------------------------------------------------------------------ training / sampling

@dataclass
class FlowConfig:
    nu: float | None = 5.0          # None -> Gaussian base (A3)
    use_K: bool = True              # False -> severity-only (A2)
    marginal: str = "gpd"           # "identity" -> A4
    steps: int = 4000
    batch: int = 64
    lr: float = 2e-3
    storm_share: float = 0.5
    prefix_choices: tuple = (0, 72, 85, 96, 120)
    channels: int = 64
    ode_steps: int = 64
    seed: int = 0
    scale_s: bool = True            # severity-equivariant: model (Dst - b) * s_ref / max(s, s_floor)
    s_ref: float = 100.0
    s_floor: float = 20.0
    cond_in: int = 3                # size of the conditioning vector (3 = s features; A7: Betti vector)


def base_noise(shape, nu, gen):
    """Gaussian (nu None) or Student-t(nu) noise, all drawn from the seeded generator `gen`.
    Integer nu: chi-square as a sum of nu squared normals (reproducible from the seed)."""
    g = torch.randn(shape, generator=gen)
    if nu is None:
        return g
    k = int(round(nu))
    if abs(nu - k) > 1e-9 or k < 1:
        raise ValueError("Student-t base needs an integer nu")
    v = (torch.randn(tuple(shape) + (k,), generator=gen) ** 2).sum(-1)
    return g / torch.sqrt(v / k)


class PHINNFlow:
    def factor(self, s):
        """Multiplier applied to Dst - b before the marginal transform (1 when not scaling)."""
        s = np.asarray(s, float)
        if not self.cfg.scale_s:
            return np.ones_like(s)
        return self.cfg.s_ref / np.maximum(s, self.cfg.s_floor)

    def __init__(self, cfg: FlowConfig):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.net = Velocity(cfg.channels, cfg.use_K, cond_in=cfg.cond_in)
        self.mt = MarginalTransform(mode=cfg.marginal)

    def fit(self, Y, s, b, K, is_storm=None, cond=None, log_every=500, log=print):
        """Y (n, 336) baseline-subtracted windows; s, b (n,); K (n, M+1, 4) skeleton tensor.
        is_storm marks storm windows for batch balancing (s >= 50)."""
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        gen = torch.Generator().manual_seed(cfg.seed)
        Y = np.asarray(Y, float) * self.factor(s)[:, None]
        self.mt.fit(Y)
        Z = torch.tensor(self.mt.forward(Y), dtype=torch.float32)
        S = torch.tensor(s_features(s, b) if cond is None else np.asarray(cond, np.float32))
        Kt = torch.tensor(K, dtype=torch.float32)
        is_storm = np.asarray(s) >= 50 if is_storm is None else np.asarray(is_storm, bool)
        storm = np.flatnonzero(is_storm); quiet = np.flatnonzero(~is_storm)
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.steps, pct_start=max(0.05, 3 / cfg.steps))
        self.losses = []
        for it in range(cfg.steps):
            ns = int(cfg.batch * cfg.storm_share) if len(quiet) else cfg.batch
            idx = np.r_[rng.choice(storm, ns), rng.choice(quiet, cfg.batch - ns)] if len(quiet) else rng.choice(storm, cfg.batch)
            x1 = Z[idx]
            x0 = base_noise(x1.shape, cfg.nu, gen)
            t = torch.rand(len(idx), generator=gen)
            xt = (1 - t[:, None]) * x0 + t[:, None] * x1
            L = rng.choice(cfg.prefix_choices, len(idx))
            pm = (torch.arange(WIN_H)[None] < torch.tensor(L)[:, None]).float()
            v = self.net(xt, t, x1, pm, S[idx], Kt[idx])
            loss = ((v - (x1 - x0)) ** 2).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step(); sched.step()
            self.losses.append(loss.item())
            if log and (it % log_every == 0 or it == cfg.steps - 1):
                log(f"  step {it:5d}  loss {np.mean(self.losses[-log_every:]):.4f}")
        return self

    @torch.no_grad()
    def sample(self, n, s, b, K, prefix=None, prefix_len=0, seed=0, cond=None):
        """n paths (nT, baseline-subtracted). s, b scalars or (n,); K (n, M+1, 4)."""
        gen = torch.Generator().manual_seed(seed)
        s = np.broadcast_to(np.asarray(s, float), (n,)); b = np.broadcast_to(np.asarray(b, float), (n,))
        S = torch.tensor(s_features(s, b) if cond is None
                         else np.broadcast_to(np.asarray(cond, np.float32), (n, self.cfg.cond_in)).copy())
        Kt = torch.tensor(K, dtype=torch.float32)
        fac = self.factor(s)
        pz = torch.zeros(n, WIN_H)
        if prefix is not None and prefix_len:
            pre = np.asarray(prefix, float)[None, :prefix_len] * fac[:, None]
            pz[:, :prefix_len] = torch.tensor(self.mt.forward(pre), dtype=torch.float32)
        pm = (torch.arange(WIN_H)[None] < prefix_len).float().expand(n, -1)
        x = base_noise((n, WIN_H), self.cfg.nu, gen)
        self.net.eval()
        dt = 1.0 / self.cfg.ode_steps
        for k in range(self.cfg.ode_steps):
            t = torch.full((n,), k * dt)
            x = x + dt * self.net(x, t, pz, pm, S, Kt)
        self.net.train()
        y = self.mt.inverse(x.numpy()) / fac[:, None]
        if prefix is not None and prefix_len:
            y[:, :prefix_len] = np.asarray(prefix)[:prefix_len]
        return y
