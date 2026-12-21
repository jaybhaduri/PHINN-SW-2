"""Severity model for s = -min Dst (nT): empirical body below u, GPD tail above u.

Peaks-over-threshold on declustered storm minima (the catalogue is already one row per storm,
runs < 24 h apart merged). Return levels s_N = u + sigma/xi ((lambda N)^xi - 1), lambda = tail
events per year, with nonparametric bootstrap intervals.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats


def gpd_fit(exc: np.ndarray) -> tuple[float, float]:
    """MLE of (xi, sigma) for exceedances exc > 0."""
    exc = np.asarray(exc, float)
    xi, _, sigma = stats.genpareto.fit(exc, floc=0)
    return float(xi), float(sigma)


def gpd_nll_cov(theta, exc, z):
    """GPD negative log-likelihood with log sigma = a + b z (driver-conditioned scale)."""
    xi, a, b = theta
    sig = np.exp(a + b * z)
    return -stats.genpareto.logpdf(exc, xi, loc=0, scale=sig).sum()


def gpd_fit_cov(exc, z):
    """Exploratory: fit with a covariate in the scale. Returns params, LR statistic, p-value."""
    exc, z = np.asarray(exc, float), np.asarray(z, float)
    z = (z - z.mean()) / z.std()
    xi0, s0 = gpd_fit(exc)
    r = optimize.minimize(gpd_nll_cov, [xi0, np.log(s0), 0.0], args=(exc, z), method="Nelder-Mead",
                          options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
    nll0 = -stats.genpareto.logpdf(exc, xi0, loc=0, scale=s0).sum()
    lr = 2 * (nll0 - r.fun)
    return dict(xi=r.x[0], a=r.x[1], b=r.x[2], lr=float(lr), p=float(stats.chi2.sf(max(lr, 0), 1)))


@dataclass
class SeverityModel:
    u: float = 100.0
    lower: float = 50.0
    xi: float = np.nan
    sigma: float = np.nan
    rate_tail: float = np.nan      # tail storms (s > u) per year
    rate_body: float = np.nan      # body storms (lower <= s <= u) per year
    body: np.ndarray = field(default_factory=lambda: np.array([]))
    n_tail: int = 0

    def fit(self, s_tail_catalogue, years_tail: float, s_body=None, years_body: float | None = None):
        s = np.asarray(s_tail_catalogue, float)
        exc = s[s > self.u] - self.u
        self.n_tail = len(exc)
        self.xi, self.sigma = gpd_fit(exc)
        self.rate_tail = len(exc) / years_tail
        if s_body is not None:
            b = np.asarray(s_body, float)
            self.body = np.sort(b[(b >= self.lower) & (b <= self.u)])
            self.rate_body = len(self.body) / years_body
        return self

    # ---- tail
    def tail_sf(self, s):
        """P(S > s | S > u)."""
        return stats.genpareto.sf(np.asarray(s, float) - self.u, self.xi, loc=0, scale=self.sigma)

    def tail_logpdf(self, s):
        return stats.genpareto.logpdf(np.asarray(s, float) - self.u, self.xi, loc=0, scale=self.sigma)

    def return_level(self, years):
        m = self.rate_tail * np.asarray(years, float)
        if abs(self.xi) < 1e-6:
            return self.u + self.sigma * np.log(m)
        return self.u + self.sigma / self.xi * (m ** self.xi - 1)

    def return_period(self, s):
        """Years between storms at least as severe as s (s > u)."""
        return 1.0 / (self.rate_tail * self.tail_sf(s))

    # ---- full model: body + tail mixture over storms with s >= lower
    @property
    def p_tail(self) -> float:
        if not len(self.body):
            return 1.0
        return self.rate_tail / (self.rate_tail + self.rate_body)

    def logpdf(self, s):
        """Density of s over all storms with s >= lower (body: Gaussian KDE on the empirical
        moderate minima, renormalised to [lower, u])."""
        s = np.asarray(s, float)
        out = np.full(s.shape, -np.inf)
        t = s > self.u
        out[t] = np.log(self.p_tail) + self.tail_logpdf(s[t])
        if len(self.body):
            kde = stats.gaussian_kde(self.body)
            grid = np.linspace(self.lower, self.u, 400)
            z = np.trapezoid(kde(grid), grid)
            bm = (s >= self.lower) & ~t
            out[bm] = np.log(1 - self.p_tail) + np.log(kde(s[bm]) / z)
        return out

    def sample(self, n: int, rng, at_least: float | None = None, tilt: float = 0.0):
        """Draw n severities, optionally truncated to s >= at_least.
        tilt > 0 draws a share `tilt` of the tail from GPD truncated above the 50-year level
        (a tail-enriched proposal q); use logpdf/logq for the importance weights."""
        lo = self.lower if at_least is None else max(self.lower, float(at_least))
        out = np.empty(n)
        if lo > self.u:
            pt = 1.0
        else:
            body = self.body[self.body >= lo]
            mass_body = (1 - self.p_tail) * (len(body) / max(len(self.body), 1))
            pt = self.p_tail / (self.p_tail + mass_body) if (self.p_tail + mass_body) > 0 else 1.0
        is_tail = rng.random(n) < pt
        k = is_tail.sum()
        lo_t = max(lo, self.u)
        f_lo = stats.genpareto.cdf(lo_t - self.u, self.xi, scale=self.sigma)
        uu = f_lo + rng.random(k) * (1 - f_lo)
        if tilt > 0:
            hi = self.return_level(50.0)
            f_hi = max(f_lo, stats.genpareto.cdf(hi - self.u, self.xi, scale=self.sigma))
            tt = rng.random(k) < tilt
            uu[tt] = f_hi + rng.random(tt.sum()) * (1 - f_hi)
        out[is_tail] = self.u + stats.genpareto.ppf(np.clip(uu, 0, 1 - 1e-12), self.xi, scale=self.sigma)
        if (~is_tail).any():
            body = self.body[self.body >= lo]
            bw = 3.0
            out[~is_tail] = np.clip(rng.choice(body, (~is_tail).sum()) + rng.normal(0, bw, (~is_tail).sum()),
                                    lo, self.u)
        return out

    def logq_tilted(self, s, tilt: float):
        """Log density of the tilted tail proposal relative to the untilted tail (for weights
        w = p/q on tail draws): q = (1 - tilt) p + tilt p 1{s > s50} / P(S > s50)."""
        s = np.asarray(s, float)
        s50 = self.return_level(50.0)
        p_above = self.tail_sf(s50)
        ratio = (1 - tilt) + tilt * (s > s50) / p_above
        return np.log(ratio)

    def pit(self, s):
        """P(S <= s | S > u) for tail storms: uniform under a calibrated model."""
        return 1 - self.tail_sf(s)


def bootstrap_return_levels(s_catalogue, years: float, return_years, u=100.0, n_boot=2000, seed=0):
    """Point return levels and 95% nonparametric bootstrap intervals (storms resampled)."""
    rng = np.random.default_rng(seed)
    s = np.asarray(s_catalogue, float)
    m = SeverityModel(u=u).fit(s, years)
    pts = m.return_level(return_years)
    boots = []
    for _ in range(n_boot):
        bs = rng.choice(s, len(s), replace=True)
        if (bs > u).sum() < 10:
            continue
        try:
            boots.append(SeverityModel(u=u).fit(bs, years).return_level(return_years))
        except Exception:
            continue
    boots = np.array(boots)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return m, np.c_[np.asarray(return_years, float), pts, lo, hi]
