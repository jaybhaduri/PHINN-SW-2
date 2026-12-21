"""Fit the severity model on the training catalogue only (exclusion zones removed).
Writes outputs/severity_fit.json. No held-out minimum is used."""
import json

import numpy as np
import pandas as pd

from phinn2 import data as D
from phinn2.severity import SeverityModel, bootstrap_return_levels, gpd_fit_cov

cat = D.descriptor_catalogue()
train = cat[~cat["excluded"]]
excl_years = sum((b - a) / pd.Timedelta(days=365.25) for a, b in D.exclusion_intervals() if a.year >= 1957 and a.year <= 2025)
years = (pd.Timestamp("2026-01-01") - pd.Timestamp("1957-01-01")) / pd.Timedelta(days=365.25) - excl_years
s = -train["dst_min_nT"].to_numpy()
mod = D.storm_table(); mod = mod[(mod["cls"] == "moderate") & ~mod["excluded"]]
m, tab = bootstrap_return_levels(s, years, [10, 50, 100, 500], n_boot=2000)
m.fit(s, years, s_body=-mod["dst_min_nT"].to_numpy(), years_body=26.0)

out = dict(n_catalogue=int(len(cat)), n_train=int(len(train)), n_excluded=int(cat["excluded"].sum()),
           years=float(years), u=m.u, xi=m.xi, sigma=m.sigma, rate_tail_per_year=m.rate_tail,
           n_body=int(len(m.body)), rate_body_per_year=m.rate_body, p_tail=m.p_tail,
           record_train_nT=float(s.max()),
           return_levels=[dict(years=r[0], level_nT=r[1], lo95=r[2], hi95=r[3]) for r in tab])
for thr in (150.0,):
    mm, tt = bootstrap_return_levels(s, years, [10, 50, 100, 500], u=thr, n_boot=1000, seed=1)
    out[f"sensitivity_u{int(thr)}"] = dict(xi=mm.xi, sigma=mm.sigma, n_tail=mm.n_tail,
                                          return_levels=[dict(years=r[0], level_nT=r[1], lo95=r[2], hi95=r[3]) for r in tt])

# exploratory driver conditioning: peak V*Bs (mV/m) from onset-6 h to t0
om = pd.read_parquet(D.DATA / "snapshots" / "omni2_hourly.parquet").set_index("time")
vbs = (om["V_kms"] * (-om["Bz_gsm_nT"]).clip(lower=0) * 1e-3)
dst = D.load_dst()
z, e = [], []
for _, r in train.iterrows():
    on = D.onset_of(dst, r["t_min"])
    v = vbs.loc[on - pd.Timedelta(hours=6):r["t_min"]].dropna()
    w = vbs.loc[on - pd.Timedelta(hours=6):r["t_min"]]
    if len(v) and len(v) >= 0.7 * len(w):
        z.append(v.max()); e.append(-r["dst_min_nT"] - 100)
z, e = np.array(z), np.array(e)
ok = (e > 0) & np.isfinite(z)
out["exploratory_driver_conditioning"] = dict(covariate="max V*Bs (mV/m), onset-6h..t0", n=int(ok.sum()),
                                              **gpd_fit_cov(e[ok], z[ok]))
json.dump(out, open("outputs/severity_fit.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
