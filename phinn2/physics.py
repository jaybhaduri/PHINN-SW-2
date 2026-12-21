"""O'Brien-McPherron backbone (arm A6) and the physics gate.

obm_dst is copied unchanged from the Space Weather paper's code (storm-catalogue-topology,
phinn_sw/physics.py, gate 2). A6 uses OBSERVED OMNI drivers over the whole window: a driver
oracle, reported separately and never used in a verdict (paper, Section 4.2).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data as D

OBM = {"a": -4.4, "Ec": 0.49, "b": 7.26, "c": 11.0}   # nT/h per mV/m, mV/m, nT nPa^-1/2, nT


def obm_dst(V, Bz, Pdyn, dst0: float, a_scale: float = 1.0, tau_scale: float = 1.0, dt_h: float = 1.0):
    """Hourly Dst from solar-wind drivers (O'Brien and McPherron, 2000)."""
    V, Bz, P = (np.asarray(v, float) for v in (V, Bz, Pdyn))
    VBs = V * np.clip(-Bz, 0, None) * 1e-3
    Q = np.where(VBs > OBM["Ec"], a_scale * OBM["a"] * (VBs - OBM["Ec"]), 0.0)
    tau = tau_scale * 2.40 * np.exp(9.74 / (4.69 + VBs))
    star = np.empty(len(V))
    s = dst0 - OBM["b"] * np.sqrt(max(P[0], 0)) + OBM["c"]
    for i in range(len(V)):
        s = s + dt_h * (Q[i] - s / tau[i])
        star[i] = s
    return star + OBM["b"] * np.sqrt(np.clip(P, 0, None)) - OBM["c"]


def load_omni() -> pd.DataFrame:
    return pd.read_parquet(D.DATA / "snapshots" / "omni2_hourly.parquet").set_index("time").sort_index()


def window_drivers(omni: pd.DataFrame, onset, max_gap: int = 6):
    """(V, Bz, Pdyn) over the 336-h window, gaps <= max_gap h interpolated; None if longer gaps."""
    onset = pd.Timestamp(onset)
    idx = pd.date_range(onset - pd.Timedelta(hours=D.PRE_H), periods=D.WIN_H, freq="h")
    w = omni.reindex(idx)[["V_kms", "Bz_gsm_nT", "Pdyn_nPa"]].interpolate(limit=max_gap, limit_direction="both")
    if w.isna().any().any():
        return None
    return w["V_kms"].to_numpy(), w["Bz_gsm_nT"].to_numpy(), w["Pdyn_nPa"].to_numpy()


def calibration_scales() -> tuple[float, float]:
    """Median per-storm OBM scales from the paper's gate-2 calibration, held-out zones removed."""
    c = pd.read_csv(D.DATA / "derived" / "gate2_obm_calibration.csv")
    c = c[c["drivers_complete"].astype(bool)].dropna(subset=["a_scale"])
    st = pd.read_parquet(D.DATA / "derived" / "storms.parquet").set_index("storm_id")
    t = pd.to_datetime(st.loc[c["storm_id"], "t_min"].to_numpy())
    keep = [not D.excluded(x - pd.Timedelta(days=4), x + pd.Timedelta(days=11)) for x in t]
    c = c[keep]
    return float(c["a_scale"].median()), float(c["tau_scale"].median())


def obm_window(drivers, dst_start_abs: float, scales) -> np.ndarray:
    """Absolute OBM Dst over the window, started from the observed Dst at the window's first hour."""
    V, Bz, P = drivers
    return obm_dst(V, Bz, P, dst_start_abs, *scales)


def dst_floor_nT() -> float:
    """Physics gate on Dst: minimum not below the 500-year level's upper 95% limit
    (training-catalogue severity fit, outputs/severity_fit.json)."""
    f = json.load(open(D.ROOT / "outputs" / "severity_fit.json"))
    return -float([r for r in f["return_levels"] if r["years"] == 500][0]["hi95"])
