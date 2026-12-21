"""Storm windows, held-out events and the exclusion zone (paper, Sections 2 and 4.1)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

PRE_H = 72            # window starts onset - 72 h
WIN_H = 336           # 14 days: onset - 72 h .. onset + 263 h
ONSET_IDX = PRE_H
PREFIX_H = 85         # forecast task: onset - 72 h .. onset + 12 h
HORIZON_H = 168
ONSET_NT = -50.0
EXCL_BEFORE = pd.Timedelta(days=21)
EXCL_AFTER = pd.Timedelta(days=14)


@dataclass(frozen=True)
class Event:
    id: str
    t0: pd.Timestamp
    onset: pd.Timestamp
    forecast_start: pd.Timestamp
    scorable: bool


def held_out_events() -> list[Event]:
    fz = json.load(open(DATA / "timesfm" / "freeze.json"))
    out = []
    for e in fz["events"]:
        if e["id"] == "E0" or "_" in e["id"]:   # E0 calibration; onset-shift sensitivity runs
            continue
        out.append(Event(e["id"], pd.Timestamp(e["min_time"]), pd.Timestamp(e["onset"]),
                         pd.Timestamp(e["forecast_window"][0]),
                         scorable=pd.Timestamp(e["min_time"]) < pd.Timestamp("2025-12-31")))
    return out


def exclusion_intervals() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    return [(e.t0 - EXCL_BEFORE, e.t0 + EXCL_AFTER) for e in held_out_events()]


def excluded(start, end) -> bool:
    """True if [start, end] intersects any held-out exclusion interval."""
    return any(start <= b and end >= a for a, b in exclusion_intervals())


def load_dst() -> pd.Series:
    d = pd.read_parquet(DATA / "snapshots" / "kyoto_dst.parquet")
    s = d.set_index("time")["dst_nT"].astype(float).sort_index()
    return s.asfreq("h")


def onset_of(dst: pd.Series, t0, thr: float = ONSET_NT) -> pd.Timestamp:
    """First hour of the contiguous run of Dst <= thr containing t0 (TimesFM-study rule)."""
    t0 = pd.Timestamp(t0)
    seg = dst.loc[t0 - pd.Timedelta(days=10):t0]
    below = (seg <= thr).to_numpy()
    if not below[-1]:
        return t0
    i = len(below) - 1
    while i > 0 and below[i - 1]:
        i -= 1
    return seg.index[i]


def baseline(dst: pd.Series, onset) -> float:
    """Median Dst over the 24 h ending 24 h before onset."""
    onset = pd.Timestamp(onset)
    v = dst.loc[onset - pd.Timedelta(hours=48):onset - pd.Timedelta(hours=25)].dropna()
    return float(v.median()) if len(v) else 0.0


def window(dst: pd.Series, onset, max_gap: int = 3):
    """Baseline-subtracted 336-h window from onset - 72 h, or None if gaps > max_gap hours."""
    onset = pd.Timestamp(onset)
    idx = pd.date_range(onset - pd.Timedelta(hours=PRE_H), periods=WIN_H, freq="h")
    w = dst.reindex(idx)
    if w.isna().any():
        runs = w.isna().astype(int).groupby(w.notna().cumsum()).sum()
        if runs.max() > max_gap:
            return None
        w = w.interpolate(limit_direction="both")
    return w.to_numpy() - baseline(dst, onset)


def storm_table() -> pd.DataFrame:
    """Training storms: 107 intense (2000-2025, no anchor) + 101 moderate, minus exclusion."""
    st = pd.read_parquet(DATA / "derived" / "storms.parquet")
    st = st[st["in_study"] & (st["anchor"].fillna("") == "")].assign(cls="intense")
    md = pd.read_csv(DATA / "derived" / "moderate_storms.csv", parse_dates=["t_min"]).assign(cls="moderate")
    t = pd.concat([st[["storm_id", "t_min", "dst_min_nT", "cls"]], md[["storm_id", "t_min", "dst_min_nT", "cls"]]])
    t = t.sort_values("t_min").reset_index(drop=True)
    t["excluded"] = [excluded(x - pd.Timedelta(days=4), x + pd.Timedelta(days=11)) for x in t["t_min"]]
    return t


def control_table() -> pd.DataFrame:
    a = pd.read_parquet(DATA / "derived" / "controls.parquet")
    b = pd.read_csv(DATA / "derived" / "moderate_controls.csv", parse_dates=["control_start", "control_end"])
    c = pd.concat([a[["control_start", "control_end"]], b[["control_start", "control_end"]]])
    c = c.drop_duplicates("control_start").sort_values("control_start").reset_index(drop=True)
    c["control_start"] = pd.to_datetime(c["control_start"])
    c["control_end"] = pd.to_datetime(c["control_end"]) + pd.Timedelta(hours=23)
    c["excluded"] = [excluded(s, e) for s, e in zip(c["control_start"], c["control_end"])]
    return c


def descriptor_catalogue() -> pd.DataFrame:
    """1957-2025 intense-storm catalogue for the severity model, exclusion applied."""
    d = pd.read_csv(DATA / "derived" / "storm_descriptors.csv", parse_dates=["t_min"])
    d["excluded"] = [excluded(x - pd.Timedelta(days=4), x + pd.Timedelta(days=11)) for x in d["t_min"]]
    return d


def training_windows(dst: pd.Series | None = None):
    """Arrays for the generator: storm windows X (n, 336), s, onset hour index, class,
    and quiet-control windows Q (m, 336). Nothing inside an exclusion zone."""
    dst = load_dst() if dst is None else dst
    t = storm_table()
    t = t[~t["excluded"]]
    X, B, S, ids, cls, t0i, ons = [], [], [], [], [], [], []
    for _, r in t.iterrows():
        on = onset_of(dst, r["t_min"])
        w = window(dst, on)
        if w is None:
            continue
        ons.append(on); X.append(w); B.append(baseline(dst, on)); S.append(-float(r["dst_min_nT"])); ids.append(r["storm_id"]); cls.append(r["cls"])
        t0i.append(int((pd.Timestamp(r["t_min"]) - on) / pd.Timedelta(hours=1)) + PRE_H)
    Q, QB, QO = [], [], []
    for _, r in control_table().iterrows():
        if r["excluded"]:
            continue
        on = r["control_start"] + pd.Timedelta(hours=PRE_H)
        w = window(dst, on)
        if w is not None:
            Q.append(w); QB.append(baseline(dst, on)); QO.append(on)
    return dict(X=np.array(X), b=np.array(B), s=np.array(S), ids=ids, cls=np.array(cls),
                t0_idx=np.array(t0i), Q=np.array(Q), Qb=np.array(QB),
                onset=np.array(ons, dtype="datetime64[h]"), Qonset=np.array(QO, dtype="datetime64[h]"))
