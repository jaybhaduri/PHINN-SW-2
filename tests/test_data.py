import numpy as np
import pandas as pd
import pytest

from phinn2 import data as D

needs_data = pytest.mark.skipif(not (D.DATA / "snapshots" / "kyoto_dst.parquet").exists(), reason="no local data")


def test_onset_rule_on_toy_series():
    idx = pd.date_range("2020-01-01", periods=48, freq="h")
    v = np.zeros(48); v[10:20] = -60; v[14] = -200; v[30:33] = -70
    s = pd.Series(v, idx)
    assert D.onset_of(s, idx[14]) == idx[10]


@needs_data
def test_held_out_events_and_exclusion():
    ev = {e.id: e for e in D.held_out_events()}
    assert set(ev) == {"E1", "E2", "E3", "E4", "E5", "E6"}
    assert not ev["E6"].scorable and ev["E4"].scorable
    t = D.storm_table()
    kept = t[~t["excluded"]]
    for e in ev.values():
        assert not ((kept["t_min"] > e.t0 - pd.Timedelta(days=25)) & (kept["t_min"] < e.t0 + pd.Timedelta(days=18))).any()
    assert {"S2024051102", "S2024101101", "S2003112020", "S2025111204", "S2024100807"} <= set(t[t["excluded"]]["storm_id"])
    c = D.control_table()
    for _, r in c[~c["excluded"]].iterrows():
        assert not D.excluded(r["control_start"], r["control_end"])


@needs_data
def test_onset_matches_timesfm_freeze():
    dst = D.load_dst()
    for e in D.held_out_events():
        if e.scorable:
            assert D.onset_of(dst, e.t0) == e.onset, e.id
