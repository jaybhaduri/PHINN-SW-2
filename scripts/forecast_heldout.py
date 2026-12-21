"""Held-out forecasts and scores (paper, Sections 4-5).

  forecast_heldout.py generate SEED   -> outputs/heldout/paths_seed{SEED}.npz   (models A1-A7, storms E1-E5)
  forecast_heldout.py score           -> outputs/heldout/scores.json

All arms are scored against Kyoto Dst (the TimesFM study used OMNI2's copy of Dst; its paths are
re-scored here with the same code). E6 is listed as not scored.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from phinn2 import arms, metrics as M, physics
from phinn2 import data as D
from phinn2 import tfm_fingerprint as T
from phinn2.severity import SeverityModel

ROOT = D.ROOT
OUT = ROOT / "outputs" / "heldout"
N_PATHS = 1000
SEEDS = (0, 1, 2)
THRESH = (-100.0, -250.0)
N_BOOT = 2000
SMOOTH, EPS = 6, 15.0
EXTERNAL = {"A8": "analog_bootstrap", "A9": "jump_diffusion", "TimesFM 3.0": "timesfm", "TimesFM 2.5": "timesfm25"}
TRAINED = list(arms.ARMS)


# ------------------------------------------------------------------ inputs for one event

def event_inputs(dst, omni, e: D.Event):
    on = e.onset
    b = D.baseline(dst, on)
    pre = dst.loc[on - pd.Timedelta(hours=D.PRE_H):on + pd.Timedelta(hours=D.PREFIX_H - D.PRE_H - 1)]
    assert len(pre) == D.PREFIX_H and pre.index[-1] + pd.Timedelta(hours=1) == e.forecast_start
    prefix = pre.interpolate(limit_direction="both").to_numpy() - b
    obs = dst.loc[e.forecast_start:e.forecast_start + pd.Timedelta(hours=D.HORIZON_H - 1)].to_numpy()
    cond = dst.loc[on:e.forecast_start - pd.Timedelta(hours=1)].to_numpy()       # 13 conditioning hours
    dr = physics.window_drivers(omni, on)
    off = None
    if dr is not None:
        off = physics.obm_window(dr, prefix[0] + b, physics.calibration_scales()) - b
    return dict(b=b, prefix=prefix, obs=obs, cond=cond, obm_offset=off)


def scored_events():
    return [e for e in D.held_out_events() if e.scorable]


# ------------------------------------------------------------------ generate

def generate(seed: int):
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    mat = arms.Material(); dst = D.load_dst(); omni = physics.load_omni()
    res, meta = {}, {}
    for e in scored_events():
        inp = event_inputs(dst, omni, e)
        for key in TRAINED:
            if key == "A6" and inp["obm_offset"] is None:
                meta[f"{e.id}|{key}"] = {"skipped": "no complete OMNI drivers"}
                continue
            f = pickle.load(open(ROOT / "outputs" / "models" / f"{key}_seed{seed}.pkl", "rb"))
            p, flagged, rates = arms.forecast(key, f, mat, inp["prefix"], inp["b"], N_PATHS,
                                              seed=1000 * seed + int(e.id[1:]),
                                              obm_offset=inp["obm_offset"] if key == "A6" else None)
            res[f"{e.id}|{key}"] = (p[:, D.PREFIX_H:D.PREFIX_H + D.HORIZON_H] + inp["b"]).astype(np.float32)
            meta[f"{e.id}|{key}"] = {"flagged_share": float(flagged.mean()), "first_pass": rates}
            print(seed, e.id, key, meta[f"{e.id}|{key}"], flush=True)
    np.savez_compressed(OUT / f"paths_seed{seed}.npz", **res)
    json.dump(meta, open(OUT / f"meta_seed{seed}.json", "w"), indent=1)



# ------------------------------------------------------------------ score

def per_hour_tw(paths, obs, t):
    return M.twcrps(paths, obs, t)


def event_metrics(paths, inp, tau):
    obs = inp["obs"]; pre5 = inp["cond"][-(SMOOTH - 1):]
    real_fp = T.Fingerprint(obs, pre5, SMOOTH, EPS)
    d = T.distances_to(real_fp, paths, pre5, SMOOTH, EPS)
    half = np.array([T.half_recovery_hour(T.prepare(x, pre5, SMOOTH)) for x in paths])
    real_half = T.half_recovery_hour(T.prepare(obs, pre5, SMOOTH))
    out = {f"twcrps{int(-t)}": float(per_hour_tw(paths, obs, t).mean()) for t in THRESH}
    out |= {f"twes{int(-t)}": M.tw_energy(paths, obs, t) for t in THRESH}
    out |= dict(crps=float(M.crps_ensemble(paths, obs).mean()),
                mae_median_path=float(np.mean(np.abs(np.median(paths, 0) - obs))),
                P1=float((d <= tau).mean()))
    cmin, lo, hi = M.covered(obs.min(), paths.min(1))
    chr_, hlo, hhi = M.covered(real_half, half)
    out |= dict(min_covered=cmin, min_range=[lo, hi], obs_min=float(obs.min()),
                hr_covered=chr_, hr_range=[hlo, hhi], obs_half_recovery=real_half)
    return out


def block_boot(diff_by_event, rng, n_boot=N_BOOT, block=24):
    """diff_by_event: list of per-hour difference arrays (168,). Mean over hours then events;
    resample 24-h blocks within each event, events kept."""
    est = np.mean([d.mean() for d in diff_by_event])
    bs = []
    for _ in range(n_boot):
        m = []
        for d in diff_by_event:
            blocks = d.reshape(-1, block)
            m.append(blocks[rng.integers(0, len(blocks), len(blocks))].mean())
        bs.append(np.mean(m))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def return_level_calibration():
    cat = D.descriptor_catalogue()
    early = cat[cat["t_min"] < "2000-01-01"]; late = cat[(cat["t_min"] >= "2000-01-01")]
    s_e = -early["dst_min_nT"].to_numpy(); s_l = -late["dst_min_nT"].to_numpy()
    years_e = (pd.Timestamp("2000-01-01") - pd.Timestamp("1957-01-01")) / pd.Timedelta(days=365.25)
    m = SeverityModel(u=100.0).fit(s_e, years_e)
    pit = m.pit(s_l[s_l > 100])
    ks = stats.kstest(pit, "uniform")
    years_l = 26.0
    counts = {}
    for N in (10, 50):
        lvl = float(m.return_level(N)); mu = years_l / N
        lo, hi = stats.poisson.interval(0.95, mu)
        k = int((s_l > lvl).sum())
        counts[f"{N}y"] = dict(level_nT=lvl, observed=k, expected=mu, poisson95=[float(lo), float(hi)],
                               inside=bool(lo <= k <= hi))
    full = arms.severity_model()
    ho = {e.id: float(full.pit(-v)) for e, v in held_out_minima().items() if -v > 100}
    return dict(fit_1957_1999=dict(xi=m.xi, sigma=m.sigma, n_tail=m.n_tail), ks_stat=float(ks.statistic),
                ks_p=float(ks.pvalue), n_2000_2025=int(len(pit)), exceedances=counts,
                rejected=bool(ks.pvalue <= 0.05 or not all(c["inside"] for c in counts.values())),
                heldout_minima_pit_full_fit=ho)


def held_out_minima():
    dst = D.load_dst()
    return {e: float(dst.loc[e.t0]) for e in scored_events()}


def score():
    dst = D.load_dst(); omni = physics.load_omni()
    taus = json.load(open(D.DATA / "timesfm" / "thresholds.json"))["runs"]
    gen = {s: np.load(OUT / f"paths_seed{s}.npz") for s in SEEDS}
    meta = {s: json.load(open(OUT / f"meta_seed{s}.json")) for s in SEEDS}
    rng = np.random.default_rng(20261220)
    ev = scored_events()
    inputs = {e.id: event_inputs(dst, omni, e) for e in ev}
    R = {"events": {}, "not_scored": ["E6 (no observed Dst after 2025-12-31 in the local snapshot)"]}
    hourly = {}     # (event, arm, seed) -> {t: per-hour twCRPS}
    for e in ev:
        inp = inputs[e.id]; tau = taus[e.id]["tau"]; R["events"][e.id] = {"tau": tau, "arms": {}}
        for key in TRAINED:
            k = f"{e.id}|{key}"
            if k not in gen[0]:
                R["events"][e.id]["arms"][key] = {"skipped": meta[0].get(k)}
                continue
            seeds = {}
            for s in SEEDS:
                P = gen[s][k].astype(float)
                seeds[s] = {f"twcrps{int(-t)}": float(per_hour_tw(P, inp["obs"], t).mean()) for t in THRESH}
                hourly[(e.id, key, s)] = {t: per_hour_tw(P, inp["obs"], t) for t in THRESH}
            pooled = np.concatenate([gen[s][k].astype(float) for s in SEEDS])
            m = event_metrics(pooled, inp, tau)
            m["seed_twcrps"] = seeds
            m |= {f"twcrps{int(-t)}_seed_mean": float(np.mean([seeds[s][f"twcrps{int(-t)}"] for s in SEEDS])) for t in THRESH}
            m["flagged_share"] = float(np.mean([meta[s][k]["flagged_share"] for s in SEEDS]))
            m["first_pass"] = meta[0][k]["first_pass"]
            R["events"][e.id]["arms"][key] = m
        for lab, f in EXTERNAL.items():
            P = np.load(D.DATA / "timesfm" / "paths" / f"{e.id}__{f}.npy").astype(float)
            R["events"][e.id]["arms"][lab] = event_metrics(P, inp, tau)
            hourly[(e.id, lab, 0)] = {t: per_hour_tw(P, inp["obs"], t) for t in THRESH}

    def diff(a, b, t, seed=None):
        out = []
        for e in ev:
            ss = SEEDS if seed is None else (seed,)
            ha = np.mean([hourly[(e.id, a, s)][t] for s in ss], 0)
            hb = np.mean([hourly[(e.id, b, s)][t] for s in (ss if b in TRAINED else (0,))], 0)
            out.append(ha - hb)
        return out

    # decisive ablation
    dec = {}
    for t in THRESH:
        dec[f"D{int(-t)}"] = dict(zip(("estimate", "lo95", "hi95"), block_boot(diff("A1", "A2", t), rng)))
    dec["D100_by_seed"] = {s: float(np.mean([d.mean() for d in diff("A1", "A2", -100.0, s)])) for s in SEEDS}
    neg_seeds = sum(v < 0 for v in dec["D100_by_seed"].values())
    k_beats = (dec["D100"]["estimate"] < 0 and dec["D250"]["estimate"] < 0 and dec["D100"]["hi95"] < 0
               and neg_seeds >= 2)
    dec["verdict"] = "skeleton adds skill" if k_beats else "no skill from the skeleton"
    R["decisive_ablation"] = dec
    # tail mechanisms (A3, A4, A5 vs A1 at -250)
    R["tail_mechanisms"] = {}
    for a in ("A3", "A4", "A5"):
        est, lo, hi = block_boot(diff(a, "A1", -250.0), rng)
        R["tail_mechanisms"][a] = dict(diff_vs_A1=est, lo95=lo, hi95=hi,
                                       verdict="does work" if lo > 0 else "no measurable contribution")
    # context: A1 vs baselines at -100 (reported only)
    R["context_A1_minus"] = {b: dict(zip(("estimate", "lo95", "hi95"), block_boot(diff("A1", b, -100.0), rng)))
                             for b in ("A8", "A9", "TimesFM 3.0", "A7")}
    R["return_level_calibration"] = return_level_calibration()
    json.dump(R, open(OUT / "scores.json", "w"), indent=1, default=float)
    print(json.dumps({k: R[k] for k in ("decisive_ablation", "tail_mechanisms", "context_A1_minus")},
                     indent=1, default=float))



if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "generate":
        generate(int(sys.argv[2]))
    elif cmd == "score":
        score()
