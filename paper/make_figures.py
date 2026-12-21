"""Figures for the PHINN-2 manuscript.

Run from the code root with PYTHONPATH=. after scoring:
    python paper/make_figures.py
Reads results/scores.json, outputs/heldout/paths_seed*.npz, data/ (Kyoto Dst, TimesFM-study paths)
and outputs/severity_fit.json. Writes paper/figures/fig*.png and .pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from phinn2 import data as D
from phinn2 import topo

ROOT = D.ROOT
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)

# Reference categorical slots (light mode), used in fixed order; text in text inks.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, FAINT = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
R = json.load(open(ROOT / "results" / "scores.json"))
NAMES = {"E1": "E1  20 Nov 2003", "E2": "E2  3 Feb 2022", "E3": "E3  11 Oct 2024",
         "E4": "E4  11 May 2024", "E5": "E5  12 Nov 2025"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1: pipeline

def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.7)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 40)

    def box(x, y, w, h, title, sub, edge=INK2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc="white", ec=edge, lw=0.9))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=8.3, weight="bold")
        ax.text(x + w / 2, y + h - 7.0, sub, ha="center", va="top", fontsize=7, color=INK2, linespacing=1.3)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.8, color=INK2))

    box(1, 22, 20, 15, "Severity s", "GPD tail above 100 nT\n+ empirical body\n(1957-2025 catalogue)")
    box(27, 22, 20, 15, "Skeleton K | s", "kernel prior in log s\nsublevel + extended\npersistence, eps 15 nT")
    box(1, 2, 20, 15, "Observed prefix", "Dst - b, onset - 72 h\nto onset + 12 h\n(85 h)")
    box(53, 12, 22, 22, "Conditional flow", "flow matching, Student-t\nbase (nu = 5), GPD-tailed\nmarginals, s-equivariant\nscaling, 1D U-Net with\nFiLM + DeepSets(K)", edge=C1)
    box(80, 12, 19, 22, "Verifier", "bottleneck d_B(PD, K)\n<= 0.25 s\nfloor -1423 nT\n>= 10 nT from\ntraining windows\nredraw <= 5x")
    arrow((21.8, 29.5), (26.2, 29.5))
    arrow((47.8, 29.5), (52.2, 27))
    arrow((21.8, 9.5), (52.2, 17))
    ax.plot([11, 11, 49.5], [21.3, 19.6, 19.6], color=INK2, lw=0.8)
    arrow((49.5, 19.6), (52.2, 21.5))
    ax.text(30, 18.6, "s", fontsize=7.2, color=INK2, va="top")
    arrow((75.8, 23), (79.2, 23))
    ax.text(89.5, 9.5, "1,000 paths\n168 h ahead", ha="center", va="top", fontsize=7.2, color=INK)
    save(fig, "fig1_pipeline")


# ---------------------------------------------------------------- Fig 2: skeleton example

def fig_skeleton():
    z = np.load(ROOT / "outputs" / "training.npz", allow_pickle=True)
    i = int(np.where(z["ids"] == "S2015031722")[0][0])
    x = z["X"][i] - z["b"][i]; s = float(z["s"][i]); on = D.ONSET_IDX
    lo, hi, t0 = topo.storm_segment(x, on, int(z["t0_idx"][i]))
    seg = x[lo:hi]
    P = topo.sublevel_persistence(seg)
    sk = topo.storm_skeleton(x, on, s, int(z["t0_idx"][i]))
    pts = sk.points[sk.mask > 0]
    t = np.arange(len(x)) - on

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[2.1, 1]))
    a.axvspan(lo - on, hi - 1 - on, color="#f2f2f2", lw=0, zorder=0)
    a.plot(t, x, color=INK, lw=1.1)
    for k, p in enumerate(pts):
        tk = p[2]; depth = p[0] * s
        a.plot([tk], [depth], "o", ms=6, mfc=C1 if k == 0 else "white", mec=C1, mew=1.4, zorder=3)
    a.set_xlim(-72, 200); a.set_xlabel("hours from onset (17 Mar 2015)"); a.set_ylabel("Dst - b (nT)")
    a.text(hi - 1 - on - 2, -232, "storm segment", fontsize=7, color=INK2, ha="right")
    a.set_title("a  Training storm and its skeleton troughs", loc="left")
    fin = P[np.isfinite(P[:, 1])]
    keep = (fin[:, 1] - fin[:, 0]) >= topo.EPS_NT
    b.plot([-260, 30], [-260, 30], color=FAINT, lw=0.7)
    b.fill_between([-260, 30], [-260, 30], [-260 + topo.EPS_NT, 30 + topo.EPS_NT], color="#f2f2f2", lw=0)
    b.plot(fin[~keep, 0], fin[~keep, 1], "o", ms=3, color=FAINT, mec="none")
    b.plot(fin[keep, 0], fin[keep, 1], "o", ms=6, mfc="white", mec=C1, mew=1.4)
    ess = P[~np.isfinite(P[:, 1])][0]
    b.plot([ess[0]], [seg.max()], "o", ms=6, color=C1)
    b.set_xlabel("birth (nT)"); b.set_ylabel("death (nT)"); b.set_xlim(-260, 30); b.set_ylim(-260, 30)
    b.set_title("b  Sublevel persistence diagram", loc="left")
    b.text(-250, 5, "filled: essential pair\nopen: kept (>= 15 nT)\ngrey: noise", fontsize=6.6, color=INK2, va="top")
    save(fig, "fig2_skeleton")


# ---------------------------------------------------------------- Fig 3: held-out fans

def wq(x, q):
    return np.quantile(x, q, axis=0)


def fig_fans():
    dst = D.load_dst()
    ev = {e.id: e for e in D.held_out_events() if e.scorable}
    paths = [np.load(ROOT / "outputs" / "heldout" / f"paths_seed{s}.npz") for s in (0, 1, 2)]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), sharex=True)
    for ax, eid in zip(axes.flat, ["E1", "E3", "E4", "E5"]):
        e = ev[eid]
        A = np.concatenate([p[f"{eid}|A1"] for p in paths])
        tf = np.load(ROOT / "data" / "timesfm" / "paths" / f"{eid}__timesfm.npy")
        h = np.arange(1, D.HORIZON_H + 1)
        past = dst.loc[e.forecast_start - pd.Timedelta(hours=36):e.forecast_start - pd.Timedelta(hours=1)]
        obs = dst.loc[e.forecast_start:e.forecast_start + pd.Timedelta(hours=D.HORIZON_H - 1)].to_numpy()
        q = wq(A, [0.1, 0.25, 0.5, 0.75, 0.9])
        ax.fill_between(h, q[0], q[4], color=C1, alpha=0.16, lw=0, label="PHINN-2 10-90%")
        ax.fill_between(h, q[1], q[3], color=C1, alpha=0.30, lw=0, label="PHINN-2 25-75%")
        ax.plot(h, q[2], color=C1, lw=1.6, label="PHINN-2 median")
        ax.plot(h, np.median(tf, 0), color=C3, lw=1.3, ls=(0, (4, 2)), label="TimesFM 3.0 median")
        ax.plot(np.arange(-len(past) + 1, 1), past.to_numpy(), color=INK, lw=1.1)
        ax.plot(h, obs, color=INK, lw=1.1, label="observed Dst")
        ax.axvline(0.5, color=FAINT, lw=0.7)
        ax.axhline(-100, color=FAINT, lw=0.6, ls=":"); ax.axhline(-250, color=FAINT, lw=0.6, ls=":")
        ax.set_title(NAMES[eid], loc="left")
        lo = min(obs.min(), q[0].min(), past.min())
        ax.set_ylim(lo - 40, 40)
    for ax in axes[1]:
        ax.set_xlabel("hours after forecast start")
    for ax in axes[:, 0]:
        ax.set_ylabel("Dst (nT)")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig3_fans")


# ---------------------------------------------------------------- Fig 4: twCRPS by event

def fig_scores():
    arms = [("A1", "PHINN-2 (full)"), ("A2", "Severity only"), ("A3", "Gaussian base"),
            ("A4", "No GPD marginals"), ("A7", "Betti-conditioned"), ("A8", "Analog bootstrap"),
            ("A9", "Jump-diffusion"), ("TimesFM 3.0", "TimesFM 3.0"), ("TimesFM 2.5", "TimesFM 2.5")]
    evs = ["E1", "E3", "E4", "E5"]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.9), sharey=True)
    y = np.arange(len(arms))[::-1]
    for ax, eid in zip(axes, evs):
        A = R["events"][eid]["arms"]
        v = np.array([max(A[k]["twcrps100"], 1e-3) for k, _ in arms])
        for yi, vi, (k, _) in zip(y, v, arms):
            main = k == "A1"
            ax.plot([1e-3, vi], [yi, yi], color=GRID, lw=0.8, zorder=1)
            ax.plot(vi, yi, "o", ms=6 if main else 4.5, color=C1 if main else INK2, zorder=3)
        ax.set_xscale("log"); ax.set_xlim(0.5, 500); ax.set_title(NAMES[eid].replace("  ", "\n"), loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y); axes[0].set_yticklabels([n for _, n in arms])
    fig.supxlabel("twCRPS at -100 nT (nT, log scale; lower is better)", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig5_twcrps")


# ---------------------------------------------------------------- Fig 5: ablations

def fig_ablation():
    d = R["decisive_ablation"]; tm = R["tail_mechanisms"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
    rows = [("-100 nT", d["D100"]), ("-250 nT", d["D250"])]
    for yi, (lab, r) in zip([1, 0], rows):
        a.plot([r["lo95"], r["hi95"]], [yi, yi], color=C1, lw=2, solid_capstyle="round")
        a.plot(r["estimate"], yi, "o", ms=7, color=C1)
    for k, v in d["D100_by_seed"].items():
        a.plot(v, 1.22, "D", ms=4, mfc="white", mec=INK2, mew=1)
    a.text(d["D100_by_seed"]["1"], 1.38, "seeds 0-2", fontsize=6.6, color=INK2, ha="left")
    a.axvline(0, color=INK2, lw=0.7); a.set_yticks([1, 0]); a.set_yticklabels([r[0] for r in rows])
    a.set_ylim(-0.5, 1.6); a.grid(axis="y", visible=False)
    a.set_xlabel("twCRPS(full) - twCRPS(severity only), nT")
    a.set_title("a  Skeleton K vs severity s (mean, 95% CI)", loc="left")
    labs = [("A3", "Gaussian base"), ("A4", "No GPD marginals"), ("A5", "No physics gate")]
    for yi, (k, n) in zip([2, 1, 0], labs):
        r = tm[k]
        b.plot([r["lo95"], r["hi95"]], [yi, yi], color=INK2, lw=2, solid_capstyle="round")
        b.plot(r["diff_vs_A1"], yi, "o", ms=6, color=INK2)
    b.axvline(0, color=INK2, lw=0.7); b.set_yticks([2, 1, 0]); b.set_yticklabels([n for _, n in labs])
    b.grid(axis="y", visible=False); b.set_ylim(-0.5, 2.5)
    b.set_xlabel("twCRPS(variant) - twCRPS(full) at -250 nT, nT")
    b.set_title("b  Tail mechanisms", loc="left")
    fig.tight_layout()
    save(fig, "fig4_ablation")


# ---------------------------------------------------------------- Fig 6: return levels

def fig_return_levels():
    f = json.load(open(ROOT / "outputs" / "severity_fit.json"))
    cat = D.descriptor_catalogue(); s = np.sort(-cat.loc[~cat["excluded"], "dst_min_nT"].to_numpy())[::-1]
    tail = s[s > f["u"]]; rate = f["rate_tail_per_year"]; xi, sig, u = f["xi"], f["sigma"], f["u"]
    T = np.logspace(0, np.log10(800), 200)
    lvl = u + sig / xi * ((rate * T) ** xi - 1)
    emp_T = f["years"] / np.arange(1, len(tail) + 1)
    rl = f["return_levels"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(emp_T, tail, "o", ms=3, color=FAINT, mec="none", label="training catalogue minima")
    ax.plot(T, lvl, color=C1, lw=1.6, label=f"GPD fit (xi = {xi:.2f})")
    ax.errorbar([r["years"] for r in rl], [r["level_nT"] for r in rl],
                yerr=[[r["level_nT"] - r["lo95"] for r in rl], [r["hi95"] - r["level_nT"] for r in rl]],
                fmt="none", ecolor=C1, elinewidth=1, capsize=2.5, label="bootstrap 95% CI")
    dst = D.load_dst()
    for e in D.held_out_events():
        if not e.scorable or e.id == "E2":
            continue
        m = -float(dst.loc[e.t0 - pd.Timedelta(hours=3):e.t0 + pd.Timedelta(hours=3)].min())
        Tm = 1.0 / (rate * (1 + xi * (m - u) / sig) ** (-1 / xi))
        ax.plot([Tm], [m], "D", ms=5, mfc="white", mec=INK, mew=1.2, zorder=4)
        off = {"E1": (40, -24), "E4": (-34, 28), "E3": (-6, -30), "E5": (14, 18)}[e.id]
        ax.annotate(f"{e.id} {m:.0f} nT", (Tm, m), xytext=off, textcoords="offset points", fontsize=7,
                    color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xscale("log"); ax.set_xlim(1, 800); ax.set_ylim(90, 1500)
    ax.plot([], [], "D", ms=5, mfc="white", mec=INK, mew=1.2, label="held-out storm minima")
    ax.set_xlabel("return period (years)"); ax.set_ylabel("severity s = -min Dst (nT)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=7)
    save(fig, "fig6_return_levels")


if __name__ == "__main__":
    fig_pipeline(); fig_skeleton(); fig_fans(); fig_scores(); fig_ablation(); fig_return_levels()
    print("figures written to", FIG)
