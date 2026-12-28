"""Build the PHINN-2 manuscript (HTML, then PDF via a headless Chromium browser).

    python paper/build_paper.py            # from the code root, after scoring and make_figures.py

All numbers in tables are read from results/scores.json and results/meta_seed*.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
R = json.load(open(CODE / "results" / "scores.json"))
META = [json.load(open(CODE / "results" / f"meta_seed{s}.json")) for s in (0, 1, 2)]
EVENTS = ["E1", "E2", "E3", "E4", "E5"]
REPO = "https://github.com/jaybhaduri/PHINN-SW-2"

ARMS = [("A1", "PHINN-2 (full model)"), ("A2", "Severity only (no skeleton)"), ("A3", "Gaussian base"),
        ("A4", "No GPD marginals"), ("A5", "No physics gate"), ("A7", "Betti-curve conditioned flow"),
        ("A8", "Analog bootstrap"), ("A9", "Jump-diffusion"), ("TimesFM 3.0", "TimesFM 3.0 (zero-shot)"),
        ("TimesFM 2.5", "TimesFM 2.5 (zero-shot)"), ("A6", "Driver oracle (OBM backbone)&dagger;")]


def tw(a, e, t):
    m = R["events"][e]["arms"][a]
    k = f"twcrps{t}_seed_mean"
    return m[k] if m.get(k) is not None else m[f"twcrps{t}"]


def arm_row(a):
    ev = [e for e in EVENTS if "skipped" not in R["events"][e]["arms"][a]]
    mean = lambda f: np.mean([f(e) for e in ev])
    A = lambda k: (lambda e: R["events"][e]["arms"][a][k])
    cov = sum(bool(R["events"][e]["arms"][a]["min_covered"]) for e in ev)
    hr = sum(bool(R["events"][e]["arms"][a]["hr_covered"]) for e in ev)
    return [mean(lambda e: tw(a, e, 100)), mean(lambda e: tw(a, e, 250)), mean(A("twes100")),
            mean(A("twes250")), mean(A("crps")), mean(A("mae_median_path")), f"{cov}/{len(ev)}", f"{hr}/{len(ev)}"]


def table1():
    rows = []
    for a, name in ARMS:
        r = arm_row(a)
        cls = ' class="hl"' if a == "A1" else (' class="sep"' if a == "A6" else "")
        rows.append(f"<tr{cls}><td>{name}</td>" + "".join(f"<td>{x:.2f}</td>" for x in r[:6])
                    + f"<td>{r[6]}</td><td>{r[7]}</td></tr>")
    return "\n".join(rows)


def table2():
    rows = []
    for e in EVENTS:
        for a in ("A1", "A2", "TimesFM 3.0"):
            m = R["events"][e]["arms"][a]
            lo, hi = m["min_range"]; hlo, hhi = m["hr_range"]
            name = {"A1": "PHINN-2", "A2": "Severity only", "TimesFM 3.0": "TimesFM 3.0"}[a]
            first = f'<td rowspan="3">{e}</td><td rowspan="3">{m["obs_min"]:.0f}</td><td rowspan="3">{m["obs_half_recovery"]}</td>' if a == "A1" else ""
            yn = lambda b: "yes" if b else "<b>no</b>"
            hl = ' class="hl"' if a == "A1" else ""
            rows.append(f'<tr{hl}>{first}<td>{name}</td><td>{tw(a, e, 100):.2f}</td>'
                        f"<td>{tw(a, e, 250):.3f}</td><td>[{lo:.0f}, {hi:.0f}]</td><td>{yn(m['min_covered'])}</td>"
                        f"<td>[{hlo:.0f}, {hhi:.0f}]</td><td>{yn(m['hr_covered'])}</td><td>{m['P1']:.2f}</td></tr>")
    return "\n".join(rows)


def verifier_stats():
    fp = [m[f"{e}|A1"]["first_pass"]["all"] for m in META for e in EVENTS]
    fl = [m[f"{e}|A1"]["flagged_share"] for m in META for e in EVENTS]
    return min(fp), max(fp), max(fl)


d = R["decisive_ablation"]; tm = R["tail_mechanisms"]; cx = R["context_A1_minus"]; rc = R["return_level_calibration"]
f = lambda x: f"{x:.2f}"
ci = lambda r, k="estimate": f"{r[k]:.2f} (95% CI {r['lo95']:.2f} to {r['hi95']:.2f})"
fp_lo, fp_hi, fl_hi = verifier_stats()
A1row, A2row = arm_row("A1"), arm_row("A2")
sev = json.load(open(CODE / "outputs" / "severity_fit.json")) if (CODE / "outputs" / "severity_fit.json").exists() \
    else json.load(open(CODE / "results" / "severity_fit.json"))
rl = {int(r["years"]): r for r in sev["return_levels"]}
u150 = sev["sensitivity_u150"]
pit = rc["heldout_minima_pit_full_fit"]

HTML = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>PHINN-2: topology-conditioned probabilistic forecasting of geomagnetic storm recovery</title>
<style>
@page {{ size: A4; margin: 22mm 20mm 22mm 20mm; }}
body {{ font-family: "Times New Roman", Times, serif; font-size: 11pt; line-height: 1.5; color: #111; max-width: 170mm; margin: auto; }}
h1 {{ font-size: 17pt; line-height: 1.25; margin: 0 0 8pt; text-align: center; }}
h2 {{ font-size: 12.5pt; margin: 16pt 0 4pt; break-after: avoid; }}
h3 {{ font-size: 11pt; margin: 10pt 0 2pt; font-style: italic; break-after: avoid; }}
.authors {{ text-align: center; margin-bottom: 2pt; }}
.affil {{ text-align: center; font-size: 9.5pt; color: #444; margin-bottom: 12pt; }}
.box {{ border: 0.6pt solid #999; padding: 6pt 10pt; margin: 8pt 0; font-size: 10.5pt; }}
.box h2 {{ margin-top: 0; font-size: 11pt; }}
p {{ margin: 0 0 7pt; text-align: justify; hyphens: auto; }}
.eq {{ text-align: center; margin: 6pt 0 8pt; font-style: italic; }}
.eq .n {{ float: right; font-style: normal; }}
figure {{ margin: 10pt 0; page-break-inside: avoid; }}
figure img {{ width: 100%; }}
figure.narrow img {{ width: 82%; display: block; margin: auto; }}
figcaption {{ font-size: 9.5pt; line-height: 1.35; margin-top: 3pt; text-align: justify; }}
table {{ border-collapse: collapse; font-size: 8.8pt; margin: 6pt auto; page-break-inside: avoid; }}
th, td {{ padding: 2pt 5pt; text-align: right; border-bottom: 0.4pt solid #ddd; }}
th {{ border-bottom: 0.9pt solid #333; border-top: 0.9pt solid #333; font-weight: 600; }}
td:first-child, th:first-child {{ text-align: left; }}
tr.hl td {{ background: #eef4fc; }}
tr.hl td[rowspan] {{ background: none; vertical-align: top; }}
tr.sep td {{ border-top: 0.8pt solid #333; color: #555; }}
.tcap {{ font-size: 9.5pt; line-height: 1.35; margin: 10pt 0 2pt; text-align: justify; }}
.refs p {{ text-indent: -14pt; padding-left: 14pt; font-size: 9.8pt; text-align: left; margin-bottom: 3pt; }}
a {{ color: #1a56a8; text-decoration: none; }}
.kp li {{ margin-bottom: 2pt; }}
</style></head><body>

<h1>PHINN-2: Topology-Conditioned Probabilistic Forecasting of Geomagnetic Storm Recovery in Hourly Dst</h1>
<div class="authors">Jayabrata Bhaduri<sup>1</sup>, Emre Yusuf<sup>1</sup>, Soham Santra<sup>1</sup></div>
<div class="affil"><sup>1</sup>CapaCloud Corp, Wyoming, USA<br>Corresponding author: Jayabrata Bhaduri (ceo@capa.cloud)</div>

<div class="box"><h2>Key Points</h2><ul class="kp">
<li>PHINN-2 forecasts 7-day Dst ensembles with a heavy-tailed flow conditioned on extreme-value severity and a persistence-based storm skeleton.</li>
<li>On five held-out storms, the skeleton lowered threshold-weighted CRPS at &minus;100 nT relative to severity-only conditioning in all three seeds.</li>
<li>PHINN-2 scored better than zero-shot TimesFM and two statistical baselines and covered every held-out storm minimum in its 10&ndash;90% range.</li>
</ul></div>

<div class="box"><h2>Abstract</h2>
<p>Probabilistic forecasts of the geomagnetic Dst index are most valuable during intense storms, which are rare and poorly represented in training data. We present PHINN-2, a generative forecaster that conditions a flow-matching network on two summaries of a storm: its severity s (the negated Dst minimum), drawn from a generalized Pareto model fitted to the 1957&ndash;2025 storm record, and an event skeleton K, the set of persistent troughs in the 0-dimensional sublevel-set persistence diagram of the storm segment. The flow uses a Student-t base distribution, generalized-Pareto-tailed marginals and a severity-equivariant scaling that lets it reach depths beyond the training record. A verifier redraws paths whose persistence diagram lies far from the requested skeleton in bottleneck distance. Given 85 hours of observed Dst, PHINN-2 issues 1,000-member ensembles for the following 168 hours. We evaluated it on five storms withheld from all fitting, with an exclusion zone of 35 days around each, using models trained and frozen before any held-out forecast was made. Removing the skeleton raised the threshold-weighted CRPS at &minus;100 nT by {-d['D100']['estimate']:.2f} nT (95% block-bootstrap interval {-d['D100']['hi95']:.2f} to {-d['D100']['lo95']:.2f}), and the difference had the same sign in all three training seeds; at &minus;250 nT the reduction was {-d['D250']['estimate']:.2f} nT with an interval that included zero. PHINN-2 covered all five observed minima within its 10&ndash;90% range and achieved a threshold-weighted CRPS {-cx['TimesFM 3.0']['estimate']:.1f} nT lower than zero-shot TimesFM 3.0 (95% interval {-cx['TimesFM 3.0']['hi95']:.1f} to {-cx['TimesFM 3.0']['lo95']:.1f}). The severity model, refitted on 1957&ndash;1999 only, was not rejected on the 2000&ndash;2025 storms.</p></div>

<div class="box"><h2>Plain Language Summary</h2>
<p>Large geomagnetic storms disturb power grids, satellites and navigation. The Dst index tracks how strongly the ring current around Earth is energized, and forecasters want the full range of ways a storm could recover over the following week, not one best guess. Machine-learning forecasters struggle here because very large storms are rare. PHINN-2 tackles this by separating two questions: how severe a storm is, which we model with the statistics of extremes, and what shape it takes&mdash;how many dips it has, how deep and when&mdash;which we describe with a tool from topology. A generative neural network then draws many possible storm curves consistent with both. Tested on five major storms it never saw, including the May and October 2024 storms, PHINN-2 always bracketed the true storm minimum and outperformed a large pre-trained time-series model.</p></div>

<h2>1 Introduction</h2>
<p>The disturbance storm-time index Dst measures the globally averaged depression of the horizontal geomagnetic field at low latitudes and is the standard summary of ring-current intensity (Gonzalez et al., 1994; World Data Center for Geomagnetism, Kyoto et al., 2015). Its evolution through the main and recovery phases of a storm is well described, to first order, by driven-dissipative models in which solar-wind energy input injects ring-current energy that decays with a characteristic time (Burton et al., 1975; O&rsquo;Brien &amp; McPherron, 2000). Data-driven forecasters, including recurrent networks combined with Gaussian processes, extend lead times to several hours (Gruet et al., 2018), and machine learning in space weather more broadly has been reviewed by Camporeale (2019). Two difficulties remain for multi-day probabilistic forecasting. First, the events of greatest practical interest lie in the tail: intense storms with Dst below &minus;250 nT occur a few times per solar cycle, and the probability of still larger storms must be extrapolated (Tsubouchi &amp; Omura, 2007; Riley, 2012). Second, storms differ not only in depth but in structure&mdash;multiple-step main phases, secondary intensifications during recovery&mdash;and a forecast ensemble should reproduce that variety rather than a single smoothed decay.</p>
<p>Generic foundation models for time series, such as TimesFM (Das et al., 2024), can be applied to Dst without training, but they have no explicit representation of storm severity or structure. Earlier work proposed conditioning a generator of rare-event time series on Betti-number summaries of point-cloud embeddings (Yusuf et al., 2026), and a zero-shot evaluation of TimesFM on hourly Dst found that, although its median path tracked the storm, its scenario band was on average about five times wider than the observed range (Bhaduri, 2026b). Here we take a different route. We decompose a storm into a scalar severity s, for which extreme-value theory provides a principled tail model (Pickands, 1975; Davison &amp; Smith, 1990; Coles, 2001), and an event skeleton K, a small set of points from the persistence diagram of the storm segment that records each significant trough, its depth, its prominence and its timing (Edelsbrunner et al., 2002; Cohen-Steiner et al., 2009). Persistence diagrams are stable under perturbations of the input in the bottleneck distance (Cohen-Steiner et al., 2007), which makes them suitable both as conditioning information and as a check on generated paths. A conditional flow-matching network (Lipman et al., 2023) then generates hourly Dst paths given s, K and the observed prefix.</p>
<p>The central question of this paper is whether the skeleton adds forecast skill beyond severity alone. We answer it with a controlled ablation on held-out storms, alongside comparisons with variants that remove each tail mechanism, with zero-shot TimesFM, with statistical baselines and, as an upper reference, with a physics-backbone model given the observed future solar wind.</p>

<h2>2 Data</h2>
<p><b>Dst.</b> Hourly Dst from the World Data Center for Geomagnetism, Kyoto (World Data Center for Geomagnetism, Kyoto et al., 2015), 1957&ndash;2025, in the best available version (final, provisional or real-time, in that order of preference). <b>Solar wind.</b> Hourly OMNI data (King &amp; Papitashvili, 2005), used only by the driver-oracle reference model. <b>Storm sets.</b> The intense-storm (Dst &lt; &minus;100 nT, 2000&ndash;2025), moderate-storm and quiet-control lists and the 1957&ndash;2025 storm descriptor catalogue are those of Bhaduri (2026a). After exclusions (Section 4.1) the generator was trained on {196} storm windows (97 intense, 99 moderate) and 691 quiet windows, and the severity model on {sev['n_train']} catalogue storms spanning {sev['years']:.1f} years.</p>
<p><b>Frame.</b> Each window is aligned on storm onset, defined as the first hour of the run of Dst &le; &minus;50 nT containing the storm minimum t<sub>0</sub>, and spans 336 h from onset &minus; 72 h. Dst is expressed relative to a pre-storm baseline b, the median Dst over the 24 h ending 24 h before onset.</p>

<h2>3 The PHINN-2 Model</h2>
<p>Figure 1 summarizes the model. A forecast draws a severity s, then a skeleton K given s, then a path from the conditional flow given s, K and the observed prefix; a verifier accepts or redraws the path.</p>
<figure><img src="figures/fig1_pipeline.png" alt="PHINN-2 pipeline"><figcaption><b>Figure 1.</b> PHINN-2. Severity s is drawn from a generalized Pareto tail model with an empirical body; the skeleton K is drawn from a kernel-conditional prior given s; the conditional flow generates the 336-h window given s, K and the observed 85-h prefix; the verifier checks the path&rsquo;s persistence diagram against K and a physical floor, redrawing failed paths up to five times.</figcaption></figure>

<h3>3.1 Severity model</h3>
<p>Let S = &minus;min Dst of a storm. Above a threshold u = 100 nT, exceedances follow a generalized Pareto distribution (GPD),</p>
<p class="eq">P(S &gt; s | S &gt; u) = [1 + &xi;(s &minus; u)/&sigma;]<sup>&minus;1/&xi;</sup>,<span class="n">(1)</span></p>
<p>fitted by maximum likelihood to declustered catalogue minima (Davison &amp; Smith, 1990; Coles, 2001). The T-year return level is s<sub>T</sub> = u + (&sigma;/&xi;)[(&lambda;<sub>u</sub>T)<sup>&xi;</sup> &minus; 1], where &lambda;<sub>u</sub> is the annual exceedance rate. Moderate storms (50&ndash;100 nT) are represented by their empirical distribution. The fit gives &xi; = {sev['xi']:.3f}, &sigma; = {sev['sigma']:.1f} nT and &lambda;<sub>u</sub> = {sev['rate_tail_per_year']:.2f} yr<sup>&minus;1</sup>, with 10-, 50- and 100-year return levels of {rl[10]['level_nT']:.0f} ({rl[10]['lo95']:.0f}&ndash;{rl[10]['hi95']:.0f}), {rl[50]['level_nT']:.0f} ({rl[50]['lo95']:.0f}&ndash;{rl[50]['hi95']:.0f}) and {rl[100]['level_nT']:.0f} ({rl[100]['lo95']:.0f}&ndash;{rl[100]['hi95']:.0f}) nT (2,000-sample bootstrap 95% intervals; Figure 6).</p>

<h3>3.2 Event skeleton</h3>
<p>For a series x on the storm segment (onset &minus; 24 h to t<sub>0</sub> + 72 h) we compute the 0-dimensional sublevel-set persistence diagram by union&ndash;find with the elder rule, together with the essential pair closed at the segment maximum, as in extended persistence (Edelsbrunner et al., 2002; Cohen-Steiner et al., 2009). Each trough is a point (birth, death); its persistence death &minus; birth is its prominence. The skeleton K consists of the essential trough and up to five further troughs with persistence &ge; 15 nT, each encoded as (birth depth / s, persistence / s, time of birth relative to onset), with a presence mask (Figure 2). Across training storms the number of secondary troughs ranged from 0 to 5 and increased with severity (Spearman &rho; = 0.33, p &lt; 10<sup>&minus;5</sup>).</p>
<figure><img src="figures/fig2_skeleton.png" alt="skeleton example"><figcaption><b>Figure 2.</b> The event skeleton for the 17 March 2015 storm (a training storm). (a) Dst &minus; b with the skeleton troughs: the essential trough (filled) and secondary troughs with persistence &ge; 15 nT (open) on the storm segment (shaded). (b) The sublevel persistence diagram of the segment; points within 15 nT of the diagonal (grey band) are treated as noise.</figcaption></figure>

<h3>3.3 Skeleton prior</h3>
<p>At forecast time K is not observed and is drawn from p(K | s), a kernel-conditional set sampler: training storms are weighted by a Gaussian kernel in log s (bandwidth {0.171:.3f} by Silverman&rsquo;s rule), one is drawn, and its scaled skeleton points are jittered. Because the coordinates are scaled by s, the prior extends to severities beyond the record.</p>

<h3>3.4 Conditional flow</h3>
<p>Each training window y (Dst &minus; b) is divided by its own severity, y&prime; = 100 y / max(s, 20 nT), and mapped pointwise to the standard Laplace scale through a marginal transform with an empirical body between the 2% and 98% quantiles and GPD tails beyond. We train a velocity field v<sub>&theta;</sub> by conditional flow matching (Lipman et al., 2023) on the straight path x<sub>&tau;</sub> = (1 &minus; &tau;) z + &tau; y&prime;,</p>
<p class="eq">&#8466;(&theta;) = E<sub>&tau;, z, y&prime;</sub> &Vert; v<sub>&theta;</sub>(x<sub>&tau;</sub>, &tau;, c) &minus; (y&prime; &minus; z) &Vert;<sup>2</sup>,<span class="n">(2)</span></p>
<p>with base noise z drawn independently per hour from a Student-t distribution with &nu; = 5 degrees of freedom, so that the base itself is heavy-tailed. The conditioning c comprises the scaled prefix (a masked input channel, with prefix lengths of 0, 72, 85, 96 or 120 h sampled during training), features of s and b injected by feature-wise linear modulation (FiLM; Perez et al., 2018), and a permutation-invariant DeepSets embedding of K (Zaheer et al., 2017). The network is a 1-D convolutional U-Net (Ronneberger et al., 2015) with three down-sampling stages, 64 channels and {558017:,} parameters. Paths are generated by Euler integration with 64 steps, mapped back through the marginal transform and multiplied by s/100; the prefix hours are then replaced by the observed values. The scaling by s makes the depth of a generated path follow the requested severity by construction, so draws from the GPD tail beyond the deepest training storm reach the path.</p>

<h3>3.5 Verifier</h3>
<p>A generated path is accepted if (i) the bottleneck distance between the persistence diagram of its storm segment and K is at most 0.25 s, (ii) its minimum is not below &minus;1,423 nT, the upper 95% bound of the 500-year return level, and (iii) it differs from every training window by at least 10 nT in maximum absolute deviation, so that the ensemble is not padded with copies of past storms. Failed paths are redrawn up to five times and otherwise kept and flagged. Across held-out events and seeds, {100*fp_lo:.0f}&ndash;{100*fp_hi:.0f}% of PHINN-2 draws passed at the first attempt and at most {100*fl_hi:.1f}% remained flagged.</p>

<h3>3.6 Forecasting</h3>
<p>Given the observed prefix (onset &minus; 72 h to onset + 12 h, 85 h), s is drawn from the severity model truncated below at max(50 nT, the depth already observed), K from p(K | s), and the path from the flow. Each forecast has 1,000 members covering the 168 hours after the prefix.</p>

<h2>4 Experimental Design</h2>
<h3>4.1 Held-out storms</h3>
<p>Five storms were withheld: E1 (20 November 2003), E2 (3 February 2022, a moderate storm that peaked at &minus;62 nT in the forecast window), E3 (10&ndash;11 October 2024), E4 (10&ndash;11 May 2024) and E5 (12 November 2025). The onset times, conditioning windows and forecast windows are those of an earlier zero-shot TimesFM evaluation (Bhaduri, 2026b), whose code and ensembles are public (see Open Research) and which we re-use as baselines (Section 4.2). Every training window and catalogue storm whose span intersects [t<sub>0</sub> &minus; 21 d, t<sub>0</sub> + 14 d] of any held-out storm was removed from every fit. Each model was trained once on the remaining data, and all models were frozen, with file hashes recorded, before any held-out forecast was generated; each held-out storm was then forecast and scored once. The held-out storms are well known, and one of the authors (J.B.) had studied them in earlier work, so design choices such as the 15-nT noise threshold and the network size were made without fitting to these events but not in ignorance of them. A sixth storm (20 January 2026) could not be scored because the Dst record used ends on 31 December 2025.</p>

<h3>4.2 Models compared</h3>
<p>PHINN-2 (A1) is compared with five ablations trained identically: A2 removes K from the flow&rsquo;s conditioning and from the verifier (severity only); A3 replaces the Student-t base by a Gaussian; A4 removes the GPD-tailed marginal transform; A5 removes the physics floor; A7, in the style of the original PHINN (Yusuf et al., 2026), replaces s and K by single-scale Vietoris&ndash;Rips Betti curves of the delay-embedded prefix, computed with ripser (Tralie et al., 2018), with a Gaussian base and no marginal transform. External baselines are the zero-shot TimesFM 3.0 and TimesFM 2.5 ensembles (Das et al., 2024), an analog bootstrap (A8) and a jump-diffusion model (A9), all taken unchanged from the TimesFM evaluation (Bhaduri, 2026b) and re-scored here against Kyoto Dst with the same code. As an upper reference, A6 adds a Burton-type ring-current backbone with the O&rsquo;Brien &amp; McPherron (2000) injection and decay functions, driven by the <i>observed</i> future OMNI solar wind; because it uses information unavailable at forecast time it is reported separately. All trained models used three seeds (0, 1, 2), 3,000 optimizer steps (AdamW, weight decay 10<sup>&minus;4</sup>, one-cycle schedule, peak learning rate 2&times;10<sup>&minus;3</sup>, batch 64, half of each batch drawn from storm windows) on a CPU.</p>

<h3>4.3 Scores</h3>
<p>The primary score is the threshold-weighted continuous ranked probability score (twCRPS; Gneiting &amp; Ranjan, 2011) with the chaining function v(z) = min(z, t), which focuses on values below a threshold t (Allen et al., 2023):</p>
<p class="eq">twCRPS(F, y) = E|v(X) &minus; v(y)| &minus; &frac12; E|v(X) &minus; v(X&prime;)|, &nbsp; X, X&prime; ~ F independent,<span class="n">(3)</span></p>
<p>evaluated per hour with the ensemble estimator, averaged over the 168 hours, at t = &minus;100 and &minus;250 nT. Because twCRPS is a proper scoring rule (Gneiting &amp; Raftery, 2007), lower values indicate better forecasts in expectation. We also report the threshold-weighted energy score of the 168-h vector, the plain CRPS, the mean absolute error of the median path, and two coverage checks: whether the observed window minimum and the observed half-recovery hour fall within the ensemble&rsquo;s 10&ndash;90% range. For trained models, twCRPS is the mean over the three seeds; other quantities use the pooled 3,000 members. Uncertainty is quantified by a paired block bootstrap (K&uuml;nsch, 1989): 2,000 resamples of the seven 24-h blocks within each event, events weighted equally. We regard the skeleton as adding skill if the event-averaged difference D<sub>t</sub> = twCRPS(A1) &minus; twCRPS(A2) is negative at both thresholds, its 95% interval at &minus;100 nT excludes zero, and it is negative in at least two of the three seeds. A tail mechanism (A3&ndash;A5) is judged to contribute if its twCRPS at &minus;250 nT is worse than A1&rsquo;s with an interval excluding zero.</p>

<h3>4.4 Return-level calibration</h3>
<p>To test the severity model out of sample, we refitted it on 1957&ndash;1999 storms only and evaluated the 2000&ndash;2025 storms: a Kolmogorov&ndash;Smirnov test of the probability integral transform (PIT) of their minima, and the observed numbers of storms beyond the 10- and 50-year levels against Poisson 95% intervals.</p>

<h2>5 Results</h2>
<h3>5.1 Held-out forecasts</h3>
<p>Figure 3 shows the PHINN-2 ensembles for the four intense held-out storms. In each case the observed recovery lies within or close to the ensemble, the ensemble widens with lead time, and individual members reproduce secondary intensifications such as those that followed the May 2024 storm. The observed forecast-window minimum fell inside the 10&ndash;90% range for all five storms and the half-recovery hour for four (Table 2). The exception, E5, recovered to half its depth 9 h after the forecast start, faster than the 11&ndash;58 h range of the ensemble. Zero-shot TimesFM 3.0 recovered too slowly for E3 and E4 and covered the half-recovery hour only because its 90% bound extended to the end of the window.</p>
<figure><img src="figures/fig3_fans.png" alt="held-out fans"><figcaption><b>Figure 3.</b> PHINN-2 forecasts for the four intense held-out storms (3,000 members pooled over seeds): median, 25&ndash;75% and 10&ndash;90% ranges, with the TimesFM 3.0 median and observed Dst. Hour 0 is the start of the 168-h forecast window (onset + 13 h); the black curve before hour 0 is part of the observed prefix. Dotted lines mark the &minus;100 and &minus;250 nT thresholds.</figcaption></figure>

<p class="tcap"><b>Table 1.</b> Scores averaged over the five held-out storms with equal weight (nT; lower is better except coverage). twCRPS: mean over three training seeds; other scores use the pooled ensemble. Coverage counts storms whose observed minimum (min) or half-recovery hour (HR) lies within the 10&ndash;90% range. &dagger;A6 uses the observed future solar wind and is not a forecast available in practice.</p>
<table><tr><th>Model</th><th>twCRPS<br>&minus;100</th><th>twCRPS<br>&minus;250</th><th>twES<br>&minus;100</th><th>twES<br>&minus;250</th><th>CRPS</th><th>MAE<br>median</th><th>min<br>covered</th><th>HR<br>covered</th></tr>
{table1()}
</table>

<h3>5.2 Does the skeleton help?</h3>
<p>Removing the skeleton (A2) worsened the forecasts (Figure 4a). The event-averaged difference in twCRPS at &minus;100 nT was D<sub>&minus;100</sub> = {ci(d['D100'])} nT, negative in each seed ({', '.join(f"{v:.2f}" for v in d['D100_by_seed'].values())} nT for seeds 0, 1 and 2). At &minus;250 nT the difference was D<sub>&minus;250</sub> = {ci(d['D250'])} nT: negative, but with an interval that includes zero. The improvement therefore meets all three criteria set out in Section 4.3. The gain is concentrated in the intense storms: PHINN-2 scored better than the severity-only model on E1, E3, E4 and E5 at both thresholds, whereas for the moderate storm E2, where Dst barely crossed &minus;100 nT, the severity-only model scored better ({tw('A1','E2',100):.2f} against {tw('A2','E2',100):.2f} nT). The size of the gain varied between seeds; it was largest for seed 1, driven by E4. The skeleton also narrowed the ensemble&rsquo;s spread of minima: for E4 the 10&ndash;90% range of path minima was {R['events']['E4']['arms']['A1']['min_range'][0]:.0f} to {R['events']['E4']['arms']['A1']['min_range'][1]:.0f} nT for PHINN-2 and {R['events']['E4']['arms']['A2']['min_range'][0]:.0f} to {R['events']['E4']['arms']['A2']['min_range'][1]:.0f} nT without the skeleton, both containing the observed {R['events']['E4']['arms']['A1']['obs_min']:.0f} nT.</p>
<figure><img src="figures/fig4_ablation.png" alt="ablation"><figcaption><b>Figure 4.</b> (a) Effect of the skeleton: event-averaged twCRPS difference between PHINN-2 and the severity-only model at &minus;100 and &minus;250 nT, with 95% block-bootstrap intervals; diamonds are the per-seed differences at &minus;100 nT. (b) Effect of each tail mechanism at &minus;250 nT: variant minus full model (positive means the mechanism helps).</figcaption></figure>

<h3>5.3 Tail mechanisms</h3>
<p>At &minus;250 nT, replacing the Student-t base by a Gaussian raised twCRPS by {ci(tm['A3'], 'diff_vs_A1')} nT and removing the GPD-tailed marginals changed it by {ci(tm['A4'], 'diff_vs_A1')} nT; neither interval excludes zero. Removing the physics floor raised twCRPS by {tm['A5']['diff_vs_A1']:.4f} nT (95% CI {tm['A5']['lo95']:.4f} to {tm['A5']['hi95']:.4f}), a statistically detectable but negligible effect, because the floor almost never binds. On the held-out storms, therefore, the heavy-tailed components were not individually decisive. Without the GPD marginals (A4) the event-averaged twCRPS at &minus;100 nT was lower than PHINN-2&rsquo;s ({arm_row('A4')[0]:.2f} against {A1row[0]:.2f} nT), but the ensemble missed the minimum of E3 and covered one fewer half-recovery hour.</p>

<h3>5.4 Comparison with other forecasters</h3>
<p>Figure 5 and Table 1 compare PHINN-2 with the external baselines. Averaged over events, PHINN-2&rsquo;s twCRPS at &minus;100 nT was lower than that of TimesFM 3.0 by {-cx['TimesFM 3.0']['estimate']:.1f} nT (95% CI {-cx['TimesFM 3.0']['hi95']:.1f} to {-cx['TimesFM 3.0']['lo95']:.1f}), of the analog bootstrap by {-cx['A8']['estimate']:.1f} nT ({-cx['A8']['hi95']:.1f} to {-cx['A8']['lo95']:.1f}) and of the jump-diffusion model by {-cx['A9']['estimate']:.1f} nT ({-cx['A9']['hi95']:.1f} to {-cx['A9']['lo95']:.1f}). The largest gains were for E3 and E4, where TimesFM&rsquo;s recovery was far too slow; for E1, TimesFM 3.0 scored better ({tw('TimesFM 3.0','E1',100):.2f} against {tw('A1','E1',100):.2f} nT). The Betti-curve conditioned flow (A7) had a lower event-averaged twCRPS than PHINN-2 at &minus;100 nT ({arm_row('A7')[0]:.2f} against {A1row[0]:.2f} nT), but the difference was not significant (PHINN-2 minus A7: {cx['A7']['estimate']:.2f} nT, 95% CI {cx['A7']['lo95']:.2f} to {cx['A7']['hi95']:.2f}), and A7&rsquo;s ensembles were too narrow: they covered the observed minimum for one storm of five and the half-recovery hour for one. The driver oracle A6, which sees the observed future solar wind, was the most accurate model, as expected; the gap between it and PHINN-2 measures the value of solar-wind information that a Dst-only forecaster cannot have.</p>
<figure><img src="figures/fig5_twcrps.png" alt="twCRPS by event"><figcaption><b>Figure 5.</b> twCRPS at &minus;100 nT by held-out storm and model (log scale). PHINN-2 is highlighted. E2 is omitted because Dst crossed &minus;100 nT for only a few hours and all scores are near zero (Table 2).</figcaption></figure>

<p class="tcap"><b>Table 2.</b> Per-storm results for PHINN-2, the severity-only model and TimesFM 3.0. Observed minimum of the 168-h forecast window (nT) and observed half-recovery hour (h after forecast start, 6-h smoothed); twCRPS (nT); 10&ndash;90% ranges of path minima and of half-recovery hours (169 = no recovery within the window); P1: share of paths within the shape-match threshold of the TimesFM evaluation.</p>
<table><tr><th>Storm</th><th>Obs.<br>min</th><th>Obs.<br>HR</th><th>Model</th><th>twCRPS<br>&minus;100</th><th>twCRPS<br>&minus;250</th><th>Min range</th><th>Min<br>covered</th><th>HR range</th><th>HR<br>covered</th><th>P1</th></tr>
{table2()}
</table>

<h3>5.5 Return-level calibration</h3>
<p>Fitted on 1957&ndash;1999 only, the severity model gave &xi; = {rc['fit_1957_1999']['xi']:.3f} and &sigma; = {rc['fit_1957_1999']['sigma']:.1f} nT, close to the full fit. The PITs of the {rc['n_2000_2025']} storms of 2000&ndash;2025 were consistent with uniformity (KS statistic {rc['ks_stat']:.3f}, p = {rc['ks_p']:.2f}). Two storms exceeded the 10-year level of {rc['exceedances']['10y']['level_nT']:.0f} nT against {rc['exceedances']['10y']['expected']:.1f} expected (Poisson 95% interval 0&ndash;6), and none exceeded the 50-year level of {rc['exceedances']['50y']['level_nT']:.0f} nT against {rc['exceedances']['50y']['expected']:.2f} expected. Under the full training fit the held-out storm minima of E1, E3, E4 and E5 have return periods of roughly 1.4 to 16 years (Figure 6).</p>
<figure class="narrow"><img src="figures/fig6_return_levels.png" alt="return levels"><figcaption><b>Figure 6.</b> Severity model: training-catalogue storm minima at their empirical return periods, the GPD fit with bootstrap 95% intervals at 10, 50, 100 and 500 years, and the held-out storm minima placed on the fitted curve.</figcaption></figure>

<h2>6 Discussion</h2>
<p>The main finding is that a compact topological description of storm structure improves probabilistic Dst forecasts beyond what severity alone provides. The skeleton tells the flow how many significant troughs to produce, how deep and when; at forecast time it is unknown and is drawn from a prior conditioned on severity, so the gain does not come from information about the future storm but from a better-structured generative model. The effect is consistent in sign across seeds and across the four intense storms, where it matters most, but not for the moderate storm E2. That the improvement is clearer at &minus;100 nT than at &minus;250 nT is expected given how few hours of the held-out record lie below &minus;250 nT.</p>
<p>The heavy-tailed components behave as insurance rather than as sources of skill on these storms. None of the held-out storms was beyond the training record in depth (their return periods are below 20 years), so the Student-t base and GPD marginals, designed for extrapolation, had little to act on. Their value lies in the ability to issue physically sized forecasts for storms beyond the record, which the severity-equivariant scaling makes possible and which this held-out set cannot test.</p>
<p>Several limitations qualify these results. The evaluation rests on five storms, four of them intense, so per-event differences are noisy and the bootstrap intervals, which resample hours within events, do not capture between-storm variability. The skeleton&rsquo;s gain varied by a factor of about ten between seeds. Two simpler models scored comparably or better on twCRPS at &minus;100 nT, at the cost of worse coverage, so PHINN-2&rsquo;s advantage over them lies in calibration rather than in sharpness. The held-out storms were known in advance to one of the authors (J.B.). Scores for the recent storms use provisional or real-time Dst values, which may still be revised. The GPD shape parameter is sensitive to the threshold: at u = 150 nT, &xi; = {u150['xi']:.2f} and the 100-year level falls from {rl[100]['level_nT']:.0f} to {u150['return_levels'][2]['level_nT']:.0f} nT. Finally, PHINN-2 uses Dst alone; the driver-oracle reference shows the potential of coupling it to solar-wind forecasts.</p>

<h2>7 Conclusions</h2>
<p>PHINN-2 combines extreme-value statistics, persistent homology and conditional flow matching into a generative forecaster for geomagnetic storm recovery. On five held-out storms it outperformed a large pre-trained time-series model and two statistical baselines, bracketed every observed storm minimum, and gained skill from its topological skeleton in every training seed. Its design separates severity, which can be extrapolated with extreme-value theory, from structure, which can be learned from the record, and provides a basis for forecasting storms larger than any yet observed.</p>

<h2>Open Research</h2>
<p>The PHINN-2 code, trained-model hashes, the held-out forecast ensembles, scores and the scripts that produce every figure and table in this paper are available at <a href="{REPO}">{REPO}</a> (Bhaduri, 2026c). Dst data are from the World Data Center for Geomagnetism, Kyoto (World Data Center for Geomagnetism, Kyoto et al., 2015; <a href="https://doi.org/10.17593/14515-74000">doi:10.17593/14515-74000</a>); OMNI hourly data are from NASA&rsquo;s Space Physics Data Facility (Papitashvili &amp; King, 2020; <a href="https://omniweb.gsfc.nasa.gov">omniweb.gsfc.nasa.gov</a>). Storm lists and the descriptor catalogue are from Bhaduri (2026a). The TimesFM, analog-bootstrap and jump-diffusion ensembles were taken from the public repository <a href="https://github.com/jaybhaduri/Timesfm-Solar-Storm-Test">github.com/jaybhaduri/Timesfm-Solar-Storm-Test</a> at commit 9c76195 (Bhaduri, 2026d). TimesFM checkpoints are from <a href="https://github.com/google-research/timesfm">github.com/google-research/timesfm</a>. Persistent homology used GUDHI (Maria et al., 2014) and ripser (Tralie et al., 2018).</p>

<h2>Conflict of Interest Disclosure</h2>
<p>The authors are affiliated with CapaCloud Corp. The authors declare no conflicts of interest relevant to this study. This work received no external funding.</p>

<h2>Acknowledgments</h2>
<p>We thank the World Data Center for Geomagnetism, Kyoto, and the observatories that contribute to the Dst index, and NASA&rsquo;s Space Physics Data Facility for OMNI.</p>
<p><b>Use of AI tools.</b> Claude (Anthropic), a large language model, was used as an assistant throughout this work: to write and test the analysis and training code, to run the experiments, to prepare the figures, to draft and edit the manuscript text, and to check references against Crossref and publisher records. J.B. directed the study and reviewed all code, results and text. The authors take full responsibility for the content of this article.</p>

<h2>References</h2>
<div class="refs">
<p>Allen, S., Bhend, J., Martius, O., &amp; Ziegel, J. (2023). Weighted verification tools to evaluate univariate and multivariate probabilistic forecasts for high-impact weather events. <i>Weather and Forecasting</i>, 38(3), 499&ndash;516. https://doi.org/10.1175/WAF-D-22-0161.1</p>
<p>Bhaduri, J. (2026a). storm-catalogue-topology: code and derived data for a preregistered test of topological storm features and satellite-catalogue degradation (Version 1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.24436018</p>
<p>Bhaduri, J. (2026b). Forecasting a Gannon: Does a time-series foundation model know a superstorm when it sees one? <i>arXiv preprint</i> arXiv:2612.28912. https://doi.org/10.48550/arXiv.2612.28912</p>
<p>Bhaduri, J. (2026c). PHINN-SW-2: code, trained-model hashes, held-out forecast ensembles and scores for PHINN-2 [Software]. GitHub. https://github.com/jaybhaduri/PHINN-SW-2</p>
<p>Bhaduri, J. (2026d). Timesfm-Solar-Storm-Test: zero-shot TimesFM, analog-bootstrap and jump-diffusion Dst ensembles (commit 9c76195) [Software]. GitHub. https://github.com/jaybhaduri/Timesfm-Solar-Storm-Test</p>
<p>Burton, R. K., McPherron, R. L., &amp; Russell, C. T. (1975). An empirical relationship between interplanetary conditions and Dst. <i>Journal of Geophysical Research</i>, 80(31), 4204&ndash;4214. https://doi.org/10.1029/JA080i031p04204</p>
<p>Camporeale, E. (2019). The challenge of machine learning in space weather: Nowcasting and forecasting. <i>Space Weather</i>, 17(8), 1166&ndash;1207. https://doi.org/10.1029/2018SW002061</p>
<p>Cohen-Steiner, D., Edelsbrunner, H., &amp; Harer, J. (2007). Stability of persistence diagrams. <i>Discrete &amp; Computational Geometry</i>, 37(1), 103&ndash;120. https://doi.org/10.1007/s00454-006-1276-5</p>
<p>Cohen-Steiner, D., Edelsbrunner, H., &amp; Harer, J. (2009). Extending persistence using Poincar&eacute; and Lefschetz duality. <i>Foundations of Computational Mathematics</i>, 9(1), 79&ndash;103. https://doi.org/10.1007/s10208-008-9027-z</p>
<p>Coles, S. (2001). <i>An introduction to statistical modeling of extreme values</i>. Springer. https://doi.org/10.1007/978-1-4471-3675-0</p>
<p>Das, A., Kong, W., Sen, R., &amp; Zhou, Y. (2024). A decoder-only foundation model for time-series forecasting. In <i>Proceedings of the 41st International Conference on Machine Learning</i>, PMLR 235, 10148&ndash;10167.</p>
<p>Davison, A. C., &amp; Smith, R. L. (1990). Models for exceedances over high thresholds. <i>Journal of the Royal Statistical Society: Series B</i>, 52(3), 393&ndash;425. https://doi.org/10.1111/j.2517-6161.1990.tb01796.x</p>
<p>Edelsbrunner, H., Letscher, D., &amp; Zomorodian, A. (2002). Topological persistence and simplification. <i>Discrete &amp; Computational Geometry</i>, 28(4), 511&ndash;533. https://doi.org/10.1007/s00454-002-2885-2</p>
<p>Gneiting, T., &amp; Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. <i>Journal of the American Statistical Association</i>, 102(477), 359&ndash;378. https://doi.org/10.1198/016214506000001437</p>
<p>Gneiting, T., &amp; Ranjan, R. (2011). Comparing density forecasts using threshold- and quantile-weighted scoring rules. <i>Journal of Business &amp; Economic Statistics</i>, 29(3), 411&ndash;422. https://doi.org/10.1198/jbes.2010.08110</p>
<p>Gonzalez, W. D., Joselyn, J. A., Kamide, Y., Kroehl, H. W., Rostoker, G., Tsurutani, B. T., &amp; Vasyliunas, V. M. (1994). What is a geomagnetic storm? <i>Journal of Geophysical Research</i>, 99(A4), 5771&ndash;5792. https://doi.org/10.1029/93JA02867</p>
<p>Gruet, M. A., Chandorkar, M., Sicard, A., &amp; Camporeale, E. (2018). Multiple-hour-ahead forecast of the Dst index using a combination of long short-term memory neural network and Gaussian process. <i>Space Weather</i>, 16(11), 1882&ndash;1896. https://doi.org/10.1029/2018SW001898</p>
<p>King, J. H., &amp; Papitashvili, N. E. (2005). Solar wind spatial scales in and comparisons of hourly Wind and ACE plasma and magnetic field data. <i>Journal of Geophysical Research</i>, 110(A2), A02104. https://doi.org/10.1029/2004JA010649</p>
<p>K&uuml;nsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. <i>The Annals of Statistics</i>, 17(3), 1217&ndash;1241. https://doi.org/10.1214/aos/1176347265</p>
<p>Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., &amp; Le, M. (2023). Flow matching for generative modeling. In <i>The Eleventh International Conference on Learning Representations (ICLR 2023)</i>.</p>
<p>Maria, C., Boissonnat, J.-D., Glisse, M., &amp; Yvinec, M. (2014). The Gudhi library: Simplicial complexes and persistent homology. In <i>Mathematical Software &ndash; ICMS 2014</i>, Lecture Notes in Computer Science 8592, 167&ndash;174. https://doi.org/10.1007/978-3-662-44199-2_28</p>
<p>O&rsquo;Brien, T. P., &amp; McPherron, R. L. (2000). An empirical phase space analysis of ring current dynamics: Solar wind control of injection and decay. <i>Journal of Geophysical Research</i>, 105(A4), 7707&ndash;7719. https://doi.org/10.1029/1998JA000437</p>
<p>Papitashvili, N. E., &amp; King, J. H. (2020). OMNI hourly data set [Dataset]. NASA Space Physics Data Facility. https://doi.org/10.48322/1shr-ht18</p>
<p>Perez, E., Strub, F., de Vries, H., Dumoulin, V., &amp; Courville, A. (2018). FiLM: Visual reasoning with a general conditioning layer. <i>Proceedings of the AAAI Conference on Artificial Intelligence</i>, 32(1). https://doi.org/10.1609/aaai.v32i1.11671</p>
<p>Pickands, J. (1975). Statistical inference using extreme order statistics. <i>The Annals of Statistics</i>, 3(1), 119&ndash;131. https://doi.org/10.1214/aos/1176343003</p>
<p>Riley, P. (2012). On the probability of occurrence of extreme space weather events. <i>Space Weather</i>, 10(2), S02012. https://doi.org/10.1029/2011SW000734</p>
<p>Ronneberger, O., Fischer, P., &amp; Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. In <i>Medical Image Computing and Computer-Assisted Intervention &ndash; MICCAI 2015</i>, Lecture Notes in Computer Science 9351, 234&ndash;241. https://doi.org/10.1007/978-3-319-24574-4_28</p>
<p>Tralie, C., Saul, N., &amp; Bar-On, R. (2018). Ripser.py: A lean persistent homology library for Python. <i>Journal of Open Source Software</i>, 3(29), 925. https://doi.org/10.21105/joss.00925</p>
<p>Tsubouchi, K., &amp; Omura, Y. (2007). Long-term occurrence probabilities of intense geomagnetic storm events. <i>Space Weather</i>, 5(12), S12003. https://doi.org/10.1029/2007SW000329</p>
<p>World Data Center for Geomagnetism, Kyoto, Nos&eacute;, M., Iyemori, T., Sugiura, M., &amp; Kamei, T. (2015). Geomagnetic Dst index [Dataset]. https://doi.org/10.17593/14515-74000</p>
<p>Yusuf, E., Takahashi, R., &amp; Bhaduri, J. (2026). PHINN: Persistent homology inspired neural network for rare-event time series generation. <i>arXiv preprint</i> arXiv:2606.15452. https://doi.org/10.48550/arXiv.2606.15452</p>
<p>Zaheer, M., Kottur, S., Ravanbakhsh, S., P&oacute;czos, B., Salakhutdinov, R., &amp; Smola, A. J. (2017). Deep sets. In <i>Advances in Neural Information Processing Systems 30</i>.</p>
</div>
</body></html>
"""

out = HERE / "PHINN-2_manuscript.html"
out.write_text(HTML, encoding="utf8")
edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
pdf = HERE / "PHINN-2_manuscript.pdf"
if Path(edge).exists():
    subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", out.as_uri()], check=False, timeout=180)
print("wrote", out, pdf if pdf.exists() else "(no PDF)")
