"""Build training windows and skeletons (training storms only) -> outputs/training.npz, and
print skeleton diagnostics."""
import json

import numpy as np
from scipy import stats

from phinn2 import data as D
from phinn2.skeleton_prior import SkeletonPrior

tw = D.training_windows()
X, s, Q = tw["X"], tw["s"], tw["Q"]
prior, ks = SkeletonPrior.from_windows(X, s, t0_idx=tw["t0_idx"])
n_sec = np.array([k.mask.sum() - 1 for k in ks])
mp = np.array([k.points[0, 2] for k in ks])
np.savez_compressed("outputs/training.npz", X=X, s=s, Q=Q, b=tw["b"], Qb=tw["Qb"], onset=tw["onset"], Qonset=tw["Qonset"], cls=tw["cls"], ids=np.array(tw["ids"]),
                    t0_idx=tw["t0_idx"], K=np.stack([k.points for k in ks]), Kmask=np.stack([k.mask for k in ks]))
rng = np.random.default_rng(0)
diag = dict(n_storm_windows=int(len(X)), n_intense=int((tw["cls"] == "intense").sum()),
            n_moderate=int((tw["cls"] == "moderate").sum()), n_quiet_windows=int(len(Q)),
            secondary_troughs_counts={int(k): int(v) for k, v in zip(*np.unique(n_sec, return_counts=True))},
            spearman_nsec_vs_s=list(map(float, stats.spearmanr(n_sec, s))),
            essential_time_from_onset_h_median=float(np.median(mp)),
            essential_time_iqr=[float(np.percentile(mp, 25)), float(np.percentile(mp, 75))],
            prior_bandwidth_logs=float(prior.bandwidth),
            prior_effective_n={str(v): prior.effective_n(v) for v in (80, 150, 300, 500, 800)},
            prior_mean_secondary={str(v): float(np.mean([k.mask.sum() - 1 for k in prior.sample(np.full(500, v), rng)]))
                                  for v in (80, 150, 300, 500, 800)},
            quiet_window_min_nT_median=float(np.median(Q.min(1))),
            storm_window_s_range=[float(s.min()), float(s.max())])
json.dump(diag, open("outputs/skeleton_diagnostics.json", "w"), indent=1)
print(json.dumps(diag, indent=1))
