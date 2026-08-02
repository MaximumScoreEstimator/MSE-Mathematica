"""VC subsample-exact reduction: exact optimum on random row subsamples +
uniform-convergence guarantee (any k; exact subsolver for k <= 3).
See vc_subsample.README.md.

Halfspace indicators over R^k have VC dimension k+1, so for an iid sample
of m rows, with probability >= 1 - delta,

    sup_beta | S_m(beta)/m - S(beta)/N |  <=  eps(m)
    eps(m) = 2 sqrt( ((k+1) ln(2 e m / (k+1)) + ln(4/delta)) / m )

Maximizing EXACTLY on the subsample therefore lands within 2*eps(m)*N of
the true maximum (whp).  Each repetition solves its subsample with the
certified enumerators (k <= 3) or 2-flat ascent (k > 3); candidates are
re-scored on the FULL data and the best is returned.
"""
import numpy as np

from msegpu.allalgos import common
from msegpu import gpu_maxscore as gm
from msegpu import gpu_maxscore_k3 as g3
from msegpu.allalgos import flat2_ascent


def epsilon_bound(m, k, delta):
    d = k + 1
    return 2.0 * np.sqrt((d * np.log(2.0 * np.e * m / d)
                          + np.log(4.0 / delta)) / m)


def solve(A, m=400, B=8, delta=0.05, seed=0, device=None):
    A = np.asarray(A, dtype=np.float64)
    N, dcols = A.shape
    k = dcols - 1
    m = min(m, N)
    rng = np.random.default_rng(seed)
    best_count, best_beta = -1, None
    for rep in range(B):
        idx = rng.choice(N, size=m, replace=False)
        sub = A[idx]
        if k == 2:
            res = gm.enumerate_exact(sub, device=device)
        elif k == 3:
            res = g3.enumerate_exact_k3(sub, device=device)
        else:
            res = flat2_ascent.solve(sub, starts=6, flats=25,
                                     seed=seed + rep, device=device)
        beta = res["best_beta"]
        cnt = common.rescore(A, beta)
        if cnt > best_count:
            best_count, best_beta = cnt, beta
    return {"best_count": int(best_count), "best_beta": list(best_beta),
            "epsilon_bound": float(epsilon_bound(m, k, delta)),
            "m": int(m), "B": int(B), "delta": float(delta),
            "subsolver": ("exact" if k <= 3 else "flat2_ascent")}


def _args(ap):
    ap.add_argument("--m", type=int, default=400)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--delta", type=float, default=0.05)


if __name__ == "__main__":
    common.standard_cli(solve, "VC subsample-exact", _args)
