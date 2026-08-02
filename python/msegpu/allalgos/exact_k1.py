"""Exact certified optimum for k = 1 (noAttr == 2): breakpoint scan.
See exact_k1.README.md.

Each row is o_c + a_c * b >= 0.  Constant rows (a_c == 0) contribute a fixed
base.  Line rows have one breakpoint t_c = -o_c / a_c: satisfied for
b >= t_c when a_c > 0, for b <= t_c when a_c < 0 (both INCLUSIVE — ties
count).  The score is a step function of b whose maximum is attained at a
breakpoint, so sorting the N breakpoints and prefix-summing solves the
problem exactly in O(N log N).  Top candidates are re-verified in exact
rational arithmetic.
"""
from fractions import Fraction

import numpy as np

from msegpu.allalgos import common


def solve(A, margin=3, seed=0, device=None):
    A = np.asarray(A, dtype=np.float64)
    if A.shape[1] != 2:
        raise ValueError(f"exact_k1 requires noAttr == 2; got {A.shape[1]}")
    uniq, o, n, w = common.dedupe(A)
    a = n[:, 0]
    base = int(w[(a == 0.0) & (o >= 0.0)].sum())
    line = a != 0.0
    if not line.any():
        return {"best_count": base, "best_beta": [0.0], "certified": True,
                "n_optimal_breakpoints": 0}
    ol, al, wl = o[line], a[line], w[line]
    t = -ol / al
    order = np.argsort(t)
    t_s, a_s, w_s = t[order], al[order], wl[order]
    delta = np.where(a_s > 0, w_s, -w_s)
    s_start = base + int(wl[al < 0].sum())
    run = s_start + np.cumsum(delta)
    before = run - delta
    # score AT breakpoint: rows crossing here with a > 0 flip -,0,+ so they
    # count at the tie; rows with a < 0 are still satisfied at their own tie
    vert = np.maximum(run, before)
    fp64_best = int(vert.max())

    # exact rational verification of everything within margin
    cand = np.flatnonzero(vert >= fp64_best - margin)
    of = [Fraction(float(x)) for x in ol]
    af = [Fraction(float(x)) for x in al]
    lidx = np.flatnonzero(line)

    def exact_count(tf):
        cnt = base
        for r in range(len(ol)):
            val = of[r] + af[r] * tf
            if val >= 0:
                cnt += int(wl[r])
        return cnt

    best, best_t = -1, None
    for c in cand:
        r = order[c]
        tf = -of[r] / af[r]
        cnt = exact_count(tf)
        if cnt > best:
            best, best_t = cnt, tf
    ties = 0
    for c in cand:
        r = order[c]
        if exact_count(-of[r] / af[r]) == best:
            ties += 1

    # a float beta that reproduces the certified count under fp64 scoring
    t_star = float(best_t)
    neighbors = [t_star]
    pos = np.searchsorted(t_s, t_star)
    if pos > 0:
        neighbors.append((t_s[pos - 1] + t_star) / 2.0)
    if pos < len(t_s) - 1:
        neighbors.append((t_star + t_s[min(pos + 1, len(t_s) - 1)]) / 2.0)
    neighbors += [t_star - 1e-9 * (1 + abs(t_star)),
                  t_star + 1e-9 * (1 + abs(t_star))]
    beta = t_star
    for cnd in neighbors:
        if common.rescore(A, [cnd]) == best:
            beta = cnd
            break
    return {"best_count": int(best), "best_beta": [float(beta)],
            "certified": True, "fp64_best": fp64_best,
            "n_optimal_breakpoints": int(ties),
            "uniq_line_rows": len(lidx)}


def _args(ap):
    ap.add_argument("--margin", type=int, default=3)


if __name__ == "__main__":
    common.standard_cli(solve, "exact enumeration k=1", _args)
