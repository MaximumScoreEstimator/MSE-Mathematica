"""Exact line-search ascent (any k): every move is the GLOBAL optimum along
its line, computed exactly in O(N log N). See line_ascent.README.md.

Along beta + t*d the score is a step function of t with breakpoints
t_c = -(row value)/(row slope); sorting them and prefix-summing the +-w
sign-flips yields the exact 1D maximizer.  Cycling coordinate directions and
random directions, multistarted, gives a powerful plateau-proof local
method.  No global certificate.
"""
import numpy as np

from msegpu.allalgos import common
from msegpu import gpu_maxscore as gm


def _line_candidates(o, n, beta, d):
    """Candidate t values for max_t S(beta + t d): best breakpoint plus the
    midpoints of its adjacent segments (fp64 estimates; the caller re-scores
    candidates with the true objective)."""
    vals = o + n @ beta
    slope = n @ d
    ln = slope != 0.0
    if not ln.any():
        return []
    t = -vals[ln] / slope[ln]
    order = np.argsort(t)
    t_s = t[order]
    delta = np.where(slope[ln][order] > 0, 1, -1)
    s_start = int((slope < 0).sum() + ((slope == 0) & (vals >= 0)).sum())
    run = s_start + np.cumsum(delta)
    vert = np.maximum(run, run - delta)
    b = int(np.argmax(vert))
    out = [t_s[b]]
    if b > 0:
        out.append(0.5 * (t_s[b - 1] + t_s[b]))
    else:
        out.append(t_s[b] - 1.0)
    if b < len(t_s) - 1:
        out.append(0.5 * (t_s[b] + t_s[b + 1]))
    else:
        out.append(t_s[b] + 1.0)
    eps = 1e-9 * (1.0 + abs(t_s[b]))
    out += [t_s[b] - eps, t_s[b] + eps]
    return out


def solve(A, starts=16, box=(-10.0, 10.0), rounds=40, seed=0, device=None):
    A = np.asarray(A, dtype=np.float64)
    o, n = A[:, 0], A[:, 1:]
    k = n.shape[1]
    rng = np.random.default_rng(seed)
    best_count, best_beta = -1, None
    n_moves = 0
    for s in range(starts):
        beta = rng.uniform(box[0], box[1], k)
        cur = common.rescore(A, beta.tolist())
        stale, turn = 0, 0
        while stale < rounds:
            if turn < k:
                d = np.zeros(k)
                d[turn % k] = 1.0
            else:
                d = rng.normal(size=k)
                d /= np.linalg.norm(d)
            turn = (turn + 1) % (2 * k)
            ts = _line_candidates(o, n, beta, d)
            if not ts:
                stale += 1
                continue
            B = np.array([beta + t * d for t in ts])
            cnt = gm.scores(A, B, device=device)
            j = int(np.argmax(cnt))
            if cnt[j] > cur:
                beta, cur = B[j], int(cnt[j])
                stale = 0
                n_moves += 1
            else:
                stale += 1
        if cur > best_count:
            best_count, best_beta = cur, beta
    return {"best_count": int(best_count), "best_beta": best_beta.tolist(),
            "n_moves": n_moves, "starts": starts}


def _args(ap):
    ap.add_argument("--starts", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--box", nargs=2, type=float, default=(-10.0, 10.0))


if __name__ == "__main__":
    common.standard_cli(solve, "exact line-search ascent", _args)
