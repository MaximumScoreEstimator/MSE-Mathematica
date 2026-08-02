"""Exact 2-flat block ascent (any k): each move restricts the problem to a
2D flat through the incumbent and solves THAT exactly with the k = 2
arrangement sweep. See flat2_ascent.README.md.

Within the flat spanned by orthonormal (u, v) at p0, row c becomes the 2D
constraint (o_c + n_c.p0) + s*(n_c.u) + t*(n_c.v) >= 0 — precisely the
input of gpu_maxscore._sweep_pass.  The within-flat optimum is >= S(p0)
(the vertex lemma applies inside the flat), so moves never regress.  At
k = 2 a single move IS the exact global solve.  No global certificate for
k > 2.
"""
import numpy as np

from msegpu.allalgos import common
from msegpu import gpu_maxscore as gm


def _flat_move(A, o, n, w1, beta, u, v, device):
    """Best candidate betas from exactly solving the 2-flat (p0=beta; u,v)."""
    o2 = o + n @ beta
    n2 = np.stack([n @ u, n @ v], axis=1)
    is_line2 = (n2[:, 0] != 0.0) | (n2[:, 1] != 0.0)
    if is_line2.sum() < 2:
        return None
    b_est, _ = gm._sweep_pass(o2, n2, w1, is_line2, device)
    _, cands = gm._sweep_pass(o2, n2, w1, is_line2, device, threshold=b_est)
    out = []
    for (i, j) in sorted(cands)[:64]:
        D = n2[i, 0] * n2[j, 1] - n2[i, 1] * n2[j, 0]
        if D == 0.0:
            continue
        s = (-o2[i] * n2[j, 1] + o2[j] * n2[i, 1]) / D
        t = (-n2[i, 0] * o2[j] + n2[j, 0] * o2[i]) / D
        base = beta + s * u + t * v
        out.append(base)
        eps = 1e-7 * (1.0 + abs(s) + abs(t))
        try:
            du, dv = np.linalg.solve(n2[[i, j]], np.ones(2))
            step = (du * u + dv * v)
            step /= max(np.linalg.norm(step), 1e-30)
            out.append(base + eps * step)
        except np.linalg.LinAlgError:
            pass
    return out or None


def solve(A, starts=8, flats=30, box=(-10.0, 10.0), seed=0, device=None):
    A = np.asarray(A, dtype=np.float64)
    o, n = A[:, 0], A[:, 1:]
    k = n.shape[1]
    if k == 1:  # no 2-flats in a 1-D space: the exact 1-D solver IS the move
        from msegpu.allalgos import exact_k1
        res = exact_k1.solve(A)
        return {"best_count": res["best_count"],
                "best_beta": res["best_beta"], "n_moves": 1, "starts": 1,
                "exact_at_k2": False, "delegated_to": "exact_k1"}
    w1 = np.ones(len(A), dtype=np.int64)
    device = gm.get_device(device)
    rng = np.random.default_rng(seed)
    coord_pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    best_count, best_beta = -1, None
    n_moves = 0
    for s in range(starts):
        beta = rng.uniform(box[0], box[1], k)
        cur = common.rescore(A, beta.tolist())
        stale, turn = 0, 0
        while stale < flats:
            if turn < len(coord_pairs):
                i, j = coord_pairs[turn]
                u = np.zeros(k)
                v = np.zeros(k)
                u[i] = 1.0
                v[j] = 1.0
            else:
                Q, _ = np.linalg.qr(rng.normal(size=(k, 2)))
                u, v = Q[:, 0], Q[:, 1]
            turn = (turn + 1) % (2 * len(coord_pairs))
            cand = _flat_move(A, o, n, w1, beta, u, v, device)
            if cand is None:
                stale += 1
                continue
            B = np.array(cand)
            cnt = gm.scores(A, B, device=device)
            m = int(np.argmax(cnt))
            if cnt[m] > cur:
                beta, cur = B[m], int(cnt[m])
                stale = 0
                n_moves += 1
            else:
                stale += 1
            if k == 2:
                break  # a single flat move IS the exact global solve
        if cur > best_count:
            best_count, best_beta = cur, beta
        if k == 2 and s == 0:
            break
    return {"best_count": int(best_count), "best_beta": best_beta.tolist(),
            "n_moves": n_moves, "starts": starts,
            "exact_at_k2": bool(k == 2)}


def _args(ap):
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--flats", type=int, default=30)
    ap.add_argument("--box", nargs=2, type=float, default=(-10.0, 10.0))


if __name__ == "__main__":
    common.standard_cli(solve, "exact 2-flat ascent", _args)
