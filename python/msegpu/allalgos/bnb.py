"""Geometric branch-and-bound in beta-space (any k, box-bounded, anytime).
See bnb.README.md.

Bound: a row can be satisfied somewhere in a box iff its maximum over the
box, o_c + n_c.mid + |n_c|.half, is >= 0 (exact for linear rows); the box
upper bound is the satisfiable weight.  Best-first search splits the widest
dimension; box centers supply incumbents; boxes whose bound <= incumbent
are pruned.  Runs on the GPU in batches of boxes.  If the frontier empties,
the incumbent is the certified optimum within the box (up to fp64 rounding
of boundary rows); otherwise the result is anytime: incumbent + a valid
upper bound = certified gap.
"""
import numpy as np
import torch

from msegpu.allalgos import common
from msegpu import gpu_maxscore as gm


def solve(A, box=(-10.0, 10.0), max_nodes=1_000_000, batch=2048, warm=True,
          min_width=1e-10, seed=0, device=None):
    A = np.asarray(A, dtype=np.float64)
    k = A.shape[1] - 1
    device = gm.get_device(device)
    uniq, o, n, w = common.dedupe(A)
    o_t = torch.as_tensor(o, dtype=torch.float64, device=device)
    n_t = torch.as_tensor(n, dtype=torch.float64, device=device)
    na_t = n_t.abs()
    w_t = torch.as_tensor(w, dtype=torch.float64, device=device)
    lo0, hi0 = common.box_arrays(box, k)

    inc_count, inc_beta = -1, (lo0 + hi0) / 2.0
    if warm:
        dw = gm.de_maximize(A, box=tuple(box), pop=64, gens=150, seed=seed,
                            device=device)
        inc_count = dw["best_count"]
        inc_beta = np.asarray(dw["best_beta"])

    def bounds_and_centers(lo, hi):
        lo_t = torch.as_tensor(lo, dtype=torch.float64, device=device)
        hi_t = torch.as_tensor(hi, dtype=torch.float64, device=device)
        mid = (lo_t + hi_t) / 2.0
        half = (hi_t - lo_t) / 2.0
        vmax = o_t[:, None] + n_t @ mid.T + na_t @ half.T   # (L, B)
        ub = (w_t[:, None] * (vmax >= 0)).sum(0)
        vmid = o_t[:, None] + n_t @ mid.T
        cnt = (w_t[:, None] * (vmid >= 0)).sum(0)
        return (ub.cpu().numpy().astype(np.int64),
                cnt.cpu().numpy().astype(np.int64), mid.cpu().numpy())

    F_lo = lo0[None, :].copy()
    F_hi = hi0[None, :].copy()
    ub0, cnt0, mid0 = bounds_and_centers(F_lo, F_hi)
    F_ub = ub0
    if cnt0[0] > inc_count:
        inc_count, inc_beta = int(cnt0[0]), mid0[0]
    nodes = 1
    max_discarded_ub = -1

    while len(F_lo) and nodes < max_nodes:
        keep = F_ub > inc_count
        F_lo, F_hi, F_ub = F_lo[keep], F_hi[keep], F_ub[keep]
        if not len(F_lo):
            break
        take = min(batch, len(F_lo))
        top = np.argpartition(-F_ub, take - 1)[:take]
        rest = np.setdiff1d(np.arange(len(F_lo)), top, assume_unique=True)
        blo, bhi = F_lo[top], F_hi[top]
        F_lo, F_hi, F_ub = F_lo[rest], F_hi[rest], F_ub[rest]
        widths = bhi - blo
        too_small = widths.max(axis=1) <= min_width
        # split widest dimension of each box
        dim = np.argmax(widths, axis=1)
        mids = (blo[np.arange(take), dim] + bhi[np.arange(take), dim]) / 2.0
        c_lo = np.concatenate([blo, blo.copy()])
        c_hi = np.concatenate([bhi.copy(), bhi])
        c_hi[np.arange(take), dim] = mids
        c_lo[take + np.arange(take), dim] = mids
        ok = ~np.concatenate([too_small, too_small])
        if too_small.any():
            # boxes at the width floor are resolved by their center score;
            # their bound survives into the reported upper bound
            ub_small, _, _ = bounds_and_centers(blo[too_small],
                                                bhi[too_small])
            if len(ub_small):
                max_discarded_ub = max(max_discarded_ub,
                                       int(ub_small.max()))
        c_lo, c_hi = c_lo[ok], c_hi[ok]
        if len(c_lo):
            ub, cnt, mid = bounds_and_centers(c_lo, c_hi)
            b = int(np.argmax(cnt))
            if cnt[b] > inc_count:
                inc_count, inc_beta = int(cnt[b]), mid[b]
            live = ub > inc_count
            F_lo = np.concatenate([F_lo, c_lo[live]])
            F_hi = np.concatenate([F_hi, c_hi[live]])
            F_ub = np.concatenate([F_ub, ub[live]])
        nodes += take

    closed = len(F_lo) == 0 and nodes < max_nodes and max_discarded_ub <= inc_count
    upper = inc_count if closed else int(max(
        inc_count, F_ub.max() if len(F_ub) else -1, max_discarded_ub))
    rescored = common.rescore(A, inc_beta.tolist())
    return {"best_count": rescored, "best_beta": inc_beta.tolist(),
            "upper_bound": int(upper), "closed": bool(closed),
            "nodes": int(nodes)}


def _args(ap):
    ap.add_argument("--box", nargs=2, type=float, default=(-10.0, 10.0))
    ap.add_argument("--max-nodes", type=int, default=1_000_000,
                    dest="max_nodes")
    ap.add_argument("--batch", type=int, default=2048)


if __name__ == "__main__":
    common.standard_cli(solve, "geometric branch-and-bound", _args)
