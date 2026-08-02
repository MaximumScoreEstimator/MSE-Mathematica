"""Smoothing continuation (Horowitz-style), GPU autograd (any k).
See smooth_cont.README.md.

The indicator 1[dot >= 0] is replaced by the normal CDF Phi(dot / h) on
l2-normalized rows (the score is invariant to positive row scaling, so
normalizing makes one bandwidth meaningful for all rows).  A ladder of
shrinking bandwidths is optimized with Adam — many starts batched into one
tensor — warm-starting each stage from the previous one; the final betas
are re-scored with the true step objective and the best is polished with
exact line searches.  This is the continuation version of the repo's
maximizeSmoothed (smoothed.m).  No certificate.
"""
import numpy as np
import torch

from msegpu.allalgos import common
from msegpu import gpu_maxscore as gm
from msegpu.allalgos import line_ascent


def solve(A, starts=64, steps=250, ladder=(3.0, 1.0, 0.3, 0.1, 0.03),
          box=(-10.0, 10.0), lr=0.2, polish=True, seed=0, device=None):
    A = np.asarray(A, dtype=np.float64)
    k = A.shape[1] - 1
    device = gm.get_device(device)
    norms = np.linalg.norm(A, axis=1)
    An = A / np.maximum(norms, 1e-300)[:, None]
    o = torch.as_tensor(An[:, 0], dtype=torch.float32, device=device)
    n = torch.as_tensor(An[:, 1:], dtype=torch.float32, device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    lo, hi = float(box[0]), float(box[1])
    B = torch.rand(starts, k, generator=g, device=device) * (hi - lo) + lo
    B.requires_grad_(True)
    opt = torch.optim.Adam([B], lr=lr)
    for h in ladder:
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, h / ladder[0] + 0.1)
        for _ in range(steps):
            opt.zero_grad()
            vals = o[:, None] + n @ B.T                  # (N, starts)
            loss = -torch.special.ndtr(vals / h).sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                B.clamp_(lo, hi)
    with torch.no_grad():
        cand = B.detach().double().cpu().numpy()
    cnt = gm.scores(A, cand, device=device)
    b = int(np.argmax(cnt))
    beta, best = cand[b].tolist(), int(cnt[b])
    if polish:
        o_np, n_np = A[:, 0], A[:, 1:]
        cur = np.asarray(beta)
        for d_i in range(2 * k):
            d = np.zeros(k)
            d[d_i % k] = 1.0
            ts = line_ascent._line_candidates(o_np, n_np, cur, d)
            if not ts:
                continue
            Bc = np.array([cur + t * d for t in ts])
            c = gm.scores(A, Bc, device=device)
            j = int(np.argmax(c))
            if c[j] > best:
                best, cur = int(c[j]), Bc[j]
        beta = cur.tolist() if isinstance(cur, np.ndarray) else cur
    return {"best_count": int(best), "best_beta": list(beta),
            "starts": starts, "final_bandwidth": ladder[-1]}


def _args(ap):
    ap.add_argument("--starts", type=int, default=64)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--box", nargs=2, type=float, default=(-10.0, 10.0))


if __name__ == "__main__":
    common.standard_cli(solve, "smoothing continuation", _args)
