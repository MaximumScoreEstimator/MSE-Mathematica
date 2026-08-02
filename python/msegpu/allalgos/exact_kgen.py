"""Exact certified optimum for generic k: brute vertex enumeration.
See exact_kgen.README.md.

The maximum is attained at a vertex = intersection of k hyperplanes with
independent normals, so ALL C(L,k) k-subsets are enumerated: batched k x k
solves + tolerance-inclusive GPU scoring select candidates within `margin`
of the fp64 best, which are then re-verified in exact rational arithmetic
(Gaussian elimination over Fractions).  Cost O(C(L,k) * L) — practical for
C(L,k) up to ~1e8-1e9 row-evals; the module refuses larger instances unless
--max-candidates is raised.  For k <= 3 prefer the specialized sweeps.
"""
import itertools
from fractions import Fraction
from math import comb

import numpy as np
import torch

from msegpu.allalgos import common
from msegpu import gpu_maxscore as gm


def _fraction_solve(M, rhs):
    """Exact solve of a k x k rational system; None if singular."""
    k = len(M)
    T = [list(M[i]) + [rhs[i]] for i in range(k)]
    for c in range(k):
        p = next((r for r in range(c, k) if T[r][c] != 0), None)
        if p is None:
            return None
        T[c], T[p] = T[p], T[c]
        for r in range(k):
            if r != c and T[r][c] != 0:
                f = T[r][c] / T[c][c]
                T[r] = [x - f * y for x, y in zip(T[r], T[c])]
    return [T[i][k] / T[i][i] for i in range(k)]


def solve(A, margin=3, max_candidates=int(2e8), seed=0, device=None):
    A = np.asarray(A, dtype=np.float64)
    k = A.shape[1] - 1
    device = gm.get_device(device)
    uniq, o, n, w = common.dedupe(A)
    hp = np.flatnonzero(np.any(n != 0.0, axis=1))
    L = len(uniq)
    total = comb(len(hp), k)
    if total > max_candidates:
        raise ValueError(
            f"C({len(hp)},{k}) = {total:.3g} vertices exceeds "
            f"max_candidates={max_candidates:.3g}; use the specialized "
            "sweeps (k<=3), MILP, or B&B instead")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    o_t = torch.as_tensor(o, dtype=torch.float64, device=device)
    n_t = torch.as_tensor(n, dtype=torch.float64, device=device)
    w_f = torch.as_tensor(w, dtype=torch.float32, device=device)

    # kgen needs ~2x the (rows x batch) budget of the bound passes (solve
    # matrices + two matmul products live concurrently) -> halve the target
    target = max(1, gm._bound_chunk_target(L, device) // 2)
    gen = itertools.combinations(hp.tolist(), k)
    best = -1
    cands = {}
    done = 0
    while True:
        batch = list(itertools.islice(gen, target))
        if not batch:
            break
        idx = torch.as_tensor(np.array(batch, dtype=np.int64), device=device)
        M = n_t[idx]                                    # (P, k, k)
        det = torch.linalg.det(M)
        ok = torch.isfinite(det) & (det != 0.0)
        if ok.any():
            idx_ok = idx[ok]
            V = torch.linalg.solve(M[ok], -o_t[idx_ok].unsqueeze(-1)) \
                .squeeze(-1)                            # (P_ok, k)
            del M, det
            vals = V @ n_t.T                            # (P_ok, L)
            vals += o_t[None, :]
            tol = V.abs() @ n_t.abs().T
            tol += o_t.abs()[None, :]
            tol += 1.0
            tol *= -1e-9
            cnt = (vals >= tol).to(torch.float32) @ w_f  # exact ints in f32
            del vals, tol
            m = int(cnt.max())
            best = max(best, m)
            hit = torch.nonzero(cnt >= best - margin).squeeze(1)
            for h in hit.cpu().numpy():
                cands[tuple(int(x) for x in idx_ok[h].cpu().numpy())] = None
            if len(cands) > 500_000:
                raise RuntimeError("candidate set exploded; data may be "
                                   "highly degenerate — raise margin logic")
        done += len(batch)

    if not cands:
        raise RuntimeError("no verifiable vertex candidates found")

    # exact rational verification
    of = [Fraction(float(x)) for x in o]
    nf = [[Fraction(float(x)) for x in n[r]] for r in range(L)]
    cert_best, cert_tuple, cert_v = -1, None, None
    ties = 0
    for tup in sorted(cands):
        Mf = [nf[r] for r in tup]
        rhs = [-of[r] for r in tup]
        v = _fraction_solve(Mf, rhs)
        if v is None:
            continue
        cnt = 0
        for r in range(L):
            if of[r] + sum(nf[r][c] * v[c] for c in range(k)) >= 0:
                cnt += int(w[r])
        if cnt > cert_best:
            cert_best, cert_tuple, cert_v, ties = cnt, tup, v, 1
        elif cnt == cert_best:
            ties += 1

    # interior float beta reproducing the certified count
    v_f = np.array([float(x) for x in cert_v])
    try:
        u = np.linalg.solve(n[list(cert_tuple)], np.ones(k))
        u /= np.linalg.norm(u)
    except np.linalg.LinAlgError:
        u = np.zeros(k)
    beta = v_f.tolist()
    scale = 1.0 + np.linalg.norm(v_f)
    for eps in (0.0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
        cand_b = (v_f + eps * scale * u).tolist()
        if common.rescore(A, cand_b) == cert_best:
            beta = cand_b
            break
    return {"best_count": int(cert_best), "best_beta": beta,
            "certified": True, "fp64_best": int(best),
            "n_vertices_enumerated": done, "n_verified": len(cands),
            "n_optimal_vertices": ties}


def _args(ap):
    ap.add_argument("--margin", type=int, default=3)
    ap.add_argument("--max-candidates", type=float, default=2e8,
                    dest="max_candidates")


if __name__ == "__main__":
    common.standard_cli(solve, "exact enumeration generic k", _args)
