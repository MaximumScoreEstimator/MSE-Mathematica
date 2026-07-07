"""GPU maximization of the (unsmoothed) Maximum Score objective.

Python/PyTorch port of the MSE-Mathematica objective

    objective[dataArray_, b__] := Total@UnitStep@(dataArray . Prepend[{b}, coefficient1])

conventions (must match Mathematica exactly):
  * dataArray rows = inequalities, columns = attributes  (numIneqs x noAttr)
  * extended vector = (coefficient1, b1, ..., b_{noAttr-1}),  coefficient1 = 1
  * an inequality is satisfied when the dot product is >= 0 (UnitStep[0] == 1)
  * the score (count of satisfied inequalities) is MAXIMIZED

methods:
  * scores()          - batched exact-fp64 (or fp32) objective evaluation, chunked for VRAM
  * sobol_scan()      - quasi-random box scan, fp32 search + fp64 rescore
  * de_maximize()     - differential evolution on the GPU, fp32 search + fp64 rescore
  * enumerate_exact() - CERTIFIED global optimum for k = 2 free parameters:
                        the score is piecewise constant on the cells of the line
                        arrangement {a0 + a1 b1 + a2 b2 = 0}; with ties counted as
                        satisfied the maximum is attained at an arrangement vertex,
                        so sweeping every line (O(N^2 log N)) finds it.  Top
                        candidates are re-verified in exact rational arithmetic.

usage:
  python gpu_maxscore.py m1small.dataArray.csv --golden m1small.golden.csv \
         --groupids m1small.groupIDs.csv
"""

from __future__ import annotations

import argparse
import time
from fractions import Fraction

import numpy as np
import torch

ELEM_BUDGET = 48 << 20  # max elements of a (rows x batch) intermediate (~384 MB fp64)

# --paranoid error-bound constants (see _paranoid_bound_pass for the proof)
PAR_EPS = 2.0 ** -47     # 64u for fp64 (u = 2^-53); needed bound is ~5.1u
PAR_ABS = 1e-290         # guards hypothetical subnormal monomials
PAR_BUDGET = 128 << 20   # pair-chunk sizing for the bound pass (~2.5 GB peak)


def get_device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_dataarray(path):
    """Load an export_dataArray.wls CSV -> (numIneqs, noAttr) float64 array."""
    A = np.loadtxt(path, delimiter=",", dtype=np.float64)
    if A.ndim == 1:
        A = A[None, :]
    return A


def _extend(B, coefficient1, dtype, device):
    """(M, k) candidates -> (M, k+1) extended vectors (c1, b1, ..., bk)."""
    B = torch.as_tensor(B, dtype=dtype, device=device)
    if B.ndim == 1:
        B = B[None, :]
    c = torch.full((B.shape[0], 1), float(coefficient1), dtype=dtype, device=device)
    return torch.cat([c, B], dim=1)


def scores(A, B, coefficient1=1.0, dtype=torch.float64, device=None, chunk=None):
    """Objective counts for a batch of candidates.

    A: (N, d) dataArray, B: (M, d-1) candidate b-vectors -> (M,) int64 counts.
    Exact reproduction of Mathematica's objective when dtype=float64.
    """
    device = get_device(device)
    A_t = torch.as_tensor(np.asarray(A), dtype=dtype, device=device)
    ext = _extend(np.asarray(B, dtype=np.float64), coefficient1, dtype, device)
    N = A_t.shape[0]
    M = ext.shape[0]
    if chunk is None:
        chunk = max(1, min(M, ELEM_BUDGET // max(N, 1)))
    out = torch.empty(M, dtype=torch.int64, device=device)
    for i in range(0, M, chunk):
        P = A_t @ ext[i:i + chunk].T                       # (N, m)
        out[i:i + chunk] = (P >= 0).sum(dim=0)
    return out.cpu().numpy()


# --------------------------------------------------------------------------
# stochastic global search
# --------------------------------------------------------------------------

def sobol_scan(A, n=1 << 17, box=(-10.0, 10.0), coefficient1=1.0, seed=0,
               top=64, device=None):
    """Quasi-random scan of the box: fp32 search, fp64 rescore of the top set."""
    device = get_device(device)
    A_np = np.asarray(A)
    k = A_np.shape[1] - 1
    eng = torch.quasirandom.SobolEngine(dimension=k, scramble=True, seed=seed)
    B = (eng.draw(n).to(torch.float64) * (box[1] - box[0]) + box[0]).numpy()
    c32 = scores(A_np, B, coefficient1, torch.float32, device)
    order = np.argsort(c32)[::-1][:top].copy()
    c64 = scores(A_np, B[order], coefficient1, torch.float64, device)
    best = int(np.argmax(c64))
    return {
        "best_count": int(c64[best]),
        "best_beta": B[order[best]].tolist(),
        "n_evaluated": n,
        "top": [(int(c), b.tolist()) for c, b in zip(c64, B[order])],
    }


def de_maximize(A, box=(-10.0, 10.0), pop=128, gens=300, F=0.8, CR=0.9,
                coefficient1=1.0, seed=0, device=None):
    """Differential evolution (rand/1/bin) with fp32 GPU fitness.

    Plateau-friendly: trials with EQUAL fitness replace their target, letting
    the population drift across the piecewise-constant cells.
    """
    device = get_device(device)
    A32 = torch.as_tensor(np.asarray(A), dtype=torch.float32, device=device)
    N, d = A32.shape
    k = d - 1
    g = torch.Generator(device=device).manual_seed(seed)

    def fitness(P):  # P: (pop, k) fp32
        ext = torch.cat(
            [torch.full((P.shape[0], 1), float(coefficient1),
                        dtype=torch.float32, device=device), P], dim=1)
        return ((A32 @ ext.T) >= 0).sum(dim=0)

    lo, hi = float(box[0]), float(box[1])
    X = torch.rand(pop, k, generator=g, device=device) * (hi - lo) + lo
    fit = fitness(X)
    for _ in range(gens):
        r = torch.randint(0, pop, (3, pop), generator=g, device=device)
        mut = (X[r[0]] + F * (X[r[1]] - X[r[2]])).clamp_(lo, hi)
        cross = torch.rand(pop, k, generator=g, device=device) < CR
        jrand = torch.randint(0, k, (pop,), generator=g, device=device)
        cross[torch.arange(pop, device=device), jrand] = True
        trial = torch.where(cross, mut, X)
        tfit = fitness(trial)
        adv = tfit >= fit
        X[adv] = trial[adv]
        fit[adv] = tfit[adv]
    b = int(torch.argmax(fit))
    beta = X[b].double().cpu().numpy()
    c64 = scores(np.asarray(A), beta[None, :], coefficient1,
                 torch.float64, device)[0]
    return {"best_count": int(c64), "best_beta": beta.tolist(),
            "n_evaluated": pop * (gens + 1)}


# --------------------------------------------------------------------------
# exact enumeration (k = 2): line-arrangement sweep + rational certification
# --------------------------------------------------------------------------

def _dedupe(A, coefficient1):
    """Collapse bitwise-identical rows into weighted unique rows."""
    uniq, w = np.unique(np.asarray(A, dtype=np.float64), axis=0,
                        return_counts=True)
    o = float(coefficient1) * uniq[:, 0]           # constant offset per row
    n = uniq[:, 1:3]                               # line normal per row
    is_line = ~((n[:, 0] == 0.0) & (n[:, 1] == 0.0))
    return uniq, o, n, w.astype(np.int64), is_line


def _sweep_pass(o, n, w, is_line, device, threshold=None):
    """Sweep every line of the arrangement.

    Returns (best, cands): best fp64-estimated vertex score, and - when
    threshold is given - the set of candidate row pairs {(i, j)} whose
    vertex estimate is >= threshold.
    """
    L = len(o)
    lines = np.flatnonzero(is_line)
    o_t = torch.as_tensor(o, dtype=torch.float64, device=device)
    n_t = torch.as_tensor(n, dtype=torch.float64, device=device)
    w_t = torch.as_tensor(w, dtype=torch.int64, device=device)
    block = max(1, min(len(lines), ELEM_BUDGET // (8 * max(L, 1))))
    best = -1
    cands = set()
    for s in range(0, len(lines), block):
        I = torch.as_tensor(lines[s:s + block], device=device)
        nI = n_t[I]                                          # (B, 2)
        nn = (nI * nI).sum(1)
        p0 = (-o_t[I] / nn)[:, None] * nI                    # closest point to origin
        d = torch.stack([-nI[:, 1], nI[:, 0]], dim=1)        # direction along line
        alpha = p0 @ n_t.T + o_t[None, :]                    # (B, L) value at p0
        beta = d @ n_t.T                                     # (B, L) slope along line
        rows = torch.arange(I.shape[0], device=device)
        alpha[rows, I] = 0.0                                 # row i lies on line i
        beta[rows, I] = 0.0
        par = beta == 0.0
        t = torch.where(par, torch.inf, -alpha / beta)
        sgn = torch.where(beta > 0, w_t, -w_t)               # (B, L) via broadcast
        delta = torch.where(par, torch.zeros_like(sgn), sgn)
        s_start = (w_t[None, :] * ((beta < 0) | (par & (alpha >= 0)))).sum(1)
        t_sorted, order = torch.sort(t, dim=1)
        d_sorted = torch.gather(delta, 1, order)
        run = s_start[:, None] + torch.cumsum(d_sorted, dim=1)
        vert = torch.maximum(run, run - d_sorted)            # score AT the vertex
        vert[torch.isinf(t_sorted)] = -1                     # parallels: no vertex
        best = max(best, int(vert.max()))
        if threshold is not None:
            bi, k_pos = torch.nonzero(vert >= threshold, as_tuple=True)
            if k_pos.numel():
                j = order[bi, k_pos]                         # original row index
                for b_i, j_i in zip(I[bi].cpu().numpy(), j.cpu().numpy()):
                    cands.add((min(int(b_i), int(j_i)),
                               max(int(b_i), int(j_i))))
    return best, cands


def _brute_pass(o, n, w, is_line, device, threshold=None):
    """Independent exact method: evaluate all C(L,2) pairwise vertices.

    Tolerance-inclusive counting (>= -tol) so fp64 rounding at the vertex
    cannot silently drop the two defining (tied) rows; the rational
    verification afterwards decides the true counts.
    """
    lines = np.flatnonzero(is_line)
    o_t = torch.as_tensor(o, dtype=torch.float64, device=device)
    n_t = torch.as_tensor(n, dtype=torch.float64, device=device)
    w_t = torch.as_tensor(w, dtype=torch.int64, device=device)
    Lr = len(o)
    best = -1
    cands = set()
    li = torch.as_tensor(lines, device=device)
    for a in range(len(lines)):
        i = int(lines[a])
        J = li[a + 1:]
        if J.numel() == 0:
            break
        D = n_t[i, 0] * n_t[J, 1] - n_t[i, 1] * n_t[J, 0]
        ok = D != 0
        J, D = J[ok], D[ok]
        vx = (-o_t[i] * n_t[J, 1] + o_t[J] * n_t[i, 1]) / D
        vy = (-n_t[i, 0] * o_t[J] + n_t[J, 0] * o_t[i]) / D
        V = torch.stack([vx, vy], dim=1)                     # (m, 2)
        chunk = max(1, ELEM_BUDGET // (8 * Lr))
        for s in range(0, V.shape[0], chunk):
            Vc = V[s:s + chunk]
            val = o_t[None, :] + Vc @ n_t.T                  # (m, Lr)
            tol = 1e-9 * (o_t.abs()[None, :]
                          + Vc.abs() @ n_t.abs().T + 1.0)
            cnt = (w_t[None, :] * (val >= -tol)).sum(1)
            best = max(best, int(cnt.max()))
            if threshold is not None:
                hit = torch.nonzero(cnt >= threshold).squeeze(1)
                for h in hit.cpu().numpy():
                    jj = int(J[s + h])
                    cands.add((min(i, jj), max(i, jj)))
    return best, cands


def _bound_chunk_target(L, device, free_bytes=None):
    """Chunk size (pairs/triples per batch) for the paranoid bound passes.

    Peak VRAM is ~20 bytes per (chunk x L) element (fp64 T + fp64 E + fp32
    mask), so cap the chunk both by PAR_BUDGET and by half of the
    actually-free VRAM — the pass must not OOM when another process (or a
    second paranoid run) is sharing the GPU."""
    budget = PAR_BUDGET
    if free_bytes is None and device is not None \
            and getattr(device, "type", None) == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes is not None:
        budget = min(budget, max(1 << 20, int(free_bytes * 0.5) // 20))
    return max(1, budget // max(L, 1))


def _pair_chunks(lines, target):
    """Yield (ii, jj) int64 index arrays covering ALL unordered pairs of
    `lines`, in flat chunks of AT MOST `target` pairs.  Rows of the triangle
    are split when a single i contributes more than the remaining budget —
    a chunk larger than `target` is what the VRAM sizing is based on, so
    exceeding it OOMs at large L."""
    Ln = len(lines)
    buf_i, buf_j, acc = [], [], 0
    for a in range(Ln - 1):
        js = lines[a + 1:].astype(np.int64)
        pos = 0
        while pos < len(js):
            take = min(len(js) - pos, target - acc)
            buf_i.append(np.full(take, lines[a], dtype=np.int64))
            buf_j.append(js[pos:pos + take])
            acc += take
            pos += take
            if acc >= target:
                yield np.concatenate(buf_i), np.concatenate(buf_j)
                buf_i, buf_j, acc = [], [], 0
    if acc:
        yield np.concatenate(buf_i), np.concatenate(buf_j)


def _paranoid_bound_pass(o, n, w, is_line, incumbent, device):
    """Rigorous fp64 upper bound on the exact score of EVERY arrangement
    vertex; no floating-point assumption survives this pass.

    Division-free sign test.  The vertex of lines i, j is v = (Nx/D, Ny/D)
    with (Cramer):
        D  = nx_i*ny_j - ny_i*nx_j
        Nx = -o_i*ny_j + o_j*ny_i
        Ny = -nx_i*o_j + nx_j*o_i
    Row c is satisfied at v  <=>  T_c * sign(D) >= 0, where
        T_c = o_c*D + nx_c*Nx + ny_c*Ny
    is a sum of 6 monomials, each a product of 3 input doubles.

    Error bound (Higham, Accuracy and Stability, gamma_k = k*u/(1-k*u),
    u = 2^-53, valid for any accumulation order, FMA only tightens it):
      * D-hat, Nx-hat, Ny-hat each carry error <= gamma_2 * (their abs-sum);
      * the 3-term dot product adds gamma_3 * (abs-sum of its terms);
      * total: |T_hat - T| <= (gamma_3*(1+gamma_2) + gamma_2) * S  ~ 5.1u * S,
        where S = |o_c|*S_D + |nx_c|*S_Nx + |ny_c|*S_Ny is the true abs
        monomial sum; the computed S-hat >= S*(1 - 5.1u).
      PAR_EPS = 64u therefore over-covers the bound (and the rounding of
      S-hat and of the product S-hat*PAR_EPS) by >10x; PAR_ABS covers
      subnormal monomials.  No overflow: entries are asserted < 1e8, so
      monomials < 1e24 << DBL_MAX.

    Every pair therefore lands in exactly one bucket:
      * definite sign(D) and U <= incumbent: PROVABLY not better;
      * definite sign(D) and U >  incumbent: survivor -> exact verification;
      * |D-hat| <= E_D: sign of D not provable in fp64 -> exact handling
        (rationally: D == 0 means parallel/no vertex, else exact score).
    """
    lines = np.flatnonzero(is_line)
    o_t = torch.as_tensor(o, dtype=torch.float64, device=device)
    n_t = torch.as_tensor(n, dtype=torch.float64, device=device)
    w_f = torch.as_tensor(w, dtype=torch.float32, device=device)
    max_entry = max(float(np.abs(o).max()), float(np.abs(n).max()))
    if max_entry >= 1e8:
        raise ValueError("paranoid bound pass assumes |entries| < 1e8 "
                         f"(got {max_entry:g}); rescale the data")
    V = torch.stack([o_t, n_t[:, 0], n_t[:, 1]])       # (3, L)
    Va = V.abs()
    L = len(o)
    target = _bound_chunk_target(L, device)
    survivors, uncertain = set(), set()
    n_pairs = n_definite = 0
    for ii_np, jj_np in _pair_chunks(lines, target):
        ii = torch.as_tensor(ii_np, device=device)
        jj = torch.as_tensor(jj_np, device=device)
        oi, oj = o_t[ii], o_t[jj]
        ni, nj = n_t[ii], n_t[jj]
        p, q = ni[:, 0] * nj[:, 1], ni[:, 1] * nj[:, 0]
        D, SD = p - q, p.abs() + q.abs()
        p, q = oi * nj[:, 1], oj * ni[:, 1]
        Nx, SNx = q - p, p.abs() + q.abs()
        p, q = ni[:, 0] * oj, nj[:, 0] * oi
        Ny, SNy = q - p, p.abs() + q.abs()
        definite = D.abs() > SD * PAR_EPS + PAR_ABS
        T = torch.stack([D, Nx, Ny], 1) @ V            # (P, L)
        E = torch.stack([SD, SNx, SNy], 1) @ Va
        E.mul_(PAR_EPS).add_(PAR_ABS)
        T.mul_(torch.sign(D)[:, None])
        U = ((T >= -E).to(torch.float32) @ w_f)        # exact: integer < 2^24
        surv = definite & (U > float(incumbent))
        n_pairs += len(ii_np)
        n_definite += int(definite.sum())
        for a, b in zip(ii[surv].cpu().numpy(), jj[surv].cpu().numpy()):
            survivors.add((int(a), int(b)))
        nd = ~definite
        for a, b in zip(ii[nd].cpu().numpy(), jj[nd].cpu().numpy()):
            uncertain.add((int(a), int(b)))
    return survivors, uncertain, {"n_pairs": n_pairs,
                                  "n_definite": n_definite}


def _rational_best(uniq, o, n, w, pairs, coefficient1):
    """Exact-rational scores at candidate vertices; returns the certified max."""
    c1 = Fraction(float(coefficient1))
    of = [c1 * Fraction(float(uniq[j, 0])) for j in range(len(uniq))]
    nf = [(Fraction(float(n[j, 0])), Fraction(float(n[j, 1])))
          for j in range(len(uniq))]
    results = []
    for (i, j) in sorted(pairs):
        D = nf[i][0] * nf[j][1] - nf[i][1] * nf[j][0]
        if D == 0:
            continue
        vx = (-of[i] * nf[j][1] + of[j] * nf[i][1]) / D
        vy = (-nf[i][0] * of[j] + nf[j][0] * of[i]) / D
        cnt = 0
        for r in range(len(uniq)):
            if of[r] + nf[r][0] * vx + nf[r][1] * vy >= 0:
                cnt += int(w[r])
        results.append((cnt, (i, j), (vx, vy)))
    results.sort(key=lambda x: -x[0])
    return results


def _interior_point(A, best_count, pair_vertex, n, coefficient1, device):
    """Try to move off the vertex into the adjacent (+,+) cell so that the
    returned float beta reproduces the certified count under plain fp64
    scoring (the vertex itself has two exactly-tied rows whose fp64 sign is
    rounding noise)."""
    (i, j), (vx, vy) = pair_vertex
    v = np.array([float(vx), float(vy)])
    M = np.array([[n[i, 0], n[i, 1]], [n[j, 0], n[j, 1]]])
    try:
        u = np.linalg.solve(M, np.ones(2))
    except np.linalg.LinAlgError:
        u = np.zeros(2)
    u_norm = np.linalg.norm(u)
    candidates = [v]
    if u_norm > 0:
        u = u / u_norm
        scale = 1.0 + np.linalg.norm(v)
        candidates = [v + eps * scale * u
                      for eps in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4)] + [v]
    B = np.vstack(candidates)
    c = scores(A, B, coefficient1, torch.float64, device)
    for beta, cnt in zip(B, c):
        if cnt == best_count:
            return beta.tolist(), True
    return v.tolist(), False


def enumerate_exact(A, method="sweep", coefficient1=1.0, margin=5,
                    device=None, verify=True, paranoid=False):
    """Certified global maximum of the score for k == 2 free parameters.

    Piecewise-constant geometry: with ties counted as satisfied the maximum
    is attained at a vertex of the line arrangement, so it suffices to score
    all vertices.  fp64 estimates select every vertex within `margin` of the
    best; those candidates are then re-scored in exact rational arithmetic.

    paranoid=True removes the one remaining numerical assumption (that fp64
    never underestimates a vertex score by more than `margin`): a rigorous
    error-bounded pass proves an upper bound for EVERY vertex, and each pair
    is either provably <= the incumbent or exactly verified.  The resulting
    certificate is mathematically airtight.  Cost: one extra O(L^2 * L)
    GEMM sweep (seconds at L ~ 1e3, tens of minutes at L ~ 3e4).
    """
    A = np.asarray(A, dtype=np.float64)
    if A.shape[1] != 3:
        raise ValueError("enumerate_exact requires noAttr == 3 (k == 2); "
                         f"got noAttr == {A.shape[1]}")
    device = get_device(device)
    uniq, o, n, w, is_line = _dedupe(A, coefficient1)
    if is_line.sum() < 2:
        raise ValueError("fewer than two distinct non-constant rows; "
                         "the arrangement has no vertices")
    passes = {"sweep": _sweep_pass, "vertices": _brute_pass}[method]
    fp64_best, _ = passes(o, n, w, is_line, device)
    _, cands = passes(o, n, w, is_line, device, threshold=fp64_best - margin)
    result = {
        "fp64_best": fp64_best,
        "n_candidates": len(cands),
        "method": method,
    }
    if not verify:
        result.update({"best_count": fp64_best, "best_beta": None,
                       "certified": False, "n_verified": 0})
        return result
    verified = _rational_best(uniq, o, n, w, cands, coefficient1)
    if not verified:
        raise RuntimeError("no verifiable vertex candidates found")
    if paranoid:
        survivors, uncertain, pstats = _paranoid_bound_pass(
            o, n, w, is_line, verified[0][0], device)
        extra = (survivors | uncertain) - cands
        verified += _rational_best(uniq, o, n, w, extra, coefficient1)
        verified.sort(key=lambda x: -x[0])
        result.update({
            "airtight": True,
            "n_paranoid_survivors": len(survivors),
            "n_uncertain_parallel": len(uncertain),
            "n_pairs_bounded": pstats["n_pairs"],
        })
    best_count = verified[0][0]
    ties = [vtx for vtx in verified if vtx[0] == best_count]
    beta, interior_ok = _interior_point(
        A, best_count, (verified[0][1], verified[0][2]), n, coefficient1,
        device)
    result.update({
        "best_count": int(best_count),
        "best_beta": beta,
        "beta_is_interior": interior_ok,
        "best_pair": verified[0][1],
        "n_verified": len(verified),
        "n_optimal_vertices": len(ties),
        "certified": True,
    })
    return result


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------

def per_market_stats(A, group_ids, beta, coefficient1=1.0, device=None):
    """Mathematica objectiveV equivalent: satisfied/total per market."""
    device = get_device(device)
    A_t = torch.as_tensor(np.asarray(A), dtype=torch.float64, device=device)
    ext = _extend(np.asarray(beta, dtype=np.float64), coefficient1,
                  torch.float64, device)
    sat = ((A_t @ ext.T).squeeze(1) >= 0).cpu().numpy()
    gid = np.asarray(group_ids, dtype=np.int64)
    rows = []
    for m in np.unique(gid):
        mask = gid == m
        rows.append((int(m), int(sat[mask].sum()), int(mask.sum())))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataarray", help="dataArray CSV from export_dataArray.wls")
    ap.add_argument("--golden", help="golden CSV with reference counts")
    ap.add_argument("--groupids", help="groupIDs CSV for per-market stats")
    ap.add_argument("--box", nargs=2, type=float, default=(-10.0, 10.0))
    ap.add_argument("--sobol", type=int, default=1 << 17)
    ap.add_argument("--de-pop", type=int, default=128)
    ap.add_argument("--de-gens", type=int, default=300)
    ap.add_argument("--skip-exact", action="store_true")
    ap.add_argument("--paranoid", action="store_true",
                    help="airtight certificate: rigorously bound EVERY "
                         "arrangement vertex, no fp64 margin assumption")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = get_device()
    A = load_dataarray(args.dataarray)
    N, d = A.shape
    print(f"device: {dev} "
          f"({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'})")
    print(f"dataArray: {N} inequalities x {d} attributes (k = {d - 1} free)")
    uniq = np.unique(A, axis=0)
    print(f"unique rows: {len(uniq)}")

    if args.golden:
        g = np.loadtxt(args.golden, delimiter=",")
        B, want = g[:, :-1], g[:, -1].astype(np.int64)
        got = scores(A, B, device=dev)
        ok = np.array_equal(got, want)
        print(f"golden check: {'PASS' if ok else 'FAIL'} "
              f"({(got == want).sum()}/{len(want)} exact)")
        if not ok:
            raise SystemExit("golden check failed - aborting")

    t0 = time.time()
    sob = sobol_scan(A, n=args.sobol, box=tuple(args.box), seed=args.seed,
                     device=dev)
    print(f"sobol  : {sob['best_count']}/{N} at {sob['best_beta']} "
          f"({args.sobol} pts, {time.time() - t0:.2f}s)")

    t0 = time.time()
    de = de_maximize(A, box=tuple(args.box), pop=args.de_pop,
                     gens=args.de_gens, seed=args.seed, device=dev)
    print(f"DE     : {de['best_count']}/{N} at {de['best_beta']} "
          f"({de['n_evaluated']} evals, {time.time() - t0:.2f}s)")

    best_beta = de["best_beta"]
    if not args.skip_exact and d == 3:
        t0 = time.time()
        ex = enumerate_exact(A, device=dev, paranoid=args.paranoid)
        label = "AIRTIGHT" if args.paranoid else "CERTIFIED"
        print(f"exact  : {ex['best_count']}/{N} {label} at {ex['best_beta']} "
              f"({time.time() - t0:.2f}s)")
        print(f"         fp64 sweep estimate {ex['fp64_best']}, "
              f"{ex['n_verified']} candidates rationally verified, "
              f"{ex['n_optimal_vertices']} optimal vertices, "
              f"defining rows {ex['best_pair']}, "
              f"interior beta: {ex['beta_is_interior']}")
        if args.paranoid:
            print(f"         paranoid: {ex['n_pairs_bounded']} vertex pairs "
                  f"rigorously bounded, {ex['n_paranoid_survivors']} "
                  f"survivors, {ex['n_uncertain_parallel']} uncertain-"
                  f"parallel pairs exactly resolved")
        gap_s = ex["best_count"] - sob["best_count"]
        gap_d = ex["best_count"] - de["best_count"]
        print(f"         gap to sobol: {gap_s}, gap to DE: {gap_d}")
        best_beta = ex["best_beta"]

    if args.groupids:
        gid = np.loadtxt(args.groupids, delimiter=",", dtype=np.int64)
        print(f"per-market stats at beta = {best_beta}:")
        for m, s, tot in per_market_stats(A, gid, best_beta, device=dev):
            print(f"  market {m:3d}: {s}/{tot} ({100.0 * s / tot:.2f}%)")


if __name__ == "__main__":
    main()
