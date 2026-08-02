"""Exact GPU maximization of the (unsmoothed) Maximum Score objective, k = 3.

Extends gpu_maxscore.py to noAttr == 4 (three free parameters) by recursion
on dimension: the score is piecewise constant on the arrangement of the L
constraint planes {a0 + a1 b1 + a2 b2 + a3 b3 = 0}; with ties counted as
satisfied the maximum is attained at a VERTEX (intersection of 3 planes with
independent normals).  Every vertex lies on some plane, and within plane i
the other planes induce a 2D line arrangement — so running the existing k=2
sweep (`gpu_maxscore._sweep_pass`) on each plane's restricted problem visits
every 3D vertex.  O(L^3 log L) total instead of the brute O(L^4).

Certification mirrors k=2:
  * top candidates re-scored exactly (3x3 Cramer in rational arithmetic);
  * --paranoid: a rigorous error-bounded pass upper-bounds EVERY C(L,3)
    vertex (division-free degree-4 sign predicate, cushion 2^-46 = 128u
    against a proved ~11u requirement), leaving nothing to fp64 trust.

usage:
  python gpu_maxscore_k3.py m1s4.dataArray.csv [--groupids m1s4.groupIDs.csv]
         [--paranoid] [--margin 5] [--skip-search] [--progress]
"""

from __future__ import annotations

import argparse
import time
from fractions import Fraction

import numpy as np
import torch

from msegpu.gpu_maxscore import (PAR_ABS, get_device, load_dataarray,
                          scores, sobol_scan, de_maximize, per_market_stats,
                          _sweep_pass, _pair_chunks, _bound_chunk_target)

PAR_EPS_K3 = 2.0 ** -46  # 128u cushion; the degree-4 predicate needs ~11u


def _dedupe_k3(A, coefficient1):
    uniq, w = np.unique(np.asarray(A, dtype=np.float64), axis=0,
                        return_counts=True)
    o = float(coefficient1) * uniq[:, 0]
    n = uniq[:, 1:4]
    is_plane = np.any(n != 0.0, axis=1)
    return uniq, o, n, w.astype(np.int64), is_plane


def _plane_basis(ni):
    """Orthonormal basis (u, v) of the plane with normal ni."""
    a = np.zeros(3)
    a[int(np.argmin(np.abs(ni)))] = 1.0
    u = np.cross(ni, a)
    u /= np.linalg.norm(u)
    v = np.cross(ni, u)
    v /= np.linalg.norm(v)
    return u, v


def _restrict_to_plane(o, n, i):
    """Induced 2D problem on plane i: offsets o2 and 2D normals n2 such that
    row j restricted to plane i reads  o2[j] + n2[j] . (s, t) >= 0  in the
    plane's (u, v) coordinates anchored at its closest-to-origin point."""
    ni = n[i]
    p0 = -o[i] * ni / (ni @ ni)
    u, v = _plane_basis(ni)
    o2 = o + n @ p0
    n2 = np.stack([n @ u, n @ v], axis=1)
    o2[i] = 0.0
    n2[i] = 0.0  # row i holds with equality everywhere on its own plane
    return o2, n2


# --------------------------------------------------------------------------
# exact rational certification (3x3 Cramer in Fractions)
# --------------------------------------------------------------------------

def _det3f(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


def _rational_best_k3(uniq, o, n, w, triples, coefficient1):
    """Exact-rational scores at candidate 3-plane vertices."""
    c1 = Fraction(float(coefficient1))
    L = len(uniq)
    of = [c1 * Fraction(float(uniq[r, 0])) for r in range(L)]
    nf = [tuple(Fraction(float(x)) for x in n[r]) for r in range(L)]
    out = []
    for (i, j, k) in sorted(triples):
        a, b, c = nf[i], nf[j], nf[k]
        D = _det3f(a, b, c)
        if D == 0:
            continue
        r = (-of[i], -of[j], -of[k])
        vx = _det3f((r[0], a[1], a[2]), (r[1], b[1], b[2]),
                    (r[2], c[1], c[2])) / D
        vy = _det3f((a[0], r[0], a[2]), (b[0], r[1], b[2]),
                    (c[0], r[2], c[2])) / D
        vz = _det3f((a[0], a[1], r[0]), (b[0], b[1], r[1]),
                    (c[0], c[1], r[2])) / D
        cnt = 0
        for t in range(L):
            if of[t] + nf[t][0] * vx + nf[t][1] * vy + nf[t][2] * vz >= 0:
                cnt += int(w[t])
        out.append((cnt, (i, j, k), (vx, vy, vz)))
    out.sort(key=lambda x: -x[0])
    return out


def _interior_point_k3(A, best_count, triple, vertex, n, coefficient1,
                       device):
    """Nudge off the vertex into the adjacent (+,+,+) cell so the returned
    float beta reproduces the certified count under plain fp64 scoring."""
    i, j, k = triple
    v = np.array([float(x) for x in vertex])
    try:
        u = np.linalg.solve(n[[i, j, k]], np.ones(3))
    except np.linalg.LinAlgError:
        u = np.zeros(3)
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


# --------------------------------------------------------------------------
# --paranoid: rigorous fp64 upper bound for EVERY C(L,3) vertex
# --------------------------------------------------------------------------

def _triple_chunks(planes, target):
    """Yield (ii, jj, kk) covering all i<j<k triples of `planes` in flat
    chunks of at most `target` triples."""
    for a in range(len(planes) - 2):
        rest = planes[a + 1:]
        for jj, kk in _pair_chunks(rest, target):
            yield (np.full(len(jj), planes[a], dtype=np.int64), jj, kk)


def _cramer3(o_t, n_t, ii, jj, kk):
    """Vectorized 3x3 Cramer determinants D, N1, N2, N3 for the vertex of
    planes (ii, jj, kk), plus their abs-monomial sums (for error bounds).

    Solves  [n_i; n_j; n_k] v = -(o_i, o_j, o_k);  v = (N1, N2, N3) / D.
    Each determinant is 6 monomials of degree 3 in the input doubles.
    """
    oi, oj, ok = o_t[ii], o_t[jj], o_t[kk]
    a, b, c = n_t[ii], n_t[jj], n_t[kk]

    def det(x0, x1, x2, y0, y1, y2, z0, z1, z2):
        m1, m2 = x0 * (y1 * z2), x0 * (y2 * z1)
        m3, m4 = x1 * (y0 * z2), x1 * (y2 * z0)
        m5, m6 = x2 * (y0 * z1), x2 * (y1 * z0)
        val = m1 - m2 - m3 + m4 + m5 - m6
        s = (m1.abs() + m2.abs() + m3.abs() + m4.abs()
             + m5.abs() + m6.abs())
        return val, s

    D, SD = det(a[:, 0], a[:, 1], a[:, 2], b[:, 0], b[:, 1], b[:, 2],
                c[:, 0], c[:, 1], c[:, 2])
    N1, S1 = det(-oi, a[:, 1], a[:, 2], -oj, b[:, 1], b[:, 2],
                 -ok, c[:, 1], c[:, 2])
    N2, S2 = det(a[:, 0], -oi, a[:, 2], b[:, 0], -oj, b[:, 2],
                 c[:, 0], -ok, c[:, 2])
    N3, S3 = det(a[:, 0], a[:, 1], -oi, b[:, 0], b[:, 1], -oj,
                 c[:, 0], c[:, 1], -ok)
    return D, N1, N2, N3, SD, S1, S2, S3


def _paranoid_bound_pass_k3(o, n, w, is_plane, incumbent, device,
                            progress=False):
    """Rigorous upper bound on the exact score of EVERY 3-plane vertex.

    Division-free sign test: row r is satisfied at the vertex of planes
    (i, j, k) iff  T_r * sign(D) >= 0  with
        T_r = o_r*D + n_r1*N1 + n_r2*N2 + n_r3*N3,
    a sum of 24 degree-4 monomials in input doubles.

    Error bound (gamma_k = k*u/(1-k*u), u = 2^-53, any accumulation order,
    FMA only tightens):  each determinant carries error <= gamma_7 * its
    abs-monomial sum (6 products with 2 rounded multiplications each,
    5 additions); the 4-term dot adds gamma_4; total
        |T_hat - T| <= (gamma_4*(1+gamma_7) + gamma_7) * S  ~ 11u * S,
    with S the true abs monomial sum and the computed S_hat >= S*(1-11u).
    PAR_EPS_K3 = 2^-46 = 128u over-covers everything (incl. the rounding of
    S_hat*PAR_EPS_K3) by >10x; PAR_ABS covers subnormal monomials; entries
    are asserted < 1e7 so degree-4 monomials cannot overflow.

    Buckets per triple: provably <= incumbent / survivor -> exact rational /
    |D_hat| <= E_D (sign of D unprovable) -> exact rational resolution.
    """
    planes = np.flatnonzero(is_plane)
    o_t = torch.as_tensor(o, dtype=torch.float64, device=device)
    n_t = torch.as_tensor(n, dtype=torch.float64, device=device)
    w_f = torch.as_tensor(w, dtype=torch.float32, device=device)
    max_entry = max(float(np.abs(o).max()), float(np.abs(n).max()))
    if max_entry >= 1e7:
        raise ValueError("paranoid k3 bound pass assumes |entries| < 1e7 "
                         f"(got {max_entry:g}); rescale the data")
    V = torch.stack([o_t, n_t[:, 0], n_t[:, 1], n_t[:, 2]])   # (4, L)
    Va = V.abs()
    L = len(o)
    target = _bound_chunk_target(L, device)
    survivors, uncertain = set(), set()
    n_triples = 0
    total = len(planes) * (len(planes) - 1) * (len(planes) - 2) // 6
    t0 = time.time()
    for ii_np, jj_np, kk_np in _triple_chunks(planes, target):
        ii = torch.as_tensor(ii_np, device=device)
        jj = torch.as_tensor(jj_np, device=device)
        kk = torch.as_tensor(kk_np, device=device)
        D, N1, N2, N3, SD, S1, S2, S3 = _cramer3(o_t, n_t, ii, jj, kk)
        definite = D.abs() > SD * PAR_EPS_K3 + PAR_ABS
        T = torch.stack([D, N1, N2, N3], 1) @ V                # (P, L)
        E = torch.stack([SD, S1, S2, S3], 1) @ Va
        E.mul_(PAR_EPS_K3).add_(PAR_ABS)
        T.mul_(torch.sign(D)[:, None])
        U = (T >= -E).to(torch.float32) @ w_f                  # exact ints
        surv = definite & (U > float(incumbent))
        for x, y, z in zip(ii[surv].cpu().numpy(), jj[surv].cpu().numpy(),
                           kk[surv].cpu().numpy()):
            survivors.add(tuple(sorted((int(x), int(y), int(z)))))
        nd = ~definite
        for x, y, z in zip(ii[nd].cpu().numpy(), jj[nd].cpu().numpy(),
                           kk[nd].cpu().numpy()):
            uncertain.add(tuple(sorted((int(x), int(y), int(z)))))
        n_triples += len(ii_np)
        if progress and n_triples % (50 * target) < len(ii_np):
            print(f"  paranoid {n_triples}/{total} triples, "
                  f"{len(survivors)} survivors, {time.time() - t0:.0f}s",
                  flush=True)
    return survivors, uncertain, {"n_triples": n_triples}


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------

def enumerate_exact_k3(A, coefficient1=1.0, margin=5, device=None,
                       paranoid=False, progress=False):
    """Certified global maximum of the score for k == 3 free parameters.

    Plane-restriction recursion: sweep the induced 2D arrangement on every
    plane with the k=2 machinery; rationally certify the top candidates.
    paranoid=True additionally proves an upper bound for every C(L,3)
    vertex, making the certificate airtight (see gpu_maxscore_k3
    docstring and gpu_maxscore_certification.md).
    """
    A = np.asarray(A, dtype=np.float64)
    if A.shape[1] != 4:
        raise ValueError("enumerate_exact_k3 requires noAttr == 4 (k == 3); "
                         f"got noAttr == {A.shape[1]}")
    device = get_device(device)
    uniq, o, n, w, is_plane = _dedupe_k3(A, coefficient1)
    planes = np.flatnonzero(is_plane)
    if len(planes) < 3:
        raise ValueError("fewer than three distinct non-constant rows; "
                         "the arrangement has no 3-plane vertices")

    # pass 1: fp64 best vertex estimate per plane
    t0 = time.time()
    plane_best = {}
    for cnt, i in enumerate(planes):
        o2, n2 = _restrict_to_plane(o, n, i)
        is_line2 = (n2[:, 0] != 0.0) | (n2[:, 1] != 0.0)
        if is_line2.sum() < 2:
            plane_best[int(i)] = -1
            continue
        b, _ = _sweep_pass(o2, n2, w, is_line2, device)
        plane_best[int(i)] = b
        if progress and (cnt + 1) % 100 == 0:
            print(f"  sweep {cnt + 1}/{len(planes)} planes, "
                  f"fp64 best {max(plane_best.values())}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    fp64_best = max(plane_best.values())

    # pass 2: candidate triples from planes able to reach fp64_best - margin
    thr = fp64_best - margin
    triples = set()
    for i in planes:
        if plane_best[int(i)] < thr:
            continue
        o2, n2 = _restrict_to_plane(o, n, i)
        is_line2 = (n2[:, 0] != 0.0) | (n2[:, 1] != 0.0)
        _, cands = _sweep_pass(o2, n2, w, is_line2, device, threshold=thr)
        for (a, b) in cands:
            triples.add(tuple(sorted((int(i), a, b))))

    result = {"fp64_best": int(fp64_best), "n_candidates": len(triples),
              "method": "plane-sweep"}
    verified = _rational_best_k3(uniq, o, n, w, triples, coefficient1)
    if not verified:
        raise RuntimeError("no verifiable vertex candidates found")

    if paranoid:
        survivors, uncertain, pstats = _paranoid_bound_pass_k3(
            o, n, w, is_plane, verified[0][0], device, progress=progress)
        extra = (survivors | uncertain) - triples
        verified += _rational_best_k3(uniq, o, n, w, extra, coefficient1)
        verified.sort(key=lambda x: -x[0])
        result.update({
            "airtight": True,
            "n_paranoid_survivors": len(survivors),
            "n_uncertain_singular": len(uncertain),
            "n_triples_bounded": pstats["n_triples"],
        })

    best_count = verified[0][0]
    ties = [v for v in verified if v[0] == best_count]
    beta, interior_ok = _interior_point_k3(
        A, best_count, verified[0][1], verified[0][2], n, coefficient1,
        device)
    result.update({
        "best_count": int(best_count),
        "best_beta": beta,
        "beta_is_interior": interior_ok,
        "best_triple": verified[0][1],
        "n_verified": len(verified),
        "n_optimal_vertices": len(ties),
        "certified": True,
    })
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataarray", help="dataArray CSV (numIneqs x 4)")
    ap.add_argument("--golden", help="golden CSV with reference counts")
    ap.add_argument("--groupids", help="groupIDs CSV for per-market stats")
    ap.add_argument("--box", nargs=2, type=float, default=(-10.0, 10.0))
    ap.add_argument("--margin", type=int, default=5)
    ap.add_argument("--paranoid", action="store_true")
    ap.add_argument("--skip-search", action="store_true")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = get_device()
    A = load_dataarray(args.dataarray)
    N, d = A.shape
    print(f"device: {dev} "
          f"({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'})")
    print(f"dataArray: {N} inequalities x {d} attributes (k = {d - 1} free)")
    print(f"unique rows: {len(np.unique(A, axis=0))}")

    if args.golden:
        g = np.loadtxt(args.golden, delimiter=",")
        B, want = g[:, :-1], g[:, -1].astype(np.int64)
        got = scores(A, B, device=dev)
        ok = np.array_equal(got, want)
        print(f"golden check: {'PASS' if ok else 'FAIL'} "
              f"({(got == want).sum()}/{len(want)} exact)")
        if not ok:
            raise SystemExit("golden check failed - aborting")

    best_beta = None
    if not args.skip_search:
        t0 = time.time()
        sob = sobol_scan(A, n=1 << 17, box=tuple(args.box), seed=args.seed,
                         device=dev)
        print(f"sobol  : {sob['best_count']}/{N} at {sob['best_beta']} "
              f"({time.time() - t0:.2f}s)")
        t0 = time.time()
        de = de_maximize(A, box=tuple(args.box), seed=args.seed, device=dev)
        print(f"DE     : {de['best_count']}/{N} at {de['best_beta']} "
              f"({time.time() - t0:.2f}s)")
        best_beta = de["best_beta"]

    if d == 4:
        t0 = time.time()
        ex = enumerate_exact_k3(A, margin=args.margin, device=dev,
                                paranoid=args.paranoid,
                                progress=args.progress)
        label = "AIRTIGHT" if args.paranoid else "CERTIFIED"
        print(f"exact  : {ex['best_count']}/{N} {label} at {ex['best_beta']} "
              f"({time.time() - t0:.2f}s)")
        print(f"         fp64 sweep estimate {ex['fp64_best']}, "
              f"{ex['n_verified']} triples rationally verified, "
              f"{ex['n_optimal_vertices']} optimal vertices, "
              f"defining rows {ex['best_triple']}, "
              f"interior beta: {ex['beta_is_interior']}")
        if args.paranoid:
            print(f"         paranoid: {ex['n_triples_bounded']} vertex "
                  f"triples rigorously bounded, "
                  f"{ex['n_paranoid_survivors']} survivors, "
                  f"{ex['n_uncertain_singular']} uncertain-singular "
                  f"exactly resolved")
        best_beta = ex["best_beta"]

    if args.groupids and best_beta is not None:
        gid = np.loadtxt(args.groupids, delimiter=",", dtype=np.int64)
        print(f"per-market stats at beta = {best_beta}:")
        for m, s, tot in per_market_stats(A, gid, best_beta, device=dev):
            print(f"  market {m:3d}: {s}/{tot} ({100.0 * s / tot:.2f}%)")


if __name__ == "__main__":
    main()
