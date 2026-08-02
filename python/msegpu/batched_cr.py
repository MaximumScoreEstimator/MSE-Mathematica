"""GPU-batched confidence regions for the Maximum Score Estimator.

All B replications are maximized SIMULTANEOUSLY on the GPU: one GEMM scores
every candidate of every replication against the full dataArray, a segment
GEMM collapses rows to per-market counts, and each replication's objective
is a market-weight dot product — no per-replication evaluation loop.

Three methods, mirroring the existing implementations:

  subsampling_cr           confidence.m pointIdentifiedCR
      B subsets of ssSize markets WITHOUT replacement; re-maximize the plain
      score per subsample; normalize b^(1/3) (nests) or b^(1/2) (coalitions);
      symmetric + asymmetric marginal intervals from type-1 quantiles.
      Optional per-replication EXACT spot-checks (k <= 3 certified sweeps).

  smoothed_subsampling_cr  smoothed.m smoothedSubsamplingCR
      Same subsampling, but each replication maximizes the Horowitz-smoothed
      objective at a single per-subsample bandwidth h_m = sigma_m * m^(-1/5)
      (batched Adam), with sqrt(m h_m) / sqrt(n h_n) normalization.

  cjn_bootstrap_cr         MSE-R cubeRootBootstrapCR (Cattaneo-Jansson-
      Nagasawa 2020): M markets WITH replacement; per replication maximize
      c * S_sample(beta) - S_full(beta) - (1/2)(beta-bhat)' H (beta-bhat)
      with scores normalized to [0,1]; H by plug-in kernel or numerical
      derivative; CR from type-1 quantiles of the centered estimates.

Quantiles use type 1 (inverted CDF) everywhere — the default of both
Mathematica's Quantile and the R implementation (type=1).

usage:
  python batched_cr.py full25.dataArray.csv full25.groupIDs.csv \
      --method all --ss-size 12 --B 200 --level 0.95 --out full25cr
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from msegpu import gpu_maxscore as gm

CHUNK_ELEMS = 48 << 20  # budget for (N x candidate-chunk) intermediates


# --------------------------------------------------------------------------
# small shared pieces
# --------------------------------------------------------------------------

def quantile1(x, q):
    """Type-1 (inverted CDF) quantile — Mathematica's and R type=1 default."""
    return float(np.quantile(np.asarray(x, dtype=np.float64), q,
                             method="inverted_cdf"))


def market_structure(gids):
    """-> (inv, M, rows_per_market): inv maps each row to 0..M-1."""
    uniq, inv = np.unique(np.asarray(gids, dtype=np.int64),
                          return_inverse=True)
    M = len(uniq)
    rows = np.bincount(inv, minlength=M)
    return inv, M, rows


def draw_subsamples(gids, ss_size, B, seed):
    """B market subsets WITHOUT replacement -> 0/1 weights (B, M)."""
    _, M, _ = market_structure(gids)
    if ss_size >= M:
        raise ValueError(f"ss_size={ss_size} must be < number of markets {M}")
    rng = np.random.default_rng(seed)
    W = np.zeros((B, M), dtype=np.float32)
    for b in range(B):
        W[b, rng.choice(M, size=ss_size, replace=False)] = 1.0
    return W, np.full(B, ss_size, dtype=np.int64)


def draw_bootstrap(gids, B, seed):
    """B draws of M markets WITH replacement -> multiplicity weights (B, M)."""
    _, M, _ = market_structure(gids)
    rng = np.random.default_rng(seed)
    W = np.zeros((B, M), dtype=np.float32)
    for b in range(B):
        W[b] = np.bincount(rng.choice(M, size=M, replace=True), minlength=M)
    return W


def default_smooth_bandwidth(A):
    """Mirror smoothed.m defaultSmoothBandwidth: sigma * n^(-1/5), sigma the
    sample SD of all non-first attribute columns (1.0 if degenerate)."""
    A = np.asarray(A, dtype=np.float64)
    sigma = float(np.std(A[:, 1:], ddof=1))
    if not np.isfinite(sigma) or sigma == 0.0:
        sigma = 1.0
    return sigma * len(A) ** (-0.2)


def _point_estimate(A, box, seed, device):
    """Certified when k <= 3, best-heuristic otherwise."""
    k = A.shape[1] - 1
    if k == 2:
        return gm.enumerate_exact(A, device=device)["best_beta"]
    if k == 3:
        from msegpu import gpu_maxscore_k3 as g3
        return g3.enumerate_exact_k3(A, device=device)["best_beta"]
    return gm.de_maximize(A, box=box, seed=seed, device=device)["best_beta"]


# --------------------------------------------------------------------------
# batched engines
# --------------------------------------------------------------------------

def _fitness_counts(A_t, G_t, W_t, ext, pop, want_full=False):
    """Weighted per-replication counts for a flat candidate batch.

    ext: (R*pop, d).  Returns (wcount (R*pop,), fullcount or None)."""
    N = A_t.shape[0]
    total = ext.shape[0]
    cc = max(1, CHUNK_ELEMS // max(N, 1))
    wcount = torch.empty(total, dtype=torch.float32, device=A_t.device)
    fullcount = torch.empty_like(wcount) if want_full else None
    for c0 in range(0, total, cc):
        c1 = min(total, c0 + cc)
        sat = (A_t @ ext[c0:c1].T >= 0).to(torch.float32)   # (N, cc)
        per = G_t @ sat                                     # (M, cc)
        reps = torch.arange(c0, c1, device=A_t.device) // pop
        wcount[c0:c1] = (W_t[reps] * per.T).sum(1)
        if want_full:
            fullcount[c0:c1] = per.sum(0)
    return wcount, fullcount


def _batched_de(A, G, W, box=(-10.0, 10.0), pop=64, gens=250, F=0.8,
                crossover=0.9, seed=0, device=None, mode="count",
                H=None, beta_hat=None, c_over_n=None):
    """DE for all R replications at once.

    mode="count": fitness_r = W_r-weighted score count (subsampling).
    mode="cjn":   fitness_r = (c_r/n_r) * wcount - fullcount/N
                              - 0.5 (x-bhat)' H (x-bhat).
    Returns (best_beta (R,k) float64, best_fit (R,) float64)."""
    device = gm.get_device(device)
    A_t = torch.as_tensor(np.asarray(A), dtype=torch.float32, device=device)
    G_t = torch.as_tensor(G, dtype=torch.float32, device=device)
    W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
    N, d = A_t.shape
    k = d - 1
    R = W_t.shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    lo, hi = float(box[0]), float(box[1])
    if mode == "cjn":
        H_t = torch.as_tensor(H, dtype=torch.float32, device=device)
        b0 = torch.as_tensor(beta_hat, dtype=torch.float32, device=device)
        cn = torch.as_tensor(c_over_n, dtype=torch.float32, device=device)

    def fitness(X):                                        # X: (R, pop, k)
        flat = X.reshape(-1, k)
        ext = torch.cat([torch.ones(flat.shape[0], 1, device=device), flat],
                        dim=1)
        wc, fc = _fitness_counts(A_t, G_t, W_t, ext, pop,
                                 want_full=(mode == "cjn"))
        if mode == "count":
            return wc.reshape(R, pop)
        dx = flat - b0
        q = 0.5 * ((dx @ H_t) * dx).sum(1)
        reps = torch.arange(flat.shape[0], device=device) // pop
        fit = cn[reps] * wc - fc / float(N) - q
        return fit.reshape(R, pop)

    X = torch.rand(R, pop, k, generator=g, device=device) * (hi - lo) + lo
    if mode == "cjn":                    # seed one member at the point estimate
        X[:, 0, :] = b0
    fit = fitness(X)
    rep_idx = torch.arange(R, device=device)[:, None].expand(R, pop)
    for _ in range(gens):
        r = torch.randint(0, pop, (3, R, pop), generator=g, device=device)
        mut = (X[rep_idx, r[0]]
               + F * (X[rep_idx, r[1]] - X[rep_idx, r[2]])).clamp_(lo, hi)
        cross = torch.rand(R, pop, k, generator=g, device=device) < crossover
        jrand = torch.randint(0, k, (R, pop), generator=g, device=device)
        cross[rep_idx, torch.arange(pop, device=device)[None, :]
              .expand(R, pop), jrand] = True
        trial = torch.where(cross, mut, X)
        tfit = fitness(trial)
        adv = tfit >= fit
        X[adv] = trial[adv]
        fit[adv] = tfit[adv]
    best = torch.argmax(fit, dim=1)
    beta = X[torch.arange(R, device=device), best].double().cpu().numpy()
    return beta, fit[torch.arange(R, device=device), best] \
        .double().cpu().numpy()


def _weighted_counts_fp64(A, G, W, betas, device=None):
    """Exact fp64 weighted subsample counts of one beta per replication."""
    device = gm.get_device(device)
    A_t = torch.as_tensor(np.asarray(A), dtype=torch.float64, device=device)
    G_t = torch.as_tensor(G, dtype=torch.float64, device=device)
    W_t = torch.as_tensor(W, dtype=torch.float64, device=device)
    B_t = torch.as_tensor(np.asarray(betas), dtype=torch.float64,
                          device=device)
    ext = torch.cat([torch.ones(B_t.shape[0], 1, dtype=torch.float64,
                                device=device), B_t], dim=1)
    sat = (A_t @ ext.T >= 0).to(torch.float64)             # (N, R)
    per = G_t @ sat                                        # (M, R)
    return (W_t * per.T).sum(1).cpu().numpy().astype(np.int64)


def _batched_smoothed(A, roww, h_r, box=(-10.0, 10.0), starts=16, steps=300,
                      lr=0.2, seed=0, device=None, init=None, ladder=(1.0,),
                      rep_block=None):
    """Maximize the Horowitz-smoothed objective for R replications at once.

    roww: (R, N) row weights; h_r: (R,) bandwidths (rescaled by the ladder
    multipliers stage by stage, warm-started).  Returns (beta (R,k),
    smoothed objective value (R,)).

    Replications are processed in blocks of `rep_block` (default: sized from
    actually-free VRAM — the autograd graph holds ~8 fp32 copies of the
    (S x N) values per replication, which OOMs at B=200 on a shared 6 GB
    card).  Per-replication gradients are separable and all starts are drawn
    up front, so blocked and unblocked runs produce identical results."""
    device = gm.get_device(device)
    A_t = torch.as_tensor(np.asarray(A), dtype=torch.float32, device=device)
    N, d = A_t.shape
    k = d - 1
    R = roww.shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    lo, hi = float(box[0]), float(box[1])
    X0 = torch.rand(R, starts, k, generator=g, device=device) * (hi - lo) + lo
    if init is not None:
        b0 = torch.as_tensor(init, dtype=torch.float32, device=device)
        X0[:, 0, :] = b0
        X0[:, 1:starts // 2, :] = b0 + 0.5 * torch.randn(
            R, max(starts // 2 - 1, 0), k, generator=g, device=device)
    if rep_block is None:
        rep_block = R
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            per_rep = starts * N * 4 * 8
            rep_block = max(1, min(R, int(free * 0.35 // max(per_rep, 1))))
    betas = np.empty((R, k))
    objs = np.empty(R)
    for r0 in range(0, R, rep_block):
        r1 = min(R, r0 + rep_block)
        Rb = r1 - r0
        Wr = torch.as_tensor(roww[r0:r1], dtype=torch.float32, device=device)
        h_t = torch.as_tensor(np.asarray(h_r)[r0:r1], dtype=torch.float32,
                              device=device)
        X = X0[r0:r1].clone().requires_grad_(True)
        opt = torch.optim.Adam([X], lr=lr)

        def smoothed_obj(Xv, mult):                        # -> (Rb, starts)
            flat = Xv.reshape(-1, k)
            ext = torch.cat([torch.ones(flat.shape[0], 1, device=device),
                             flat], dim=1)
            vals = (ext @ A_t.T).reshape(Rb, -1, N)        # (Rb, S, N)
            z = vals / (h_t[:, None, None] * mult)
            return (Wr[:, None, :] * torch.special.ndtr(z)).sum(2)

        for mult in ladder:
            for _ in range(steps):
                opt.zero_grad()
                loss = -smoothed_obj(X, mult).sum()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    X.clamp_(lo, hi)
        with torch.no_grad():
            obj = smoothed_obj(X, ladder[-1])
            best = torch.argmax(obj, dim=1)
            idx = torch.arange(Rb, device=device)
            betas[r0:r1] = X[idx, best].double().cpu().numpy()
            objs[r0:r1] = obj[idx, best].double().cpu().numpy()
        del X, opt, Wr, h_t
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return betas, objs


# --------------------------------------------------------------------------
# method 1: subsampling CR (pointIdentifiedCR mirror)
# --------------------------------------------------------------------------

def subsampling_cr(A, gids, ss_size=12, B=200, level=0.95,
                   asymptotics="nests", point_beta=None, box=(-10.0, 10.0),
                   pop=64, gens=250, spot_checks=10, seed=0, device=None,
                   out_prefix=None):
    A = np.asarray(A, dtype=np.float64)
    device = gm.get_device(device)
    inv, M, rows = market_structure(gids)
    k = A.shape[1] - 1
    G = np.zeros((M, len(A)), dtype=np.float32)
    G[inv, np.arange(len(A))] = 1.0
    if point_beta is None:
        point_beta = _point_estimate(A, box, seed, device)
    point_beta = np.asarray(point_beta, dtype=np.float64)

    W, _ = draw_subsamples(gids, ss_size, B, seed)
    betas, _ = _batched_de(A, G, W, box=box, pop=pop, gens=gens,
                           seed=seed + 1, device=device, mode="count")
    counts = _weighted_counts_fp64(A, G, W, betas, device=device)

    # exact spot-checks: certified subsample optima vs the batched DE result
    spot_ok = spot_total = 0
    if spot_checks > 0 and k in (2, 3):
        rng = np.random.default_rng(seed + 2)
        picks = rng.choice(B, size=min(spot_checks, B), replace=False)
        for b in picks:
            mask = W[b][inv] > 0
            subA = A[mask]
            if k == 2:
                ex = gm.enumerate_exact(subA, device=device)
            else:
                from msegpu import gpu_maxscore_k3 as g3
                ex = g3.enumerate_exact_k3(subA, device=device)
            spot_total += 1
            if ex["best_count"] == counts[b]:
                spot_ok += 1
            elif ex["best_count"] > counts[b]:
                betas[b] = np.asarray(ex["best_beta"])
                counts[b] = ex["best_count"]

    if asymptotics == "nests":
        sub_norm, full_norm = ss_size ** (1 / 3), M ** (1 / 3)
    elif asymptotics == "coalitions":
        sub_norm, full_norm = ss_size ** 0.5, M ** 0.5
    else:
        raise ValueError("asymptotics must be 'nests' or 'coalitions'")
    normalized = sub_norm * (betas - point_beta)           # (B, k)
    alpha = 1.0 - level
    sym_ci, asym_ci = [], []
    for j in range(k):
        qa = quantile1(np.abs(normalized[:, j]), 1 - alpha)
        sym_ci.append([point_beta[j] - qa / full_norm,
                       point_beta[j] + qa / full_norm])
        asym_ci.append([
            point_beta[j] - quantile1(normalized[:, j], 1 - alpha / 2)
            / full_norm,
            point_beta[j] - quantile1(normalized[:, j], alpha / 2)
            / full_norm])

    if out_prefix:
        hdr = ",".join([f"b{j + 1}" for j in range(k)]
                       + [f"norm{j + 1}" for j in range(k)])
        np.savetxt(out_prefix + ".subsampling.estimates.csv",
                   np.hstack([betas, normalized]), delimiter=",",
                   header=hdr, comments="")
    return {"method": "subsampling", "point_beta": point_beta.tolist(),
            "symmetric_ci": sym_ci, "asymmetric_ci": asym_ci,
            "estimates": betas.tolist(), "subsample_counts": counts.tolist(),
            "sub_normalization": sub_norm, "full_normalization": full_norm,
            "spot_ok": spot_ok, "spot_total": spot_total,
            "ss_size": ss_size, "B": B, "level": level,
            "asymptotics": asymptotics}


# --------------------------------------------------------------------------
# method 2: smoothed subsampling CR (smoothedSubsamplingCR mirror)
# --------------------------------------------------------------------------

def smoothed_subsampling_cr(A, gids, ss_size=12, B=200, level=0.95,
                            bandwidth=None, point_beta=None,
                            box=(-10.0, 10.0), starts=16, steps=300,
                            seed=0, device=None, out_prefix=None):
    A = np.asarray(A, dtype=np.float64)
    device = gm.get_device(device)
    inv, M, rows = market_structure(gids)
    k = A.shape[1] - 1
    N = len(A)
    h_full = float(bandwidth) if bandwidth else default_smooth_bandwidth(A)
    tau_full = float(np.sqrt(N * h_full))

    if point_beta is None:
        # mirror maximizeSmoothed: bandwidth annealing 8*h0 -> h0/8
        ones = np.ones((1, N), dtype=np.float32)
        pb, _ = _batched_smoothed(
            A, ones, np.array([h_full]), box=box, starts=64, steps=250,
            seed=seed, device=device,
            ladder=(8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125))
        point_beta = pb[0]
    point_beta = np.asarray(point_beta, dtype=np.float64)

    W, _ = draw_subsamples(gids, ss_size, B, seed)
    roww = W[:, inv]                                       # (B, N)
    n_sub = roww.sum(axis=1)
    h_sub = np.empty(B)
    for b in range(B):
        if bandwidth:
            h_sub[b] = float(bandwidth)
        else:
            sub = A[roww[b] > 0]
            sig = float(np.std(sub[:, 1:], ddof=1)) or 1.0
            h_sub[b] = sig * len(sub) ** (-0.2)
    tau_sub = np.sqrt(n_sub * h_sub)

    betas, _ = _batched_smoothed(A, roww, h_sub, box=box, starts=starts,
                                 steps=steps, seed=seed + 1, device=device,
                                 init=point_beta, ladder=(1.0,))
    normalized = tau_sub[:, None] * (betas - point_beta)
    alpha = 1.0 - level
    sym_ci, asym_ci = [], []
    for j in range(k):
        qa = quantile1(np.abs(normalized[:, j]), 1 - alpha)
        sym_ci.append([point_beta[j] - qa / tau_full,
                       point_beta[j] + qa / tau_full])
        asym_ci.append([
            point_beta[j] - quantile1(normalized[:, j], 1 - alpha / 2)
            / tau_full,
            point_beta[j] - quantile1(normalized[:, j], alpha / 2)
            / tau_full])

    if out_prefix:
        hdr = ",".join([f"b{j + 1}" for j in range(k)]
                       + [f"norm{j + 1}" for j in range(k)])
        np.savetxt(out_prefix + ".smoothed.estimates.csv",
                   np.hstack([betas, normalized]), delimiter=",",
                   header=hdr, comments="")
    return {"method": "smoothed_subsampling",
            "point_beta": point_beta.tolist(),
            "symmetric_ci": sym_ci, "asymmetric_ci": asym_ci,
            "estimates": betas.tolist(), "full_bandwidth": h_full,
            "full_tau": tau_full, "sub_bandwidths": h_sub.tolist(),
            "sub_taus": tau_sub.tolist(), "ss_size": ss_size, "B": B,
            "level": level}


# --------------------------------------------------------------------------
# method 3: CJN cube-root bootstrap (cubeRootBootstrapCR mirror)
# --------------------------------------------------------------------------

def _phi(u):
    return np.exp(-0.5 * u * u) / np.sqrt(2.0 * np.pi)


def make_H(A, beta_hat, hest="plugin", bw=1.0, make_pos_def=False,
           pos_def_tol="drop", device=None):
    """Estimate H (Cattaneo-Jansson-Nagasawa 2020, sec. 3.1)."""
    A = np.asarray(A, dtype=np.float64)
    k = A.shape[1] - 1
    if isinstance(bw, str):
        raise NotImplementedError(
            "bw='rot' (rule-of-thumb) is not ported yet; pass a scalar or a "
            "(k x k) matrix, or compute the ROT value with the R package "
            "(MSE-R/R/rot.R) and pass it here")
    bw = np.asarray(bw, dtype=np.float64)
    if bw.ndim == 0:
        bw = np.full((k, k), float(bw))
    ext = np.concatenate([[1.0], np.asarray(beta_hat, dtype=np.float64)])
    H = np.empty((k, k))
    if hest == "plugin":
        z = A @ ext
        for r in range(k):
            for c in range(k):
                h = bw[r, c]
                u = z / h
                k1 = -u * _phi(u)                          # K'(u) = -u phi(u)
                H[r, c] = -np.mean(A[:, r + 1] * A[:, c + 1] * k1 / h ** 2)
    elif hest == "numder":
        pts, scale = [], []
        for r in range(k):
            for c in range(k):
                eps = bw[r, c]
                er, ec = np.zeros(k), np.zeros(k)
                er[r], ec[c] = eps, eps
                b = np.asarray(beta_hat, dtype=np.float64)
                pts += [b + er + ec, b + er - ec, b - er + ec, b - er - ec]
                scale.append(eps)
        S = gm.scores(A, np.array(pts), device=device).astype(np.float64) \
            / len(A)
        for i, (r, c) in enumerate([(r, c) for r in range(k)
                                    for c in range(k)]):
            t1, t2, t3, t4 = S[4 * i: 4 * i + 4]
            H[r, c] = (-t1 + t2 + t3 - t4) / (4.0 * scale[i] ** 2)
    else:
        raise ValueError("hest must be 'plugin' or 'numder'")
    if make_pos_def:
        vals, vecs = np.linalg.eigh(H)
        if vals.min() < 0:
            if pos_def_tol == "drop":
                vals = np.clip(vals, 0.0, None)
                H = vecs @ np.diag(vals) @ vecs.T
            else:
                H = H + (float(pos_def_tol) - vals.min()) * np.eye(k)
    return H


def cjn_bootstrap_cr(A, gids, B=200, level=0.95, point_beta=None,
                     hest="plugin", bw=1.0, make_pos_def=False,
                     pos_def_tol="drop", correction=True,
                     box=(-10.0, 10.0), pop=64, gens=250, centered=False,
                     seed=0, device=None, out_prefix=None):
    A = np.asarray(A, dtype=np.float64)
    device = gm.get_device(device)
    inv, M, rows = market_structure(gids)
    k = A.shape[1] - 1
    N = len(A)
    G = np.zeros((M, N), dtype=np.float32)
    G[inv, np.arange(N)] = 1.0
    if point_beta is None:
        point_beta = _point_estimate(A, box, seed, device)
    point_beta = np.asarray(point_beta, dtype=np.float64)

    H = make_H(A, point_beta, hest=hest, bw=bw, make_pos_def=make_pos_def,
               pos_def_tol=pos_def_tol, device=device)

    W = draw_bootstrap(gids, B, seed)
    n_r = W @ rows.astype(np.float32)                      # ineqs per draw
    c_r = (n_r / N) if correction else np.ones(B, dtype=np.float32)
    betas, _ = _batched_de(A, G, W, box=box, pop=pop, gens=gens,
                           seed=seed + 1, device=device, mode="cjn",
                           H=H, beta_hat=point_beta,
                           c_over_n=(c_r / n_r).astype(np.float32))
    estimates = betas - point_beta
    alpha = 1.0 - level
    cr = []
    for j in range(k):
        lo_q = quantile1(estimates[:, j], alpha / 2)
        hi_q = quantile1(estimates[:, j], 1 - alpha / 2)
        if centered:
            cr.append([lo_q, hi_q])
        else:
            cr.append([point_beta[j] + lo_q, point_beta[j] + hi_q])

    if out_prefix:
        hdr = ",".join([f"b{j + 1}" for j in range(k)]
                       + [f"centered{j + 1}" for j in range(k)])
        np.savetxt(out_prefix + ".cjn.estimates.csv",
                   np.hstack([betas, estimates]), delimiter=",",
                   header=hdr, comments="")
    return {"method": "cjn_bootstrap", "point_beta": point_beta.tolist(),
            "cr": cr, "estimates": estimates.tolist(),
            "raw_estimates": betas.tolist(), "H": H.tolist(),
            "weights": W.tolist(), "B": B, "level": level,
            "hest": hest, "correction": bool(correction),
            "centered": bool(centered)}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _print_intervals(name, point, pairs):
    print(f"  {name}:")
    for j, (lo, hi) in enumerate(pairs):
        print(f"    b{j + 1}: [{lo: .6f}, {hi: .6f}]   "
              f"(point {point[j]: .6f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataarray")
    ap.add_argument("groupids")
    ap.add_argument("--method", default="all",
                    choices=["subsampling", "smoothed", "cjn", "all"])
    ap.add_argument("--ss-size", type=int, default=12, dest="ss_size")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--level", type=float, default=0.95)
    ap.add_argument("--asymptotics", default="nests",
                    choices=["nests", "coalitions"])
    ap.add_argument("--box", nargs=2, type=float, default=(-10.0, 10.0))
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--gens", type=int, default=250)
    ap.add_argument("--spot-checks", type=int, default=10,
                    dest="spot_checks")
    ap.add_argument("--point-beta", nargs="+", type=float, dest="point_beta")
    ap.add_argument("--hest", default="plugin", choices=["plugin", "numder"])
    ap.add_argument("--bw", type=float, default=1.0)
    ap.add_argument("--make-pos-def", action="store_true",
                    dest="make_pos_def")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None,
                    help="prefix for estimates CSV exports")
    args = ap.parse_args()

    A, g = gm.load_dataarray(args.dataarray), np.loadtxt(
        args.groupids, delimiter=",", dtype=np.int64)
    dev = gm.get_device()
    _, M, _ = market_structure(g)
    print(f"device: {dev} "
          f"({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'})")
    print(f"dataArray: {A.shape[0]} inequalities x {A.shape[1]} attributes, "
          f"{M} markets; B={args.B}, ss_size={args.ss_size}, "
          f"level={args.level}")
    pb = args.point_beta
    if pb is None:
        t0 = time.time()
        pb = _point_estimate(A, tuple(args.box), args.seed, dev)
        print(f"point estimate: {pb} "
              f"(score {gm.scores(A, np.asarray([pb]))[0]}/{len(A)}, "
              f"{time.time() - t0:.1f}s)")

    if args.method in ("subsampling", "all"):
        t0 = time.time()
        r = subsampling_cr(A, g, ss_size=args.ss_size, B=args.B,
                           level=args.level, asymptotics=args.asymptotics,
                           point_beta=pb, box=tuple(args.box), pop=args.pop,
                           gens=args.gens, spot_checks=args.spot_checks,
                           seed=args.seed, device=dev, out_prefix=args.out)
        print(f"subsampling CR ({args.asymptotics}, {time.time() - t0:.1f}s, "
              f"exact spot-checks {r['spot_ok']}/{r['spot_total']}):")
        _print_intervals("symmetric ", pb, r["symmetric_ci"])
        _print_intervals("asymmetric", pb, r["asymmetric_ci"])

    if args.method in ("smoothed", "all"):
        t0 = time.time()
        r = smoothed_subsampling_cr(A, g, ss_size=args.ss_size, B=args.B,
                                    level=args.level, box=tuple(args.box),
                                    seed=args.seed, device=dev,
                                    out_prefix=args.out)
        print(f"smoothed subsampling CR (h_n={r['full_bandwidth']:.4f}, "
              f"tau_n={r['full_tau']:.1f}, {time.time() - t0:.1f}s):")
        _print_intervals("symmetric ", r["point_beta"], r["symmetric_ci"])
        _print_intervals("asymmetric", r["point_beta"], r["asymmetric_ci"])

    if args.method in ("cjn", "all"):
        t0 = time.time()
        r = cjn_bootstrap_cr(A, g, B=args.B, level=args.level, point_beta=pb,
                             hest=args.hest, bw=args.bw,
                             make_pos_def=args.make_pos_def,
                             box=tuple(args.box), pop=args.pop,
                             gens=args.gens, seed=args.seed, device=dev,
                             out_prefix=args.out)
        print(f"CJN cube-root bootstrap ({args.hest}, "
              f"H={np.asarray(r['H']).round(5).tolist()}, "
              f"{time.time() - t0:.1f}s):")
        _print_intervals("quantile  ", pb, r["cr"])


if __name__ == "__main__":
    main()
