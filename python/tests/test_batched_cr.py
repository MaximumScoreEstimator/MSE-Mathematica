"""Tests for batched_cr.py — GPU-batched CR/bootstrap pipeline.

Anchors: full25.dataArray.csv (25 markets x 1225 ineqs, k=2), certified
point estimate beta_hat = (3.83345894927859, 2.9240294824446744) with score
29966/30625 (exact, airtight-confirmed).

Semantics mirrored from:
  * confidence.m  pointIdentifiedCR      (markets w/o replacement, b^(1/3) or
                                          b^(1/2), symmetric+asymmetric CIs)
  * smoothed.m    smoothedSubsamplingCR  (sqrt(n h) normalization, per-sub h)
  * MSE-R         cubeRootBootstrapCR    (CJN 2020: markets WITH replacement,
                                          c*S_sample - S_full - quadratic)

Run:  ./.venv/bin/python test_batched_cr.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _data  # noqa: E402  (adds python/ to sys.path)

from msegpu import gpu_maxscore as gm  # noqa: E402
from msegpu import batched_cr as bc  # noqa: E402

A = gm.load_dataarray(_data.example("full25.dataArray.csv"))
GIDS = np.loadtxt(_data.example("full25.groupIDs.csv"),
                  delimiter=",", dtype=np.int64)
BHAT = [3.83345894927859, 2.9240294824446744]   # certified interior optimum
OPT = 29966

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  {detail}" if detail else ""), flush=True)
    if not cond:
        failures.append(name)


def test_quantile_matches_mathematica_and_r_type1():
    x = np.arange(1.0, 11.0)          # 1..10
    q95 = bc.quantile1(x, 0.95)       # Mathematica Quantile[Range[10], .95]
    q25 = bc.quantile1(x, 0.25)
    check("type-1 quantile matches Mathematica/R",
          q95 == 10.0 and q25 == 3.0, f"(q95={q95}, q25={q25})")


def test_subsample_masks():
    W, sizes = bc.draw_subsamples(GIDS, ss_size=5, B=12, seed=3)
    ok = W.shape == (12, 25) and np.all(W.sum(axis=1) == 5) \
        and np.all((W == 0) | (W == 1)) and len(sizes) == 12
    check("subsample masks: shape, size, 0/1", ok,
          f"(shape {W.shape}, row sums {np.unique(W.sum(axis=1))})")
    W2, _ = bc.draw_subsamples(GIDS, ss_size=5, B=12, seed=3)
    check("subsample masks deterministic", np.array_equal(W, W2))


def test_batched_de_matches_exact_per_subsample():
    # THE core correctness claim: the batched engine finds the same subsample
    # optima as the certified exact sweep, for every replication.
    res = bc.subsampling_cr(A, GIDS, ss_size=5, B=6, point_beta=BHAT,
                            spot_checks=6, seed=11, gens=400)
    check("all 6 spot-checked replications match exact optimum",
          res["spot_ok"] == 6 and res["spot_total"] == 6,
          f"({res['spot_ok']}/{res['spot_total']}, "
          f"counts={res['subsample_counts'][:6]})")


def test_subsampling_cr_end_to_end(tmpprefix="_test_cr"):
    res = bc.subsampling_cr(A, GIDS, ss_size=12, B=24, point_beta=BHAT,
                            spot_checks=2, seed=5, out_prefix=tmpprefix)
    k = A.shape[1] - 1
    sym, asym = np.asarray(res["symmetric_ci"]), np.asarray(res["asymmetric_ci"])
    ok = sym.shape == (k, 2) and asym.shape == (k, 2) \
        and np.all(sym[:, 0] <= np.asarray(BHAT)) \
        and np.all(sym[:, 1] >= np.asarray(BHAT)) \
        and np.all(np.isfinite(asym))
    check("subsampling CR: interval shapes, symmetric contains point", ok,
          f"(sym={sym.tolist()})")
    check("normalization mirrors pointIdentifiedCR (nests: b^(1/3))",
          abs(res["sub_normalization"] - 12 ** (1 / 3)) < 1e-12
          and abs(res["full_normalization"] - 25 ** (1 / 3)) < 1e-12)
    path = tmpprefix + ".subsampling.estimates.csv"
    est = np.loadtxt(path, delimiter=",", skiprows=1)
    check("estimates CSV written (B rows, raw + normalized)",
          est.shape == (24, 2 * k), f"({path}: {est.shape})")
    os.remove(path)


def test_smoothed_subsampling_cr():
    hfull = bc.default_smooth_bandwidth(A)
    check("default bandwidth = sigma * n^(-1/5) > 0",
          hfull > 0 and abs(hfull - np.std(A[:, 1:], ddof=1)
                            * len(A) ** (-0.2)) < 1e-9, f"(h={hfull:.4f})")
    res = bc.smoothed_subsampling_cr(A, GIDS, ss_size=12, B=16, seed=5)
    k = A.shape[1] - 1
    sym = np.asarray(res["symmetric_ci"])
    ok = sym.shape == (k, 2) and np.all(np.isfinite(sym)) \
        and res["full_tau"] > 0 and np.all(np.asarray(res["sub_taus"]) > 0) \
        and len(res["estimates"]) == 16
    check("smoothed subsampling CR: shapes, taus, finiteness", ok,
          f"(tau_n={res['full_tau']:.1f}, sym={sym.tolist()})")
    beta_pt = np.asarray(res["point_beta"])
    check("smoothed point estimate scores near the certified optimum",
          gm.scores(A, beta_pt[None, :])[0] >= 0.985 * OPT,
          f"(score {gm.scores(A, beta_pt[None, :])[0]}/{OPT})")


def test_smoothed_block_invariance():
    # regression: B=200 OOMed at 5.67 GiB shared with another process; the
    # fix chunks replications into blocks. Per-replication gradients are
    # separable, so blocked and unblocked runs must agree.
    W, _ = bc.draw_subsamples(GIDS, ss_size=5, B=6, seed=9)
    inv, M, _ = bc.market_structure(GIDS)
    roww = W[:, inv]
    h = np.full(6, bc.default_smooth_bandwidth(A))
    b_all, o_all = bc._batched_smoothed(A, roww, h, starts=4, steps=60,
                                        seed=3)
    b_blk, o_blk = bc._batched_smoothed(A, roww, h, starts=4, steps=60,
                                        seed=3, rep_block=2)
    check("smoothed optimizer: blocked == unblocked",
          np.allclose(b_all, b_blk, atol=1e-4)
          and np.allclose(o_all, o_blk, rtol=1e-5),
          f"(max beta diff {np.abs(b_all - b_blk).max():.2e})")


def test_cjn_H_matrices():
    Hp = bc.make_H(A, BHAT, hest="plugin", bw=1.0)
    Hn = bc.make_H(A, BHAT, hest="numder", bw=1.0)
    ok = Hp.shape == (2, 2) and np.all(np.isfinite(Hp)) \
        and abs(Hp[0, 1] - Hp[1, 0]) < 1e-9 and np.all(np.isfinite(Hn))
    check("H estimators: plugin symmetric+finite, numder finite", ok,
          f"(plugin={Hp.round(6).tolist()}, numder={Hn.round(6).tolist()})")
    Hd = bc.make_H(A, BHAT, hest="plugin", bw=1.0, make_pos_def=True,
                   pos_def_tol="drop")
    check("PSD correction (drop) yields eigenvalues >= 0",
          np.linalg.eigvalsh(Hd).min() >= -1e-12)


def test_cjn_bootstrap_cr():
    res = bc.cjn_bootstrap_cr(A, GIDS, B=16, point_beta=BHAT, seed=5,
                              bw=1.0, make_pos_def=True)
    k = A.shape[1] - 1
    cr = np.asarray(res["cr"])
    ok = cr.shape == (k, 2) and np.all(np.isfinite(cr)) \
        and np.asarray(res["estimates"]).shape == (16, k) \
        and np.asarray(res["H"]).shape == (k, k)
    check("CJN bootstrap: cr/estimates/H shapes and finiteness", ok,
          f"(cr={cr.round(4).tolist()})")
    W = np.asarray(res["weights"])
    check("CJN resampling: M markets WITH replacement (weights sum to 25)",
          W.shape == (16, 25) and np.all(W.sum(axis=1) == 25)
          and W.max() > 1, f"(max multiplicity {W.max()})")


if __name__ == "__main__":
    test_quantile_matches_mathematica_and_r_type1()
    test_subsample_masks()
    test_batched_de_matches_exact_per_subsample()
    test_subsampling_cr_end_to_end()
    test_smoothed_subsampling_cr()
    test_smoothed_block_invariance()
    test_cjn_H_matrices()
    test_cjn_bootstrap_cr()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        sys.exit(1)
    print("ALL TESTS PASSED")
