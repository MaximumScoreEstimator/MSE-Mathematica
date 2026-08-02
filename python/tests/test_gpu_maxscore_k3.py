"""Tests for gpu_maxscore_k3.py — exact k=3 max-score via plane-restriction.

Trust chain: build_dataarray.py is proven to reproduce the Mathematica
dataArray export bitwise on m1small (k=2); the k=3 fixtures are built by the
same code, and m1s4's first three columns must equal m1small's Mathematica
export bitwise (same inequality structure, 4th attribute appended).

Run:  python test_gpu_maxscore_k3.py
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _data  # noqa: E402  (adds python/ to sys.path)

from msegpu import gpu_maxscore as gm  # noqa: E402
from msegpu import gpu_maxscore_k3 as g3  # noqa: E402
from msegpu.build_dataarray import build_dataarray  # noqa: E402

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        failures.append(name)


def test_builder_reproduces_mathematica():
    A, _ = build_dataarray(os.path.join(_data.REPO, "import",
                                        "round1m1-1.small.xls.pre.dat"))
    M = gm.load_dataarray(_data.example("m1small.dataArray.csv"))
    check("python builder == Mathematica dataArray (bitwise, in order)",
          A.shape == M.shape and bool((A == M).all()),
          f"({int((A == M).all(axis=1).sum())}/{len(M)} rows identical)")


def test_m1s4_extends_m1small():
    A4 = gm.load_dataarray(_data.example("m1s4.dataArray.csv"))
    M = gm.load_dataarray(_data.example("m1small.dataArray.csv"))
    check("m1s4 columns 1-3 == Mathematica m1small export (bitwise)",
          A4.shape == (1225, 4) and bool((A4[:, :3] == M).all()))


def test_scores_k3_ties():
    A = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],     # 0 everywhere              -> satisfied
            [1.0, -1.0, 0.0, 0.0],    # 0 at b1 == 1              -> satisfied
            [-2.0, 0.0, 4.0, 0.0],    # 0 at b2 == 0.5            -> satisfied
            [-1.0, 0.0, 0.0, 2.0],    # 0 at b3 == 0.5            -> satisfied
            [-1.0, -1.0, -1.0, -1.0]  # -3 at (1, .5, .5)         -> violated
        ]
    )
    got = gm.scores(A, np.array([[1.0, 0.5, 0.5]]))
    check("k=3 ties (dot == 0) count as satisfied", got[0] == 4,
          f"(count={got[0]})")


def test_synthetic_box_k3():
    # |b_i| <= 1 box: max = 6 (all six faces); 7th row needs b1+b2+b3 >= 4,
    # incompatible with all upper faces -> global max stays 6, attained both
    # on the box and e.g. at (4,0,0) where the 7th ties at zero.
    A = np.array(
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, -1.0],
            [-4.0, 1.0, 1.0, 1.0],
        ]
    )
    res = g3.enumerate_exact_k3(A)
    check("k=3 exact on synthetic box == 6", res["best_count"] == 6,
          f"(got {res['best_count']}, beta={res['best_beta']})")
    par = g3.enumerate_exact_k3(A, paranoid=True)
    check("k=3 paranoid on synthetic box == 6 and airtight",
          par["best_count"] == 6 and par.get("airtight") is True,
          f"(survivors={par.get('n_paranoid_survivors')}, "
          f"uncertain={par.get('n_uncertain_singular')})")


def test_cramer_expansions_match_numpy():
    import torch
    rng = np.random.default_rng(1)
    o = rng.normal(size=12)
    n = rng.normal(size=(12, 3))
    dev = gm.get_device()
    o_t = torch.as_tensor(o, dtype=torch.float64, device=dev)
    n_t = torch.as_tensor(n, dtype=torch.float64, device=dev)
    trips = list(itertools.combinations(range(12), 3))
    ii, jj, kk = (torch.as_tensor(np.array(x), device=dev)
                  for x in zip(*trips))
    D, N1, N2, N3, *_ = g3._cramer3(o_t, n_t, ii, jj, kk)
    ok = True
    for t, (i, j, k) in enumerate(trips):
        M = n[[i, j, k]]
        d_np = np.linalg.det(M)
        v_np = np.linalg.solve(M, -o[[i, j, k]])
        d, v = float(D[t]), np.array([float(N1[t]), float(N2[t]),
                                      float(N3[t])]) / float(D[t])
        if abs(d - d_np) > 1e-9 * (1 + abs(d_np)) or \
           np.abs(v - v_np).max() > 1e-6 * (1 + np.abs(v_np).max()):
            ok = False
            break
    check("GPU Cramer expansions match numpy solve", ok)


def _brute_k3_fp64(A):
    """Independent slow check: score every C(L,3) vertex, tolerance-counted."""
    o, n = A[:, 0], A[:, 1:4]
    lines = np.flatnonzero(np.any(n != 0.0, axis=1))
    best = -1
    for i, j, k in itertools.combinations(lines.tolist(), 3):
        M = n[[i, j, k]]
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        v = np.linalg.solve(M, -o[[i, j, k]])
        val = o + n @ v
        tol = 1e-9 * (np.abs(o) + np.abs(n) @ np.abs(v) + 1.0)
        best = max(best, int((val >= -tol).sum()))
    return best


def test_enum_k3_on_real_fixture():
    A = gm.load_dataarray(_data.example("m12s4.dataArray.csv"))
    res = g3.enumerate_exact_k3(A)
    brute = _brute_k3_fp64(A)
    check("plane-sweep == independent brute vertex enumeration",
          res["best_count"] == brute,
          f"(sweep {res['best_count']} vs brute {brute} of {len(A)})")
    rescore = gm.scores(A, np.asarray([res["best_beta"]]))[0]
    check("k=3 reported beta reproduces certified count",
          rescore == res["best_count"],
          f"(rescore {rescore} vs certified {res['best_count']})")
    check("k=3 rational certification ran", res["certified"],
          f"({res['n_verified']} triples exactly verified)")


def test_paranoid_k3_on_real_fixture():
    A = gm.load_dataarray(_data.example("m12s4.dataArray.csv"))
    std = g3.enumerate_exact_k3(A)
    par = g3.enumerate_exact_k3(A, paranoid=True)
    check("k=3 paranoid confirms standard result",
          par["best_count"] == std["best_count"]
          and par.get("airtight") is True,
          f"(paranoid {par['best_count']} vs standard {std['best_count']}, "
          f"{par.get('n_triples_bounded')} triples bounded, "
          f"{par.get('n_paranoid_survivors')} survivors, "
          f"{par.get('n_uncertain_singular')} uncertain-singular)")


def test_search_methods_bounded_by_exact_k3():
    A = gm.load_dataarray(_data.example("m12s4.dataArray.csv"))
    exact = g3.enumerate_exact_k3(A)["best_count"]
    sob = gm.sobol_scan(A, n=1 << 14, seed=7)
    de = gm.de_maximize(A, seed=7)
    check("k=3 sobol <= exact", sob["best_count"] <= exact,
          f"(sobol {sob['best_count']} <= exact {exact})")
    check("k=3 DE <= exact", de["best_count"] <= exact,
          f"(DE {de['best_count']} <= exact {exact})")


if __name__ == "__main__":
    test_builder_reproduces_mathematica()
    test_m1s4_extends_m1small()
    test_scores_k3_ties()
    test_synthetic_box_k3()
    test_cramer_expansions_match_numpy()
    test_enum_k3_on_real_fixture()
    test_paranoid_k3_on_real_fixture()
    test_search_methods_bounded_by_exact_k3()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        sys.exit(1)
    print("ALL TESTS PASSED")
