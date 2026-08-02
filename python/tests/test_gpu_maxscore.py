"""Tests for gpu_maxscore.py — the Python/GPU port of the MSE max-score objective.

The contract under test:
  * scores() must reproduce Mathematica's objective[dataArray, b1, ..., bk]
    EXACTLY (integer-for-integer) on the golden fixture exported by
    export_dataArray.wls (full float64 round-trip CSV).
  * Ties count as satisfied: UnitStep[0] == 1  ->  dot >= 0.
  * enumerate_exact() returns the certified global maximum for k == 2.

Run:  python test_gpu_maxscore.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _data  # noqa: E402  (adds python/ to sys.path)

from msegpu import gpu_maxscore as gm  # noqa: E402  (module under test)

DATA = _data.example("m1small.dataArray.csv")
GOLDEN = _data.example("m1small.golden.csv")

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        failures.append(name)


def test_golden_counts_match_mathematica():
    A = gm.load_dataarray(DATA)
    g = np.loadtxt(GOLDEN, delimiter=",")
    B, want = g[:, :-1], g[:, -1].astype(np.int64)
    got = gm.scores(A, B)
    check(
        "golden counts match Mathematica exactly",
        np.array_equal(got, want),
        f"({(got == want).sum()}/{len(want)} rows equal, "
        f"max |diff| = {np.abs(got - want).max() if len(want) else 0})",
    )


def test_tie_counts_as_satisfied():
    # UnitStep[0] == 1: rows engineered to hit the boundary exactly.
    A = np.array(
        [
            [0.0, 0.0, 0.0],   # 0 everywhere            -> satisfied
            [1.0, -1.0, 0.0],  # 0 at b = (1, anything)  -> satisfied
            [-1.0, 0.0, 2.0],  # 0 at b = (*, 0.5)       -> satisfied
            [-1.0, -1.0, -1.0]  # -3 at b = (1, 1)       -> violated
        ]
    )
    got = gm.scores(A, np.array([[1.0, 0.5]]))
    check("ties (dot == 0) count as satisfied", got[0] == 3, f"(count={got[0]})")


def test_enumeration_on_synthetic_box():
    # 1 + b1 >= 0, 1 - b1 >= 0, 1 + b2 >= 0, 1 - b2 >= 0 : all 4 hold on the
    # box |b1|<=1, |b2|<=1.  Fifth row needs b1+b2 >= 3 -> incompatible with
    # any of the first four being tight except at corners where it still
    # fails.  Global max = 4.
    A = np.array(
        [
            [1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
            [-3.0, 1.0, 1.0],
        ]
    )
    res = gm.enumerate_exact(A)
    check(
        "exact enumeration on synthetic box == 4",
        res["best_count"] == 4,
        f"(got {res['best_count']}, beta={res['best_beta']})",
    )


def test_enumeration_certifies_real_data():
    A = gm.load_dataarray(DATA)
    g = np.loadtxt(GOLDEN, delimiter=",")
    golden_max = int(g[:, -1].max())
    res = gm.enumerate_exact(A)
    check(
        "enumeration >= best golden sample",
        res["best_count"] >= golden_max,
        f"(exact {res['best_count']} vs golden max {golden_max})",
    )
    # the reported optimum must be reproducible by the plain scorer
    rescore = gm.scores(A, np.asarray([res["best_beta"]]))[0]
    check(
        "reported beta reproduces certified count via scores()",
        rescore == res["best_count"],
        f"(rescore {rescore} vs certified {res['best_count']})",
    )
    check("rational certification ran", res["certified"], f"({res['n_verified']} candidates exactly verified)")


def test_two_exact_methods_agree():
    A = gm.load_dataarray(DATA)
    sweep = gm.enumerate_exact(A, method="sweep")
    brute = gm.enumerate_exact(A, method="vertices")
    check(
        "sweep and brute-force vertex enumeration agree",
        sweep["best_count"] == brute["best_count"],
        f"(sweep {sweep['best_count']} vs brute {brute['best_count']})",
    )


def test_bound_chunk_target_adapts_to_free_vram():
    # regression: two paranoid processes sharing the GPU OOMed because chunk
    # sizing ignored actually-free VRAM (observed: 1 GiB alloc with 299 MiB
    # free while another run held 4.17 GiB)
    L = 30625
    generous = gm._bound_chunk_target(L, None, free_bytes=6 << 30)
    tight = gm._bound_chunk_target(L, None, free_bytes=1 << 30)
    check("bound-pass chunks capped by PAR_BUDGET when VRAM is plentiful",
          generous == gm.PAR_BUDGET // L, f"(got {generous})")
    check("bound-pass chunks shrink under VRAM pressure",
          0 < tight * L * 20 <= (1 << 30) * 0.6,
          f"(target {tight} -> peak ~{tight * L * 20 / 2**20:.0f} MiB "
          f"of 1024 MiB free)")
    check("bound-pass target never hits zero",
          gm._bound_chunk_target(10 ** 9, None, free_bytes=1 << 20) >= 1)


def test_pair_chunks_respect_target():
    # regression: a single i-row larger than `target` must be split, or the
    # paranoid pass OOMs at L ~ 3e4 (observed: 6.99 GiB alloc on a 6 GB GPU)
    lines = np.arange(100)
    target = 7
    seen = set()
    oversized = 0
    for ii, jj in gm._pair_chunks(lines, target):
        if len(ii) > target:
            oversized += 1
        for a, b in zip(ii, jj):
            seen.add((int(a), int(b)))
    check("pair chunks never exceed target", oversized == 0,
          f"({oversized} oversized chunks)")
    check("pair chunks cover all C(L,2) pairs exactly once",
          len(seen) == 100 * 99 // 2, f"({len(seen)} of {100 * 99 // 2})")


def test_paranoid_on_synthetic_box():
    # same synthetic arrangement as above, incl. exactly-parallel pairs
    # (rows 1&2 and 3&4 have D == 0 exactly -> the exact-skip path runs)
    A = np.array(
        [
            [1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
            [-3.0, 1.0, 1.0],
        ]
    )
    res = gm.enumerate_exact(A, paranoid=True)
    check("paranoid synthetic box == 4", res["best_count"] == 4,
          f"(got {res['best_count']})")
    check("paranoid result is flagged airtight", res.get("airtight") is True,
          f"(survivors={res.get('n_paranoid_survivors')}, "
          f"uncertain_parallel={res.get('n_uncertain_parallel')})")


def test_paranoid_matches_standard_on_real_data():
    A = gm.load_dataarray(DATA)
    std = gm.enumerate_exact(A)
    par = gm.enumerate_exact(A, paranoid=True)
    check(
        "paranoid certificate confirms standard result",
        par["best_count"] == std["best_count"] and par.get("airtight") is True,
        f"(paranoid {par['best_count']} vs standard {std['best_count']}, "
        f"{par.get('n_pairs_bounded')} pairs rigorously bounded, "
        f"{par.get('n_paranoid_survivors')} survivors, "
        f"{par.get('n_uncertain_parallel')} uncertain-parallel)",
    )
    rescore = gm.scores(A, np.asarray([par["best_beta"]]))[0]
    check("paranoid beta reproduces certified count",
          rescore == par["best_count"],
          f"(rescore {rescore} vs certified {par['best_count']})")


def test_search_methods_bounded_by_exact():
    A = gm.load_dataarray(DATA)
    exact = gm.enumerate_exact(A)["best_count"]
    sob = gm.sobol_scan(A, n=1 << 15, seed=7)
    de = gm.de_maximize(A, seed=7)
    check("sobol scan <= exact", sob["best_count"] <= exact,
          f"(sobol {sob['best_count']} <= exact {exact})")
    check("DE <= exact", de["best_count"] <= exact,
          f"(DE {de['best_count']} <= exact {exact})")
    check("DE finds a near-optimal score (>= 99% of exact)",
          de["best_count"] >= 0.99 * exact,
          f"(DE {de['best_count']} vs exact {exact})")


if __name__ == "__main__":
    test_golden_counts_match_mathematica()
    test_tie_counts_as_satisfied()
    test_enumeration_on_synthetic_box()
    test_enumeration_certifies_real_data()
    test_two_exact_methods_agree()
    test_bound_chunk_target_adapts_to_free_vram()
    test_pair_chunks_respect_target()
    test_paranoid_on_synthetic_box()
    test_paranoid_matches_standard_on_real_data()
    test_search_methods_bounded_by_exact()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        sys.exit(1)
    print("ALL TESTS PASSED")
