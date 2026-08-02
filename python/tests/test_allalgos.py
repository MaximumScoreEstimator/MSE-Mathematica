"""Test suite for allalgos/ — every algorithm against known certified optima.

Anchors (established by gpu_maxscore / gpu_maxscore_k3 with rational
certification and confirmed airtight where noted):
  * m1small.dataArray.csv (1225 x 3, k=2): global max = 1203  (airtight)
  * m12s4.dataArray.csv   (  66 x 4, k=3): global max = 45    (airtight)

Contract for every algorithm module:
  solve(A, ...) -> dict with at least:
    best_count : int   -- fp64-rescorable objective value of best_beta
    best_beta  : list  -- point achieving best_count under plain scores()
  plus module-specific fields (certified, upper_bound, epsilon_bound, ...).

Run:  ./.venv/bin/python test_allalgos.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _data  # noqa: E402  (adds python/ to sys.path)

from msegpu import gpu_maxscore as gm  # noqa: E402

from msegpu.allalgos import common  # noqa: E402
from msegpu.allalgos import sobol  # noqa: E402
from msegpu.allalgos import de  # noqa: E402
from msegpu.allalgos import exact_k1  # noqa: E402
from msegpu.allalgos import exact_k2  # noqa: E402
from msegpu.allalgos import exact_k3  # noqa: E402
from msegpu.allalgos import exact_kgen  # noqa: E402
from msegpu.allalgos import line_ascent  # noqa: E402
from msegpu.allalgos import flat2_ascent  # noqa: E402
from msegpu.allalgos import milp  # noqa: E402
from msegpu.allalgos import bnb  # noqa: E402
from msegpu.allalgos import mcmc_lte  # noqa: E402
from msegpu.allalgos import smooth_cont  # noqa: E402
from msegpu.allalgos import vc_subsample  # noqa: E402

A2 = gm.load_dataarray(_data.example("m1small.dataArray.csv"))
A3 = gm.load_dataarray(_data.example("m12s4.dataArray.csv"))
OPT2, OPT3 = 1203, 45

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  {detail}" if detail else ""), flush=True)
    if not cond:
        failures.append(name)


def run(mod, A, opt, name, hard_floor=None, must_be_exact=False, **kw):
    """Common invariants: <= certified optimum; beta reproduces the count."""
    t0 = time.time()
    res = mod.solve(A, **kw)
    dt = time.time() - t0
    got = res["best_count"]
    rescore = int(gm.scores(A, np.asarray([res["best_beta"]]))[0])
    ok = got <= opt and rescore == got
    if must_be_exact:
        ok = ok and got == opt
    if hard_floor is not None:
        ok = ok and got >= hard_floor
    check(name, ok,
          f"(count {got}/{opt}, rescore {rescore}, {dt:.1f}s"
          + (f", floor {hard_floor}" if hard_floor is not None else "") + ")")
    return res


def test_exact_family():
    # k = 1: synthetic with known answer (max 2 of 3, see rows)
    A1 = np.array([[1.0, 1.0], [1.0, -1.0], [-3.0, 1.0]])
    r = exact_k1.solve(A1)
    check("exact_k1 synthetic == 2",
          r["best_count"] == 2 and r["certified"],
          f"(got {r['best_count']}, beta={r['best_beta']})")
    rescore = int(gm.scores(A1, np.asarray([r["best_beta"]]))[0])
    check("exact_k1 beta rescores", rescore == r["best_count"])
    # tie handling: row exactly zero at optimum must count
    A1t = np.array([[0.0, 0.0], [2.0, -1.0], [-2.0, 1.0]])
    check("exact_k1 ties counted", exact_k1.solve(A1t)["best_count"] == 3)

    r2 = run(exact_k2, A2, OPT2, "exact_k2 == certified optimum",
             must_be_exact=True)
    check("exact_k2 reports certification", r2.get("certified") is True)
    r3 = run(exact_k3, A3, OPT3, "exact_k3 == certified optimum",
             must_be_exact=True)
    check("exact_k3 reports certification", r3.get("certified") is True)

    g2 = run(exact_kgen, A2, OPT2, "exact_kgen (k=2) == certified optimum",
             must_be_exact=True)
    check("exact_kgen k=2 certified", g2.get("certified") is True)
    g3 = run(exact_kgen, A3, OPT3, "exact_kgen (k=3) == certified optimum",
             must_be_exact=True)
    check("exact_kgen k=3 certified", g3.get("certified") is True)


def test_certified_general():
    m3 = run(milp, A3, OPT3, "MILP (k=3, 66 rows) == optimum in box",
             must_be_exact=True, time_limit=60.0)
    check("MILP claimed == rescored (within 1)",
          abs(m3["claimed_count"] - m3["best_count"]) <= 1,
          f"(claimed {m3['claimed_count']} vs rescored {m3['best_count']})")
    m2 = run(milp, A2, OPT2, "MILP (k=2, 1225 rows, 60s budget) sane",
             hard_floor=1190, time_limit=60.0)
    check("MILP k=2 within-box claim <= certified optimum",
          m2["claimed_count"] <= OPT2, f"(claimed {m2['claimed_count']})")

    b3 = run(bnb, A3, OPT3, "B&B (k=3) incumbent == optimum",
             must_be_exact=True, max_nodes=300_000)
    check("B&B upper bound >= optimum", b3["upper_bound"] >= OPT3,
          f"(upper {b3['upper_bound']}, closed={b3['closed']})")
    b2 = run(bnb, A2, OPT2, "B&B (k=2) incumbent == optimum",
             must_be_exact=True, max_nodes=150_000)
    check("B&B k=2 upper bound >= optimum", b2["upper_bound"] >= OPT2,
          f"(upper {b2['upper_bound']}, closed={b2['closed']})")


def test_heuristics():
    run(sobol, A2, OPT2, "sobol (k=2) sane", hard_floor=1195, seed=7)
    run(de, A2, OPT2, "DE (k=2) finds optimum", must_be_exact=True, seed=7)
    run(de, A3, OPT3, "DE (k=3) finds optimum", must_be_exact=True, seed=7)

    run(line_ascent, A2, OPT2, "line-search ascent (k=2)",
        hard_floor=OPT2 - 2, seed=7)
    run(line_ascent, A3, OPT3, "line-search ascent (k=3)",
        hard_floor=OPT3 - 1, seed=7)

    # 2-flat ascent is EXACT at k=2 (single flat = whole plane)
    run(flat2_ascent, A2, OPT2, "2-flat ascent (k=2) is exact",
        must_be_exact=True, seed=7)
    run(flat2_ascent, A3, OPT3, "2-flat ascent (k=3) finds optimum",
        must_be_exact=True, seed=7)

    run(mcmc_lte, A2, OPT2, "parallel-tempered MCMC (k=2) sane",
        hard_floor=1190, seed=7)
    run(smooth_cont, A2, OPT2, "smoothing continuation (k=2) sane",
        hard_floor=1195, seed=7)
    run(smooth_cont, A3, OPT3, "smoothing continuation (k=3) sane",
        hard_floor=OPT3 - 3, seed=7)


def test_vc_subsample():
    r = run(vc_subsample, A2, OPT2, "VC subsample-exact (k=2) sane",
            hard_floor=1150, m=300, B=6, seed=7)
    check("VC bound reported and positive",
          0 < r["epsilon_bound"] < 1,
          f"(eps={r['epsilon_bound']:.3f} -> additive {r['epsilon_bound'] * len(A2):.0f} rows)")


def test_per_market_reporting():
    gids = np.loadtxt(_data.example("m1small.groupIDs.csv"),
                      delimiter=",", dtype=np.int64)
    res = de.solve(A2, seed=7)
    stats = common.market_table(A2, gids, res["best_beta"])
    check("per-market stats consistent with total",
          sum(s for _, s, _ in stats) == res["best_count"],
          f"(markets: {stats})")


if __name__ == "__main__":
    test_exact_family()
    test_certified_general()
    test_heuristics()
    test_vc_subsample()
    test_per_market_reporting()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        sys.exit(1)
    print("ALL TESTS PASSED")
