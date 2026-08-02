"""Tests for the bundled k=1..5 datasets (k<k>.dataArray.csv + groupIDs).

Each fixture is match-structured (factual-vs-swap inequalities from
simulated matched markets) with a planted signal beta*.  Correctness is
established by CROSS-METHOD AGREEMENT: the specialized certified solver
(k <= 3) must equal the independent generic-k certified enumerator, and
every non-certified method must stay <= the certified optimum.

Run:  ./.venv/bin/python test_fixtures.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _data  # noqa: E402  (adds python/ to sys.path)

from msegpu import gpu_maxscore as gm  # noqa: E402
from msegpu.allalgos import common  # noqa: E402
from msegpu.allalgos import exact_k1  # noqa: E402
from msegpu.allalgos import exact_k2  # noqa: E402
from msegpu.allalgos import exact_k3  # noqa: E402
from msegpu.allalgos import exact_kgen  # noqa: E402
from msegpu.allalgos import milp  # noqa: E402
from msegpu.allalgos import bnb  # noqa: E402
from msegpu.allalgos import de  # noqa: E402
from msegpu.allalgos import flat2_ascent  # noqa: E402
from msegpu.allalgos.make_datasets import SPECS  # noqa: E402 (beta*/k sizes)

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  {detail}" if detail else ""), flush=True)
    if not cond:
        failures.append(name)


def test_fixture(k):
    da = _data.fixture(f"k{k}.dataArray.csv")
    gi = _data.fixture(f"k{k}.groupIDs.csv")
    check(f"k{k}: files exist", os.path.exists(da) and os.path.exists(gi))
    if not (os.path.exists(da) and os.path.exists(gi)):
        return
    A = gm.load_dataarray(da)
    g = np.loadtxt(gi, delimiter=",", dtype=np.int64)
    spec = SPECS[k]
    n_ineq = sum(n * (n - 1) // 2 for n in [spec["n_up"]] * spec["markets"])
    check(f"k{k}: shape {A.shape} and groupIDs consistent",
          A.shape == (n_ineq, k + 1) and len(g) == n_ineq
          and len(np.unique(g)) == spec["markets"])

    # planted signal: beta* must score well above random guessing (~50%)
    s_star = common.rescore(A, list(spec["beta"]))
    check(f"k{k}: planted beta* scores > 55%", s_star > 0.55 * len(A),
          f"(beta*={spec['beta']} -> {s_star}/{len(A)})")

    # certified reference optimum: above the plant, below saturation
    ref = exact_kgen.solve(A)
    check(f"k{k}: kgen certified and >= beta* score",
          ref["certified"] and ref["best_count"] >= s_star,
          f"(OPT={ref['best_count']}/{len(A)})")
    check(f"k{k}: optimum not saturated (interesting fixture)",
          ref["best_count"] < len(A),
          f"({ref['best_count']} < {len(A)})")

    # cross-method agreement for the specialized certified solvers
    if k == 1:
        alt = exact_k1.solve(A)
        check(f"k{k}: exact_k1 == kgen",
              alt["best_count"] == ref["best_count"],
              f"({alt['best_count']} vs {ref['best_count']})")
    elif k == 2:
        alt = exact_k2.solve(A)
        check(f"k{k}: exact_k2 == kgen",
              alt["best_count"] == ref["best_count"],
              f"({alt['best_count']} vs {ref['best_count']})")
    elif k == 3:
        alt = exact_k3.solve(A)
        check(f"k{k}: exact_k3 == kgen",
              alt["best_count"] == ref["best_count"],
              f"({alt['best_count']} vs {ref['best_count']})")

    # every other method bounded by the certified optimum
    for name, mod, kw in (("DE", de, {"seed": 7}),
                          ("flat2", flat2_ascent, {"seed": 7}),
                          ("bnb", bnb, {"max_nodes": 200_000}),
                          ("milp", milp, {"time_limit": 30.0})):
        r = mod.solve(A, **kw)
        rescore = common.rescore(A, r["best_beta"])
        check(f"k{k}: {name} <= certified and rescore-consistent",
              r["best_count"] <= ref["best_count"]
              and rescore == r["best_count"],
              f"({r['best_count']} <= {ref['best_count']})")


if __name__ == "__main__":
    for k in sorted(SPECS):
        test_fixture(k)
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        sys.exit(1)
    print("ALL TESTS PASSED")
