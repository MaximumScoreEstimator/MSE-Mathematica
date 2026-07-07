"""Shared plumbing for allalgos/: input contract, scoring, CLI, reporting.

Input contract (all algorithms):
  * dataArray CSV — numIneqs x noAttr, full-precision floats; column 1 is the
    attribute whose coefficient is fixed to coefficient1 = 1; a row counts as
    satisfied when  row . (1, b1, ..., bk) >= 0  (ties count).  Produced by
    export_dataArray.wls or build_dataarray.py.
  * groupIDs CSV (optional) — market id per inequality row, for per-market
    reporting.

Every algorithm module exposes
    solve(A, **options) -> dict(best_count=int, best_beta=list, ...)
where best_beta reproduces best_count under plain fp64 scoring, and a
standard CLI:  python allalgos/<algo>.py <dataArray.csv> [--groupids g.csv].
"""
import argparse
import inspect
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.dirname(HERE)
for _p in (HERE, EX):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import gpu_maxscore as gm  # noqa: E402


def load(dataarray, groupids=None):
    A = gm.load_dataarray(dataarray)
    g = None
    if groupids:
        g = np.loadtxt(groupids, delimiter=",", dtype=np.int64)
    return A, g


def rescore(A, beta):
    """fp64 objective count at beta — the arbiter every module reports."""
    return int(gm.scores(A, np.asarray([beta], dtype=np.float64))[0])


def market_table(A, gids, beta):
    return gm.per_market_stats(A, gids, beta)


def dedupe(A, coefficient1=1.0):
    """Weighted unique rows: (uniq, o, n, w).  Score-preserving."""
    uniq, w = np.unique(np.asarray(A, dtype=np.float64), axis=0,
                        return_counts=True)
    o = float(coefficient1) * uniq[:, 0]
    n = uniq[:, 1:]
    return uniq, o, n, w.astype(np.int64)


def box_arrays(box, k):
    lo = np.full(k, float(box[0]))
    hi = np.full(k, float(box[1]))
    return lo, hi


def standard_cli(solve, name, add_args=None):
    ap = argparse.ArgumentParser(description=name)
    ap.add_argument("dataarray", help="dataArray CSV (numIneqs x noAttr)")
    ap.add_argument("--groupids", help="groupIDs CSV for per-market stats")
    ap.add_argument("--seed", type=int, default=0)
    if add_args:
        add_args(ap)
    args = vars(ap.parse_args())
    A, g = load(args.pop("dataarray"), args.pop("groupids"))
    dev = gm.get_device()
    print(f"device: {dev}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda"
             else ""))
    print(f"dataArray: {A.shape[0]} inequalities x {A.shape[1]} attributes "
          f"(k = {A.shape[1] - 1} free)")
    sig = inspect.signature(solve).parameters
    kwargs = {k: v for k, v in args.items() if k in sig}
    t0 = time.time()
    res = solve(A, **kwargs)
    dt = time.time() - t0
    print(f"{name}: {res['best_count']}/{len(A)} at {res['best_beta']} "
          f"({dt:.2f}s)")
    extras = {k: v for k, v in res.items()
              if k not in ("best_count", "best_beta")}
    if extras:
        print("  " + ", ".join(f"{k}={v}" for k, v in sorted(extras.items())))
    if g is not None:
        for m, s, tot in market_table(A, g, res["best_beta"]):
            print(f"  market {m:3d}: {s}/{tot} ({100.0 * s / tot:.2f}%)")
    return res
