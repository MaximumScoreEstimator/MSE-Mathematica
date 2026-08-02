"""--task cr implementation for msegpu.bridge: dispatch to the three
batched CR methods and normalize their results to the JSON contract."""
import inspect
import os
import time

import numpy as np


def run_cr(args, options):
    from msegpu import batched_cr as bc
    from msegpu.allalgos import common
    if not args.groupids:
        raise ValueError("--task cr requires --groupids "
                         "(market id per inequality row)")
    fns = {"subsampling": bc.subsampling_cr,
           "smoothed": bc.smoothed_subsampling_cr,
           "cjn": bc.cjn_bootstrap_cr}
    method = (args.method or "").lower()
    if method not in fns:
        raise ValueError(f"unknown CR method {args.method!r}; "
                         f"choose from {sorted(fns)}")
    fn = fns[method]
    sig = inspect.signature(fn).parameters
    unknown = [k for k in options if k not in sig]
    if unknown:
        allowed = sorted(set(sig) - {"A", "gids"})
        raise ValueError(f"unknown option(s) for {method}: {unknown}; "
                         f"allowed: {allowed}")
    A, gids = common.load(args.data, args.groupids)
    prefix = os.path.splitext(args.out)[0] if args.out else "msegpu_cr"
    kw = dict(options)
    if "out_prefix" in sig:
        kw["out_prefix"] = prefix
    t0 = time.time()
    res = fn(A, gids, **kw)
    elapsed = time.time() - t0
    est_csv = f"{prefix}.{method}.estimates.csv"
    if not os.path.exists(est_csv) and "estimates" in res:
        np.savetxt(est_csv, np.asarray(res["estimates"], dtype=np.float64),
                   delimiter=",",
                   header=",".join(f"b{i + 1}" for i in
                                   range(np.asarray(res["estimates"]).shape[1])),
                   comments="")
    out = {k: v for k, v in res.items() if k != "estimates"}
    out.update(ok=True, task="cr", method=method, elapsed_s=elapsed)
    if os.path.exists(est_csv):
        out["estimates_csv"] = os.path.abspath(est_csv)
    return out
