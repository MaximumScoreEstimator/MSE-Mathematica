"""Machine-facing JSON entry point — the ONE interface gpumax.m calls.

    python -m msegpu.bridge --task maximize --algo exact_k2 \
        --data dA.csv [--groupids g.csv] --out res.json \
        [--options '{"gens": 600}']
    python -m msegpu.bridge --task cr --method subsampling ...   (Task 6)
    python -m msegpu.bridge --list

Success and failure both write JSON to --out: {"ok": true, ...} or
{"ok": false, "error", "traceback"} with exit code 1 — the caller always
has a JSON file to read. Option keys are validated against the target
solve() signature; unknown keys are an error, never silently dropped.
"""
import argparse
import importlib
import inspect
import json
import os
import sys
import time
import traceback

import numpy as np

_ALGO_MODULES = {name: f"msegpu.allalgos.{name}" for name in (
    "sobol", "de", "exact_k1", "exact_k2", "exact_k3", "exact_kgen",
    "line_ascent", "flat2_ascent", "milp", "bnb", "mcmc_lte",
    "smooth_cont", "vc_subsample")}
_CR_METHODS = ("subsampling", "smoothed", "cjn")


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def _validated(options, fn, label):
    sig = inspect.signature(fn).parameters
    unknown = [k for k in options if k not in sig]
    if unknown:
        allowed = sorted(set(sig) - {"A", "gids"})
        raise ValueError(f"unknown option(s) for {label}: {unknown}; "
                         f"allowed: {allowed}")
    return options


def _pick_exact(k):
    return {1: "exact_k1", 2: "exact_k2", 3: "exact_k3"}.get(k, "exact_kgen")


def run_maximize(args, options):
    from msegpu.allalgos import common
    A, gids = common.load(args.data, args.groupids)
    algo = (args.algo or "exact").lower()
    if algo == "exact":
        algo = _pick_exact(A.shape[1] - 1)
    if algo not in _ALGO_MODULES:
        raise ValueError(f"unknown algo {args.algo!r}; see --list")
    mod = importlib.import_module(_ALGO_MODULES[algo])
    _validated(options, mod.solve, algo)
    t0 = time.time()
    res = mod.solve(A, **options)
    elapsed = time.time() - t0
    count = common.rescore(A, res["best_beta"])   # fp64 arbiter
    certified = algo.startswith("exact") or \
        (algo == "bnb" and bool(res.get("closed")))
    return {
        "ok": True, "task": "maximize", "algo": algo,
        "best_count": count, "total": int(A.shape[0]),
        "best_beta": res["best_beta"], "certified": certified,
        "elapsed_s": elapsed,
        "per_market": (common.market_table(A, gids, res["best_beta"])
                       if gids is not None else None),
        "extras": {k: v for k, v in res.items()
                   if k not in ("best_count", "best_beta")},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msegpu.bridge")
    ap.add_argument("--task", choices=["maximize", "cr"])
    ap.add_argument("--algo")
    ap.add_argument("--method")
    ap.add_argument("--data")
    ap.add_argument("--groupids")
    ap.add_argument("--out")
    ap.add_argument("--options", default="{}")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    def emit(obj, code):
        text = json.dumps(_jsonable(obj), indent=1, allow_nan=False)
        if args.out:
            with open(args.out, "w") as f:
                f.write(text)
        print(text)
        return code

    try:
        if args.list:
            return emit({"ok": True,
                         "algos": ["exact"] + sorted(_ALGO_MODULES),
                         "cr_methods": sorted(_CR_METHODS)}, 0)
        options = json.loads(args.options)
        if not isinstance(options, dict):
            raise ValueError("--options must be a JSON object")
        if not args.data:
            raise ValueError("--data is required")
        if args.task == "maximize":
            return emit(run_maximize(args, options), 0)
        if args.task == "cr":
            from msegpu.bridge_cr import run_cr   # Task 6
            return emit(run_cr(args, options), 0)
        raise ValueError("--task must be 'maximize' or 'cr' (or use --list)")
    except Exception as e:  # noqa: BLE001 — contract: errors become JSON
        return emit({"ok": False, "error": f"{type(e).__name__}: {e}",
                     "traceback": traceback.format_exc()}, 1)


if __name__ == "__main__":
    sys.exit(main())
