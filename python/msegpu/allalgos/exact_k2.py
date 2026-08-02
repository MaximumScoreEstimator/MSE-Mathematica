"""Exact certified optimum for k = 2: line-arrangement sweep + rational
verification (+ optional airtight paranoid filter). Thin driver over
gpu_maxscore.enumerate_exact. See exact_k2.README.md."""
from msegpu.allalgos import common
from msegpu import gpu_maxscore as gm


def solve(A, margin=5, paranoid=False, device=None, seed=0):
    res = gm.enumerate_exact(A, margin=margin, paranoid=paranoid,
                             device=device)
    keep = ("best_count", "best_beta", "certified", "airtight", "fp64_best",
            "n_verified", "n_optimal_vertices", "beta_is_interior")
    return {k: v for k, v in res.items() if k in keep}


def _args(ap):
    ap.add_argument("--margin", type=int, default=5)
    ap.add_argument("--paranoid", action="store_true")


if __name__ == "__main__":
    common.standard_cli(solve, "exact enumeration k=2", _args)
