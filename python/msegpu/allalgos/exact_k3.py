"""Exact certified optimum for k = 3: plane-restriction recursion onto the
k = 2 sweep (+ optional airtight paranoid filter). Thin driver over
gpu_maxscore_k3.enumerate_exact_k3. See exact_k3.README.md."""
from msegpu.allalgos import common
from msegpu import gpu_maxscore_k3 as g3


def solve(A, margin=5, paranoid=False, device=None, seed=0):
    res = g3.enumerate_exact_k3(A, margin=margin, paranoid=paranoid,
                                device=device)
    keep = ("best_count", "best_beta", "certified", "airtight", "fp64_best",
            "n_verified", "n_optimal_vertices", "beta_is_interior")
    return {k: v for k, v in res.items() if k in keep}


def _args(ap):
    ap.add_argument("--margin", type=int, default=5)
    ap.add_argument("--paranoid", action="store_true")


if __name__ == "__main__":
    common.standard_cli(solve, "exact enumeration k=3", _args)
