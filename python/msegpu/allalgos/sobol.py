"""Scrambled-Sobol quasi-random scan (any k). See sobol.README.md."""
from msegpu.allalgos import common
from msegpu import gpu_maxscore as gm


def solve(A, n=1 << 17, box=(-10.0, 10.0), seed=0, top=64, device=None):
    res = gm.sobol_scan(A, n=n, box=tuple(box), seed=seed, top=top,
                        device=device)
    return {"best_count": res["best_count"], "best_beta": res["best_beta"],
            "n_evaluated": res["n_evaluated"]}


def _args(ap):
    ap.add_argument("--n", type=int, default=1 << 17)
    ap.add_argument("--box", nargs=2, type=float, default=(-10.0, 10.0))


if __name__ == "__main__":
    common.standard_cli(solve, "sobol scan", _args)
