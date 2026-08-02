"""Differential evolution, GPU-batched, plateau-friendly (any k).
See de.README.md."""
from msegpu.allalgos import common
from msegpu import gpu_maxscore as gm


def solve(A, box=(-10.0, 10.0), pop=128, gens=300, F=0.8, CR=0.9, seed=0,
          device=None):
    res = gm.de_maximize(A, box=tuple(box), pop=pop, gens=gens, F=F, CR=CR,
                         seed=seed, device=device)
    return {"best_count": res["best_count"], "best_beta": res["best_beta"],
            "n_evaluated": res["n_evaluated"]}


def _args(ap):
    ap.add_argument("--box", nargs=2, type=float, default=(-10.0, 10.0))
    ap.add_argument("--pop", type=int, default=128)
    ap.add_argument("--gens", type=int, default=300)


if __name__ == "__main__":
    common.standard_cli(solve, "differential evolution", _args)
