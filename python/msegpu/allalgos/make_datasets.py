"""Generate the bundled k=1..5 datasets (deterministic, seeded).

Each dataset is MATCH-STRUCTURED, like the real MSE data: simulated markets
of n_up upstreams x n_up downstreams with noAttr = k+1 pairwise distances,
identity matching, and one factual-vs-swap inequality per upstream pair —
generated as a precomp .dat in <repo>/import/ (readable by the Mathematica
importer) and converted with msegpu.build_dataarray (proven bitwise-equal to
the Mathematica pipeline) into

    python/tests/data/k<k>.dataArray.csv     (numIneqs x (k+1))
    python/tests/data/k<k>.groupIDs.csv      (market id per inequality)

A signal beta* is PLANTED: matched (diagonal) pairs get a positive boost
|N(mu, mu/2.5)| on their first distance (the coefficient-1 attribute), so
the swap inequalities mostly hold at beta* — the fixtures have a meaningful
optimum near beta* instead of pure noise.  mu = 40 * ||(1, beta*)||_2 puts
the satisfied fraction at beta* around ~90%.

Run (from python/):  ../examples/.venv/bin/python -m msegpu.allalgos.make_datasets
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))            # msegpu/allalgos
PY_DIR = os.path.dirname(os.path.dirname(HERE))               # python/
REPO = os.path.dirname(PY_DIR)                                # repo root
DATA_DIR = os.path.join(PY_DIR, "tests", "data")              # k*.csv output
IMPORT_DIR = os.path.join(REPO, "import")                     # synth_k*.dat output

SPECS = {
    # mu_mult scales the planted boost; tuned per k so beta* scores ~80-90%
    # and the certified optimum stays strictly below 100% (low k separates
    # easily in 1-2 dims, high k shatters small row counts easily)
    1: {"markets": 2, "n_up": 15, "beta": (2.0,), "seed": 1001,
        "mu_mult": 16.0},
    2: {"markets": 2, "n_up": 15, "beta": (2.0, -1.0), "seed": 1002,
        "mu_mult": 25.0},
    3: {"markets": 2, "n_up": 12, "beta": (1.5, -1.0, 0.5), "seed": 1003,
        "mu_mult": 25.0},
    4: {"markets": 2, "n_up": 12, "beta": (2.0, -1.0, 0.5, -0.25),
        "seed": 1004, "mu_mult": 18.0},
    5: {"markets": 2, "n_up": 10, "beta": (1.5, -1.0, 0.75, -0.5, 0.25),
        "seed": 1005, "mu_mult": 12.0},
}


def generate_dat(k, spec, path):
    """Write a precomp .dat (Market, Upstream, DownStream, D1..D{k+1}, Match)."""
    rng = np.random.default_rng(spec["seed"])
    beta = np.asarray(spec["beta"])
    mu = spec.get("mu_mult", 25.0) \
        * float(np.linalg.norm(np.concatenate([[1.0], beta])))
    noAttr = k + 1
    hdr = ["Market", "Upstream", "DownStream"] \
        + [f"Distance{a + 1}" for a in range(noAttr)] + ["Match"]
    lines = ["\t".join(hdr)]
    for m in range(1, spec["markets"] + 1):
        n = spec["n_up"]
        D = rng.uniform(50.0, 150.0, size=(n, n, noAttr))
        boost = np.abs(rng.normal(mu, mu / 2.5, size=n))
        D[np.arange(n), np.arange(n), 0] += boost      # plant the signal
        for u in range(n):
            for d in range(n):
                cells = [f"{m}.", f"{u + 1}.", f"{d + 1}."] \
                    + [repr(float(x)) for x in D[u, d]] \
                    + ["1." if u == d else "0."]
                lines.append("\t".join(cells))
    with open(path, "w", newline="") as f:
        f.write("\r\n".join(lines) + "\r\n")


def main():
    from msegpu.build_dataarray import build_dataarray
    from msegpu.allalgos import common
    for k, spec in sorted(SPECS.items()):
        dat = os.path.join(IMPORT_DIR, f"synth_k{k}.dat")
        generate_dat(k, spec, dat)
        A, g = build_dataarray(dat)
        np.savetxt(os.path.join(DATA_DIR, f"k{k}.dataArray.csv"), A,
                   delimiter=",", fmt="%.17g")
        np.savetxt(os.path.join(DATA_DIR, f"k{k}.groupIDs.csv"), g, fmt="%d")
        s_star = common.rescore(A, list(spec["beta"]))
        print(f"k{k}: {A.shape[0]} ineqs x {A.shape[1]} attrs, "
              f"{spec['markets']} market(s) of {spec['n_up']} upstreams, "
              f"beta*={spec['beta']} scores {s_star}/{A.shape[0]} "
              f"({100.0 * s_star / A.shape[0]:.1f}%)  -> {dat}")


if __name__ == "__main__":
    main()
