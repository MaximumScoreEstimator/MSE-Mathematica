"""Build the MSE dataArray directly from a precomp .dat file, in Python.

Replicates import[..., "precomp"] -> Cineqmembers[mate] -> CdataArray[...]
for 1-1 matched markets: for every market and every pair i < j of matched
upstreams with mates d_i, d_j, one inequality row per attribute k:

    row[k] = (D[i, d_i, k] + D[j, d_j, k]) - (D[i, d_j, k] + D[j, d_i, k])

i.e. factual payoff sum minus counterfactual (swap) payoff sum.

Validation anchor: examples/test_gpu_maxscore_k3.py checks that this builder
reproduces the Mathematica-exported m1small.dataArray.csv (same rows, same
order, agreement to ~1 ulp; tiny differences are possible only because
Mathematica's Plus canonically reorders numeric addition).
"""

import numpy as np


def read_precomp_dat(path):
    """Parse a tab-separated precomp .dat -> (markets dict, noAttr).

    markets[m] = (D, mate): D is (nU, nD, noAttr) float64, mate[u] = d
    (0-based) for matched upstreams.
    """
    with open(path, "rb") as f:
        lines = f.read().decode().replace("\r\n", "\n").strip().split("\n")
    header = lines[0].split("\t")
    noAttr = len(header) - 4  # Market, Upstream, DownStream, ..., Match
    raw = {}
    for ln in lines[1:]:
        c = ln.split("\t")
        m, u, d = (int(float(c[0])), int(float(c[1])), int(float(c[2])))
        dist = [float(x) for x in c[3:3 + noAttr]]
        raw.setdefault(m, {})[(u, d)] = (dist, int(float(c[-1])))
    markets = {}
    for m in sorted(raw):
        us = sorted({u for (u, _) in raw[m]})
        ds = sorted({d for (_, d) in raw[m]})
        D = np.empty((len(us), len(ds), noAttr))
        mate = {}
        for (u, d), (dist, match) in raw[m].items():
            ui, di = us.index(u), ds.index(d)
            D[ui, di] = dist
            if match == 1:
                if ui in mate:
                    raise ValueError(f"upstream {u} in market {m} matched twice")
                mate[ui] = di
        markets[m] = (D, mate)
    return markets, noAttr


def build_dataarray(path):
    """-> (dataArray (N, noAttr) float64, groupIDs (N,) int64)."""
    markets, noAttr = read_precomp_dat(path)
    rows, gids = [], []
    for gid, m in enumerate(sorted(markets), start=1):
        D, mate = markets[m]
        matched = sorted(mate)
        for a in range(len(matched)):
            for b in range(a + 1, len(matched)):
                i, j = matched[a], matched[b]
                di, dj = mate[i], mate[j]
                rows.append((D[i, di] + D[j, dj]) - (D[i, dj] + D[j, di]))
                gids.append(gid)
    return np.array(rows), np.array(gids, dtype=np.int64)


if __name__ == "__main__":
    import sys
    dat, prefix = sys.argv[1], sys.argv[2]
    A, g = build_dataarray(dat)
    np.savetxt(prefix + ".dataArray.csv", A, delimiter=",", fmt="%.17g")
    np.savetxt(prefix + ".groupIDs.csv", g, fmt="%d")
    print(f"{prefix}: dataArray {A.shape}, {len(np.unique(g))} markets, "
          f"checksum {A.sum():.12f}")
