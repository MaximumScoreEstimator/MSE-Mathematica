# sobol — scrambled quasi-random scan, any k

**Guarantee.** None; space-filling coverage of the box with low-discrepancy
points (better than uniform random at equal n). **Complexity.** O(n · N) —
pure batched GEMMs, the fastest method here per point.

## How it works

Draw n scrambled-Sobol points in the box, score them all in fp32 (chunked
(N × batch) GEMMs, ~10⁷+ points/s on a laptop GPU), re-score the top
`--top` in fp64, return the best. Deterministic given the seed.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.sobol data.csv [--groupids g.csv] \
    [--n 131072] [--box -10 10]
```

## Measured

m1small (k=2): **1203** (the true optimum) from 2¹⁵ points in 0.1 s.

## When to use

First look at any new dataset (instant landscape probe, warm starts for
everything else). Coverage degrades exponentially with k — beyond k ≈ 6
use DE or ascent methods instead.
