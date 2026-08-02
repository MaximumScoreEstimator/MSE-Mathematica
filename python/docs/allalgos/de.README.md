# de — differential evolution, GPU-batched, any k

**Guarantee.** None (population heuristic) — but validated to find the true
certified optimum on both reference fixtures, and the repo's historical
default (`maximize[..., "DifferentialEvolution"]`).
**Complexity.** O(pop · gens · N) — one GEMM per generation.

## How it works

DE/rand/1/bin (Storn–Price): mutant = x_r1 + F·(x_r2 − x_r3), binomial
crossover CR, clamped to the box. One plateau-critical modification: trials
with *equal* fitness replace their targets, so the population drifts across
the flat cells of the step objective instead of stalling on them. Fitness
is the fp32 batched score (one (N × pop) GEMM); the final answer is
re-scored in fp64.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.de data.csv [--groupids g.csv] \
    [--box -10 10] [--pop 128] [--gens 300]
```

## Measured

m1small (k=2): **1203** in 2.9 s. m12s4 (k=3): **45** in 2.9 s. Note the
k=3 optimum lies outside the default box; DE still matched the count at a
different optimal vertex inside the box — enlarge `--box` when the exact
methods report `best_beta` near or beyond its walls.

## When to use

Any k, any N: the default global driver. Pair with `line_ascent` /
`flat2_ascent` polish, and with an exact/certified method as the answer key
whenever one is feasible.
